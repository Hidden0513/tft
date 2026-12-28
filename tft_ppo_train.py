"""可變寬度端到端大腦訓練與評估管線：去雜訊多核心 BC + DAgger 暖啟動 -> 自主 PPO 強化學習 vs CommanderFly。

支援指令：
  py -3.12 -X utf8 tft_ppo_train.py --smoke                       # 快速煙霧測試（含 BC + PPO + 評估）
  py -3.12 -X utf8 tft_ppo_train.py --updates 120 --eval-every 15 # 完整暖啟動 + 自主 PPO 強化學習
  py -3.12 -X utf8 tft_ppo_train.py --resume --updates 200        # 從 ppo_best.pt 續訓自主 PPO
  py -3.12 -X utf8 tft_ppo_train.py --eval-only --games 200       # 同種子 200 場對照（含無攻略自主模式）
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from typing import Optional

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
import torch
from torch.distributions import Categorical
import torch.nn.functional as F

from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import MAX_BENCH, StrategyWeights, UnitState, simulate_add_unit
from tft_ppo_brain import PPOBrain, load_brain, load_brain_checkpoint, save_brain
from tft_ppo_env import (
    A_BUY,
    A_DEPLOY,
    A_END,
    A_LEVEL,
    A_REROLL,
    A_SELL_BENCH,
    A_SWAP,
    MAX_BOARD,
    N_ACTIONS,
    Shared,
    TFTEnv,
)

ROOT = Path(__file__).resolve().parent
EVAL_SEED = 700000

_WORKER_SHARED: Optional[Shared] = None
_WORKER_FLY: Optional[CommanderFly] = None


def parse_scale_range(raw: str) -> tuple[float, float]:
    """解析 --opponent-scale-range（例如 '1.10,1.30' -> (1.10, 1.30)）。"""
    parts = [s.strip() for s in str(raw).split(",") if s.strip()]
    if len(parts) == 1:
        v = float(parts[0])
        if v <= 0.0:
            raise ValueError("opponent-scale-range 必須為正數")
        return (v, v)
    if len(parts) == 2:
        lo, hi = float(parts[0]), float(parts[1])
        if lo <= 0.0 or hi <= 0.0:
            raise ValueError("opponent-scale-range 必須為正數")
        return (lo, hi) if lo <= hi else (hi, lo)
    raise ValueError(f"無法解析 opponent-scale-range: {raw!r}（格式範例：1.10,1.30）")


def _load_commander_fly() -> Optional[CommanderFly]:
    p = ROOT / "commander_best.npz"
    if not p.exists():
        return None
    try:
        return CommanderFly.load(p)
    except Exception as exc:  # noqa: BLE001
        print("commander 載入失敗:", exc)
        return None


class AtomicTeacher:
    """僅用於離線產生啟動軌跡的去雜訊原子動作示範器（過濾無效同回合買賣刷牌，PPO 推論全程不呼叫）。"""

    def __init__(self, shared: Shared, fly: Optional[CommanderFly] = None):
        self.S = shared
        self.fly = fly
        self._last_s_idx: int = -1
        self._weights: StrategyWeights = StrategyWeights()
        self._biases: Optional[dict[str, float]] = None
        self._pending_buy_slot: Optional[int] = None

    def reset(self) -> None:
        self._last_s_idx = -1
        self._pending_buy_slot = None
        if self.fly is not None and hasattr(self.fly, "reset_memory"):
            self.fly.reset_memory()

    def _refresh_round_weights(self, env: TFTEnv, hide_guide: bool) -> None:
        state = env.to_game_state(hide_guide=hide_guide)
        if self.fly is not None:
            wr = (env.wins / float(env.pvp)) if env.pvp > 0 else 0.5
            pn = extract_macro_pn(
                state,
                self.S.catalog,
                locked=bool(state.core_targets or state.flex_targets),
                recent_win_rate=wr,
            )
            self._weights, raw_mbon, _ = self.fly.forward(pn)
            self._biases = self.fly.action_biases_from_raw(raw_mbon)
        else:
            self._weights = StrategyWeights()
            self._biases = None

    def act(self, env: TFTEnv, mask: Optional[np.ndarray] = None, *, hide_guide: Optional[bool] = None) -> int:
        hg = env.hide_guide if hide_guide is None else bool(hide_guide)
        m = env.mask() if mask is None else mask
        if env.s_idx != self._last_s_idx or env.actions_this_round == 0:
            self._last_s_idx = env.s_idx
            self._pending_buy_slot = None
            self._refresh_round_weights(env, hg)

        if self._pending_buy_slot is not None:
            slot = self._pending_buy_slot
            self._pending_buy_slot = None
            if 0 <= slot < 5 and m[A_BUY + slot]:
                return A_BUY + slot

        state = env.to_game_state(hide_guide=hg)
        ev = self.S.evaluator

        # 1. 上下棋與滿人口替換
        b_act = ev.choose_board_action(state, self._weights)
        if b_act.kind == "DEPLOY" and b_act.bench_idx is not None:
            a = A_DEPLOY + b_act.bench_idx
            if a < N_ACTIONS and m[a]:
                return a
        elif b_act.kind == "SWAP" and b_act.bench_idx is not None and b_act.board_idx is not None:
            a = A_SWAP + b_act.bench_idx * MAX_BOARD + b_act.board_idx
            if a < N_ACTIONS and m[a]:
                return a

        # 2. 經濟動作（過濾純偏置觸發的無效買入即賣出雜訊，保留真實升星、上場、湊對、利息與升等）
        if env.actions_this_round >= 16:
            return A_END

        buy_bias = max(0.0, float((self._biases or {}).get("BUY", 0.0)))
        sell_bias = max(0.0, float((self._biases or {}).get("SELL", 0.0)))
        cands = ev.evaluate_actions(
            state,
            self._weights,
            include_board_moves=False,
            include_economy=True,
            action_biases=self._biases,
        )
        for act in cands:
            if act.kind == "WAIT":
                return A_END
            if act.kind == "BUY" and act.shop_slot is not None:
                a = A_BUY + act.shop_slot
                if not m[a]:
                    continue
                cname = env.shop[act.shop_slot]
                info = env.cat.get(cname) if cname else None
                if not info:
                    continue
                res = simulate_add_unit(env.board, env.bench, UnitState(name=info.name, star=1), MAX_BENCH)
                if res is None:
                    continue
                nb, nbench, merges = res
                # 真實狀態收益 > 0、可立即升星、或買下後會直接上場／替換才買，杜絕假買賣刷牌
                if merges == 0 and (act.delta - buy_bias) <= 0.02:
                    ns2 = replace(state, gold=env.gold - info.cost, board=nb, bench=nbench)
                    ba2 = ev.choose_board_action(ns2, self._weights)
                    if ba2.kind == "WAIT":
                        continue
                return a
            if act.kind == "SELL_BUY" and act.bench_idx is not None and act.shop_slot is not None:
                a = A_SELL_BENCH + act.bench_idx
                if m[a]:
                    self._pending_buy_slot = act.shop_slot
                    return a
            if act.kind == "SELL" and act.bench_idx is not None:
                a = A_SELL_BENCH + act.bench_idx
                if m[a] and (act.delta - sell_bias) > 0.02:
                    return a
            if act.kind == "F_LEVEL" and m[A_LEVEL]:
                return A_LEVEL
            if act.kind == "D_REROLL" and m[A_REROLL]:
                return A_REROLL
        return A_END


def _worker_collect_chunk(args_tuple):
    seed_start, count, gamma, autonomous_prob = args_tuple
    global _WORKER_SHARED, _WORKER_FLY
    if _WORKER_SHARED is None:
        _WORKER_SHARED = Shared()
        _WORKER_FLY = _load_commander_fly()
    shared = _WORKER_SHARED
    teacher = AtomicTeacher(shared, _WORKER_FLY)
    rng = np.random.default_rng(seed_start)

    obs_list, mask_list, act_list, ret_list, ranks = [], [], [], [], []
    for g in range(count):
        hide_g = bool(rng.random() < autonomous_prob)
        env = TFTEnv(shared, seed=seed_start + g, hide_guide=hide_g)
        teacher.reset()
        ep_obs, ep_mask, ep_act, ep_rew = [], [], [], []
        while not env.done:
            o = env.obs()
            m = env.mask()
            a = teacher.act(env, m, hide_guide=hide_g)
            ep_obs.append(o)
            ep_mask.append(m)
            ep_act.append(a)
            _, r, _, info = env.step(a)
            ep_rew.append(float(r))
            if env.done:
                ranks.append(int(info["rank"]))
        running_g = 0.0
        ep_ret = [0.0] * len(ep_rew)
        for t in reversed(range(len(ep_rew))):
            running_g = ep_rew[t] + gamma * running_g
            ep_ret[t] = running_g
        obs_list.extend(ep_obs)
        mask_list.extend(ep_mask)
        act_list.extend(ep_act)
        ret_list.extend(ep_ret)

    return (
        np.stack(obs_list).astype(np.float32),
        np.stack(mask_list).astype(bool),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
        ranks,
    )


def collect_demonstrations(
    shared: Shared,
    n_games: int,
    *,
    seed_base: int,
    gamma: float,
    autonomous_prob: float = 0.5,
    student: Optional[PPOBrain] = None,
    student_beta: float = 0.0,
    device: str = "cpu",
    workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """收集離線原子動作軌跡（純示範時自動啟用多核心平行加速；DAgger 時於 GPU 批次推論學生軌跡）。"""
    if student is None and n_games >= 8 and workers != 1:
        n_workers = workers if workers > 0 else max(1, min(10, (os.cpu_count() or 4) - 2))
        if n_workers > 1:
            chunks = []
            base_c = n_games // n_workers
            rem = n_games % n_workers
            cur = seed_base
            for wi in range(n_workers):
                cnt = base_c + (1 if wi < rem else 0)
                if cnt > 0:
                    chunks.append((cur, cnt, gamma, autonomous_prob))
                    cur += cnt
            with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
                parts = list(ex.map(_worker_collect_chunk, chunks))
            all_ranks = [r for p in parts for r in p[4]]
            return (
                np.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] for p in parts], axis=0),
                np.concatenate([p[2] for p in parts], axis=0),
                np.concatenate([p[3] for p in parts], axis=0),
                float(np.mean(all_ranks)) if all_ranks else 8.0,
            )

    # DAgger 向量化學生互動收集（一次跑 32 個平行環境在 GPU 上推論，極速收集學生真實狀態）
    fly = _load_commander_fly()
    batch_n = min(32, max(1, n_games))
    rng = np.random.default_rng(seed_base)
    teachers = [AtomicTeacher(shared, fly.clone() if fly is not None else None) for _ in range(batch_n)]
    envs: list[TFTEnv] = []
    ep_bufs = []
    started = 0
    for i in range(batch_n):
        hg = bool(rng.random() < autonomous_prob)
        envs.append(TFTEnv(shared, seed=seed_base + started, hide_guide=hg))
        teachers[i].reset()
        ep_bufs.append(([], [], [], []))
        started += 1

    obs_list, mask_list, act_list, ret_list, ranks = [], [], [], [], []
    finished = 0
    if student is not None:
        student.eval()

    active_slots = list(range(batch_n))
    while active_slots:
        cur_obs = [envs[i].obs() for i in active_slots]
        cur_masks = [envs[i].mask() for i in active_slots]
        target_acts = [
            teachers[i].act(envs[i], cur_masks[k], hide_guide=envs[i].hide_guide)
            for k, i in enumerate(active_slots)
        ]
        if student is not None and student_beta > 0.0:
            with torch.no_grad():
                ot = torch.as_tensor(np.stack(cur_obs), device=device)
                mt = torch.as_tensor(np.stack(cur_masks), device=device)
                s_acts = student(ot, mt)[0].argmax(-1).cpu().tolist()
        else:
            s_acts = target_acts

        next_active = []
        for k, i in enumerate(active_slots):
            o, m, ta = cur_obs[k], cur_masks[k], target_acts[k]
            ep_o, ep_m, ep_a, ep_r = ep_bufs[i]
            ep_o.append(o)
            ep_m.append(m)
            ep_a.append(ta)
            exec_a = s_acts[k] if (student is not None and rng.random() < student_beta) else ta
            if exec_a != ta:
                teachers[i]._pending_buy_slot = None
            _, r, done, info = envs[i].step(exec_a)
            ep_r.append(float(r))
            if done:
                ranks.append(int(info["rank"]))
                running_g = 0.0
                ep_ret = [0.0] * len(ep_r)
                for t in reversed(range(len(ep_r))):
                    running_g = ep_r[t] + gamma * running_g
                    ep_ret[t] = running_g
                obs_list.extend(ep_o)
                mask_list.extend(ep_m)
                act_list.extend(ep_a)
                ret_list.extend(ep_ret)
                finished += 1
                if started < n_games:
                    hg = bool(rng.random() < autonomous_prob)
                    envs[i] = TFTEnv(shared, seed=seed_base + started, hide_guide=hg)
                    teachers[i].reset()
                    ep_bufs[i] = ([], [], [], [])
                    started += 1
                    next_active.append(i)
            else:
                next_active.append(i)
        active_slots = next_active

    return (
        np.stack(obs_list).astype(np.float32),
        np.stack(mask_list).astype(bool),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
        float(np.mean(ranks)) if ranks else 8.0,
    )


def pretrain_bc_and_dagger(
    model: PPOBrain,
    shared: Shared,
    device: str,
    *,
    bc_games: int,
    dagger_games: int,
    epochs: int = 16,
    batch_size: int = 1024,
    lr: float = 8e-4,
    gamma: float = 0.997,
    autonomous_prob: float = 0.5,
    seed: int = 1,
) -> None:
    """階段 1：多核心去雜訊示範收集 + 策略/價值頭同步預訓練 + 3 輪漸進 DAgger 消除狀態偏移。"""
    t0 = time.time()
    obs_arr, mask_arr, act_arr, ret_arr, t_rank = collect_demonstrations(
        shared,
        bc_games,
        seed_base=seed * 200000 + 1000,
        gamma=gamma,
        autonomous_prob=autonomous_prob,
    )
    print(
        f"[BC] 多核心收集 {bc_games} 場（零攻略自主比例={autonomous_prob:.0%}）"
        f" steps={len(act_arr)} demo_rank={t_rank:.2f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    def _fit_dataset(o_np, m_np, a_np, r_np, n_ep: int, init_lr: float, tag: str) -> None:
        n = len(a_np)
        idx = np.arange(n)
        opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=init_lr * 0.15)
        model.train()
        for ep in range(1, n_ep + 1):
            np.random.shuffle(idx)
            tot_pi, tot_v, tot_acc, batches = 0.0, 0.0, 0.0, 0
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                ot = torch.as_tensor(o_np[b], device=device)
                mt = torch.as_tensor(m_np[b], device=device)
                at = torch.as_tensor(a_np[b], device=device)
                rt = torch.as_tensor(r_np[b], device=device)
                logits, v = model(ot, mt)
                pi_loss = F.cross_entropy(logits, at)
                v_loss = F.smooth_l1_loss(v, rt)
                loss = pi_loss + 0.5 * v_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_pi += float(pi_loss.item())
                tot_v += float(v_loss.item())
                tot_acc += float((logits.argmax(-1) == at).float().mean().item())
                batches += 1
            sched.step()
            if ep in (1, n_ep) or ep % 4 == 0:
                print(
                    f"  [{tag}] ep {ep}/{n_ep} pi_loss={tot_pi / batches:.3f} "
                    f"v_loss={tot_v / batches:.4f} acc={tot_acc / batches:.1%}",
                    flush=True,
                )

    _fit_dataset(obs_arr, mask_arr, act_arr, ret_arr, epochs, lr, "BC")

    if dagger_games > 0:
        betas = (0.50, 0.80, 1.00) if dagger_games >= 12 else (0.60, 1.00)
        per_round = max(1, dagger_games // len(betas))
        for r_i, beta in enumerate(betas, start=1):
            n_g = per_round if r_i < len(betas) else max(1, dagger_games - per_round * (len(betas) - 1))
            t1 = time.time()
            do, dm, da, dr, d_rank = collect_demonstrations(
                shared,
                n_g,
                seed_base=seed * 300000 + r_i * 50000,
                gamma=gamma,
                autonomous_prob=autonomous_prob,
                student=model,
                student_beta=beta,
                device=device,
            )
            obs_arr = np.concatenate([obs_arr, do], axis=0)
            mask_arr = np.concatenate([mask_arr, dm], axis=0)
            act_arr = np.concatenate([act_arr, da], axis=0)
            ret_arr = np.concatenate([ret_arr, dr], axis=0)
            if len(act_arr) > 320000:
                keep = np.random.default_rng(seed + r_i).choice(len(act_arr), 320000, replace=False)
                obs_arr, mask_arr, act_arr, ret_arr = obs_arr[keep], mask_arr[keep], act_arr[keep], ret_arr[keep]
            print(
                f"[DAgger R{r_i}] beta={beta:.2f} 收集 {n_g} 場 rollout_rank={d_rank:.2f} "
                f"total_steps={len(act_arr)} ({time.time() - t1:.1f}s)",
                flush=True,
            )
            _fit_dataset(
                obs_arr,
                mask_arr,
                act_arr,
                ret_arr,
                max(4, epochs // 2),
                lr * (0.65 ** r_i),
                f"DAgger-R{r_i}",
            )


@torch.no_grad()
def eval_ppo(model: PPOBrain, shared: Shared, games: int, device: str, *, greedy: bool = True, hide_guide: bool = False):
    model.eval()
    envs = [TFTEnv(shared, EVAL_SEED + i, hide_guide=hide_guide) for i in range(games)]
    obs = [e.obs() for e in envs]
    active = list(range(games))
    while active:
        o = torch.as_tensor(np.stack([obs[i] for i in active]), device=device)
        m = torch.as_tensor(np.stack([envs[i].mask() for i in active]), device=device)
        logits, _ = model(o, m)
        acts = logits.argmax(-1) if greedy else Categorical(logits=logits).sample()
        nxt = []
        for i, a in zip(active, acts.tolist()):
            obs[i], _, d, _ = envs[i].step(a)
            if not d:
                nxt.append(i)
        active = nxt
    ranks = [e.result["rank"] for e in envs]
    fits = [e.result["fitness"] for e in envs]
    hps = [e.result["hp"] for e in envs]
    return (
        float(np.mean(ranks)),
        float(np.mean([r <= 4 for r in ranks])),
        float(np.mean([r == 1 for r in ranks])),
        float(np.mean(fits)),
        float(np.mean(hps)),
    )


def eval_commander(shared: Shared, games: int, *, hide_guide: bool = False):
    from tft_sim_trainer import simulate_match

    fly = _load_commander_fly()
    comps = () if hide_guide else shared.comps
    out = {}
    for tag, f in (("commander", fly), ("default", None)):
        summaries = [
            simulate_match(f, shared.catalog, shared.evaluator, comps, shared.base_curve, EVAL_SEED + i)
            for i in range(games)
        ]
        ranks = [s.rank for s in summaries]
        fits = [s.fitness for s in summaries]
        hps = [s.final_hp for s in summaries]
        out[tag] = (
            float(np.mean(ranks)),
            float(np.mean([r <= 4 for r in ranks])),
            float(np.mean([r == 1 for r in ranks])),
            float(np.mean(fits)),
            float(np.mean(hps)),
        )
    return out


HARD_SCALE = 1.35


def training_ranges(args, neurons, hard_envs=0):
    """Reserve fixed opponent slots only for autonomous 24576 training."""
    mixed = parse_scale_range(getattr(args, "opponent_scale_range", "1.0,1.0"))
    if type(hard_envs) is not int or not 0 <= hard_envs < args.envs:
        raise ValueError("hard_envs must leave at least one mixed environment")
    if hard_envs:
        if not (neurons == 24576 and args.resume and args.no_bc and args.bc_games == 0
                and args.dagger_games == 0 and args.autonomous_prob == 1.0
                and getattr(args, "low_hp_drill", 0.0) == 0.0):
            raise ValueError("Hard slots require autonomous 24576 resume without other drills")
        if mixed != (1.0, HARD_SCALE):
            raise ValueError("Keep the mixed opponent range at 1.0,1.35")
    return [(HARD_SCALE, HARD_SCALE)] * hard_envs + [mixed] * (args.envs - hard_envs)


def train(args, *, continuation=None, hard_envs=0, environment=TFTEnv, validation=None):
    """Pass hard_envs=8 with 32 environments for a quarter of steps at 1.35x."""
    if hard_envs and continuation is None:
        raise ValueError("Hard slots require an isolated continuation checkpoint")
    device = "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    shared = Shared()
    out = ROOT / args.out
    resumed_ok = args.resume
    lineage = {}
    if resumed_ok:
        model, ck_extra = load_brain_checkpoint(out, device)
        if model.obs_dim != shared.obs_dim or model.n_actions != N_ACTIONS:
            raise ValueError("Incompatible PPO checkpoint, refusing to overwrite it")
        print(f"resume from {out} (prev extra={ck_extra})")
        if "allocation" in ck_extra:
            lineage["allocation"] = ck_extra["allocation"]
        if ck_extra.get("stage") == "distillation":
            lineage["distillation"] = ck_extra
        elif "distillation" in ck_extra:
            lineage["distillation"] = ck_extra["distillation"]
    else:
        model = PPOBrain(shared.obs_dim, N_ACTIONS).to(device)
    print(f"device={device} obs_dim={shared.obs_dim} actions={N_ACTIONS} neurons={model.total_neurons}")
    scales = training_ranges(args, model.total_neurons, hard_envs)

    best_key = (float("inf"), float("inf"))
    log = []

    if not resumed_ok and not args.no_bc and args.bc_games > 0:
        pretrain_bc_and_dagger(
            model,
            shared,
            device,
            bc_games=args.bc_games,
            dagger_games=args.dagger_games,
            epochs=args.bc_epochs,
            batch_size=args.mb,
            lr=args.bc_lr,
            gamma=args.gamma,
            autonomous_prob=args.autonomous_prob,
            seed=args.seed,
        )
        er, top4, win1, fit, mhp = eval_ppo(model, shared, args.eval_games, device)
        er_auto, top4_auto, win1_auto, fit_auto, mhp_auto = eval_ppo(
            model, shared, args.eval_games, device, hide_guide=True
        )
        print(
            f"  [Warm-Start Eval] 標準: rank={er:.2f} top4={top4:.0%} top1={win1:.0%} fit={fit:.2f} hp={mhp:.1f} | "
            f"零攻略自主: rank={er_auto:.2f} top4={top4_auto:.0%} top1={win1_auto:.0%} fit={fit_auto:.2f} hp={mhp_auto:.1f}",
            flush=True,
        )
        best_key = (round(0.5 * er + 0.5 * er_auto, 4), -round(fit + fit_auto, 4))
        save_brain(
            model,
            out,
            {
                "stage": "bc_dagger",
                "eval_rank": er,
                "top4": top4,
                "top1": win1,
                "fitness": fit,
                "hp": mhp,
                "auto_eval_rank": er_auto,
                "auto_top4": top4_auto,
                "auto_fitness": fit_auto,
                "auto_hp": mhp_auto,
            },
        )
        log.append(
            {
                "upd": 0,
                "stage": "bc_dagger",
                "eval_rank": er,
                "top4": top4,
                "top1": win1,
                "fitness": fit,
                "auto_rank": er_auto,
                "auto_fitness": fit_auto,
            }
        )

    ref_model: Optional[PPOBrain] = None
    if args.kl > 0.0 and (resumed_ok or (not args.no_bc and args.bc_games > 0)):
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    offset = continuation.restore(out, opt, args) if continuation is not None else 0
    decay_updates = continuation.decay_updates if continuation is not None else args.updates
    N, T = args.envs, args.steps
    opp_scale_range = scales[-1]
    hard_finished = 0
    if hard_envs:
        print(f"[Curriculum] 固定 {HARD_SCALE} 倍環境 {hard_envs}/{N}，其餘沿用混合難度", flush=True)
    low_hp_drill = max(0.0, min(1.0, float(getattr(args, "low_hp_drill", 0.0))))
    if opp_scale_range != (1.0, 1.0) or low_hp_drill > 0.0:
        print(
            f"[Curriculum] 啟用高壓課程化訓練：opponent_scale_range={opp_scale_range} "
            f"low_hp_drill={low_hp_drill:.0%}",
            flush=True,
        )
    rng_env = np.random.default_rng(args.seed + 77)
    envs = [
        environment(
            shared,
            args.seed * 100000 + i,
            hide_guide=bool(rng_env.random() < args.autonomous_prob),
            opponent_scale_range=scales[i],
            low_hp_drill_prob=low_hp_drill,
        )
        for i in range(N)
    ]
    ep_seed = args.seed * 100000 + N
    obs = np.stack([e.obs() for e in envs])
    hist_rank: list[int] = []
    critic_warmup = 5 if ref_model is not None and args.updates >= 8 else 0

    for upd in range(1, args.updates + 1):
        t0 = time.time()
        frac = 1.0 - (offset + upd - 1) / max(1, decay_updates)
        cur_lr = args.lr * max(0.20, frac)
        for pg_opt in opt.param_groups:
            pg_opt["lr"] = cur_lr
        cur_kl_coef = args.kl * max(0.15, frac) if ref_model is not None else 0.0

        b_obs = np.zeros((T, N, shared.obs_dim), np.float32)
        b_mask = np.zeros((T, N, N_ACTIONS), bool)
        b_act = np.zeros((T, N), np.int64)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T + 1, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)

        model.eval()
        for t in range(T):
            masks = np.stack([e.mask() for e in envs])
            with torch.no_grad():
                logits, v = model(torch.as_tensor(obs, device=device), torch.as_tensor(masks, device=device))
                dist = Categorical(logits=logits)
                a = dist.sample()
                lp = dist.log_prob(a)
            b_obs[t], b_mask[t], b_val[t] = obs, masks, v.cpu().numpy()
            b_act[t], b_logp[t] = a.cpu().numpy(), lp.cpu().numpy()
            for i, e in enumerate(envs):
                o, r, d, info = e.step(int(b_act[t, i]))
                b_rew[t, i], b_done[t, i] = r, float(d)
                if d:
                    if i < hard_envs:
                        if e.opponent_scale != HARD_SCALE or not e.hide_guide:
                            raise RuntimeError("Unexpected hard environment settings")
                        hard_finished += 1
                    hist_rank.append(info["rank"])
                    o = e.reset(ep_seed, hide_guide=bool(rng_env.random() < args.autonomous_prob))
                    ep_seed += 1
                obs[i] = o

        with torch.no_grad():
            b_val[T] = model(torch.as_tensor(obs, device=device))[1].cpu().numpy()

        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + args.gamma * b_val[t + 1] * nonterm - b_val[t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        ret = adv + b_val[:T]

        f = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=device)  # noqa: E731
        o_, m_, a_, lp_, adv_, ret_ = f(b_obs), f(b_mask), f(b_act), f(b_logp), f(adv), f(ret)
        adv_ = (adv_ - adv_.mean()) / (adv_.std() + 1e-8)

        model.train()
        idx = np.arange(T * N)
        ent_val, kl_val = 0.0, 0.0
        vf_only = offset + upd <= critic_warmup

        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, len(idx), args.mb):
                j = torch.as_tensor(idx[s:s + args.mb], device=device)
                logits, v = model(o_[j], m_[j])
                vl = 0.5 * (ret_[j] - v).pow(2).mean()
                if vf_only:
                    loss = args.vf * vl
                else:
                    dist = Categorical(logits=logits)
                    nlp = dist.log_prob(a_[j])
                    ratio = torch.exp(torch.clamp(nlp - lp_[j], -5.0, 5.0))
                    pg = -torch.min(
                        ratio * adv_[j],
                        torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_[j],
                    ).mean()
                    ent = dist.entropy().mean()
                    ent_val = float(ent.item())
                    loss = pg + args.vf * vl - args.ent * ent
                    if ref_model is not None and cur_kl_coef > 0.0:
                        with torch.no_grad():
                            ref_logits, _ = ref_model(o_[j], m_[j])
                            ref_logp = F.log_softmax(ref_logits, dim=-1)
                            ref_p = ref_logp.exp()
                        cur_logp = F.log_softmax(logits, dim=-1)
                        kl = (ref_p * (ref_logp - cur_logp) * m_[j].float()).sum(dim=-1).mean()
                        kl_val = float(kl.item())
                        loss = loss + cur_kl_coef * kl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        recent = hist_rank[-200:]
        mr = float(np.mean(recent)) if recent else float("nan")
        print(
            f"upd {upd}/{args.updates} eps={len(hist_rank)} rank(train,last200)={mr:.2f} "
            f"ent={ent_val:.2f} kl={kl_val:.3f} {time.time() - t0:.1f}s",
            flush=True,
        )

        if upd % args.eval_every == 0 or upd == args.updates:
            if validation is not None:
                if continuation is None or args.eval_every != args.updates:
                    raise ValueError("Isolated final checkpoint required")
                stats = validation(model,shared,device,envs)
                if not all(math.isfinite(x) for x in stats) or not 1 <= stats[0] <= 8:
                    raise ValueError("Invalid isolated validation")
                best_key = (stats[0], -stats[1])
                log.append(dict(upd=upd))
                save_brain(model, out, {**lineage, "stage":"ppo", "seed":args.seed,
                                        "upd":upd, "auto_rank":stats[0], "auto_top4":stats[1],
                                        "environment":environment.__name__,
                                        "parent":continuation.previous["sha256"]})
                continue
            er, top4, win1, fit, mhp = eval_ppo(model, shared, args.eval_games, device)
            er_auto, top4_auto, win1_auto, fit_auto, mhp_auto = eval_ppo(
                model, shared, args.eval_games, device, hide_guide=True
            )
            print(
                f"  eval greedy: rank={er:.2f} top4={top4:.0%} top1={win1:.0%} fit={fit:.2f} hp={mhp:.1f} | "
                f"autonomous(無攻略): rank={er_auto:.2f} top4={top4_auto:.0%} fit={fit_auto:.2f} hp={mhp_auto:.1f}",
                flush=True,
            )
            log.append(
                {
                    "upd": upd,
                    "train_rank": mr,
                    "eval_rank": er,
                    "top4": top4,
                    "top1": win1,
                    "fitness": fit,
                    "auto_rank": er_auto,
                    "auto_top4": top4_auto,
                    "auto_fitness": fit_auto,
                }
            )
            if hard_envs:
                log[-1]["opponent_mix"] = dict(
                    seed=args.seed, fixed_scale=HARD_SCALE, fixed_envs=hard_envs,
                    mixed_envs=N - hard_envs, mixed_range=opp_scale_range,
                    fixed_steps=hard_envs * T * upd, mixed_steps=(N - hard_envs) * T * upd,
                    fixed_episodes=hard_finished, mixed_episodes=len(hist_rank) - hard_finished,
                )
                print(f"[Curriculum] 專項完賽 {hard_finished}，混合完賽 {len(hist_rank) - hard_finished}",
                      flush=True)
            cand_key = (round(0.5 * er + 0.5 * er_auto, 4), -round(fit + fit_auto, 4))
            if getattr(args, "keep_evals", False):
                save_brain(model, out.with_name(f"{out.stem}_u{upd}.pt"),
                           {**lineage, **log[-1], "stage": "ppo", "seed": args.seed})
            if cand_key < best_key:
                best_key = cand_key
                save_brain(
                    model,
                    out,
                    {
                        **lineage,
                        "stage": "ppo",
                        "seed": args.seed,
                        "eval_rank": er,
                        "top4": top4,
                        "top1": win1,
                        "fitness": fit,
                        "hp": mhp,
                        "auto_eval_rank": er_auto,
                        "auto_top4": top4_auto,
                        "auto_fitness": fit_auto,
                        "auto_hp": mhp_auto,
                        "upd": upd,
                    },
                )
                if ref_model is not None and (0.5 * er + 0.5 * er_auto) <= 1.25:
                    ref_model.load_state_dict(model.state_dict())
                print(f"  saved {out.name} (best rank={er:.2f} auto_rank={er_auto:.2f} fit={fit:.2f})", flush=True)
            (ROOT / "reports").mkdir(exist_ok=True)
            (ROOT / "reports" / "ppo_train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    if continuation is not None:
        if not log or log[-1]["upd"] != args.updates or not math.isfinite(best_key[0]):
            raise RuntimeError("Missing final PPO evaluation")
        continuation.publish(out, opt, offset + args.updates)
    if out.exists():
        model = load_brain(out, device)
    return model, shared, device


def run_benchmark(model: PPOBrain, shared: Shared, games: int, device: str) -> None:
    er, t4, w1, fit, mhp = eval_ppo(model, shared, games, device, hide_guide=False)
    base = eval_commander(shared, games, hide_guide=False)
    print(f"\n=== 同種子標準對照 ({games} 場, 種子 {EVAL_SEED} 起) ===")
    print(f"PPO {model.total_neurons} (greedy)   : avg_rank={er:.2f} top4={t4:.0%} top1={w1:.0%} fitness={fit:.2f} avg_hp={mhp:.1f}")
    for k, v in base.items():
        print(f"{k:<20}: avg_rank={v[0]:.2f} top4={v[1]:.0%} top1={v[2]:.0%} fitness={v[3]:.2f} avg_hp={v[4]:.1f}")

    er_a, t4_a, w1_a, fit_a, mhp_a = eval_ppo(model, shared, games, device, hide_guide=True)
    base_a = eval_commander(shared, games, hide_guide=True)
    print(f"\n=== 同種子【零攻略純自主組陣】對照 ({games} 場, 無 choko_meta 陣容表) ===")
    print(f"PPO {model.total_neurons} (自主學習) : avg_rank={er_a:.2f} top4={t4_a:.0%} top1={w1_a:.0%} fitness={fit_a:.2f} avg_hp={mhp_a:.1f}")
    for k, v in base_a.items():
        print(f"{k + ' (無攻略)':<20}: avg_rank={v[0]:.2f} top4={v[1]:.0%} top1={v[2]:.0%} fitness={v[3]:.2f} avg_hp={v[4]:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--mb", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.12)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--kl", type=float, default=0.08)
    p.add_argument("--bc-games", type=int, default=120)
    p.add_argument("--dagger-games", type=int, default=72)
    p.add_argument("--bc-epochs", type=int, default=20)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--no-bc", action="store_true")
    p.add_argument("--autonomous-prob", type=float, default=0.5)
    p.add_argument(
        "--opponent-scale-range",
        default="1.0,1.0",
        help="離線對手戰力倍率區間，例如 1.10,1.30（預設 1.0,1.0 向下相容）",
    )
    p.add_argument(
        "--low-hp-drill",
        type=float,
        default=0.0,
        help="後期殘血鎖血演練機率 0.0~1.0，例如 0.2（預設 0.0 向下相容）",
    )
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="ppo_best.pt")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-evals", action="store_true", help="另存每個評估點的模型")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.updates, a.envs, a.steps, a.mb = 2, 8, 32, 128
        a.bc_games, a.dagger_games, a.bc_epochs = 16, 8, 12
        a.eval_every, a.eval_games, a.games, a.out = 2, 4, 4, "ppo_smoke.pt"
    if a.eval_only:
        device = "cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu"
        shared = Shared()
        model = load_brain(ROOT / a.out, device)
    else:
        model, shared, device = train(a)
        model.eval()
    run_benchmark(model, shared, a.games, device)


if __name__ == "__main__":
    main()
