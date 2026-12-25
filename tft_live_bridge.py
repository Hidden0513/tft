"""實戰橋接層：支援 8192 神經元端到端 PPO 自主大腦（--brain ppo）與 CommanderFly（--brain commander）雙引擎切換。

設計原則：
1. 完整沿用既有 BoardPlan 的座標、雙幀像素驗證、裝備合成與 RecycleTrial 回收流程。
2. 當啟用 --brain ppo（且 ppo_best.pt 存在）時：
   - 所有決策（DEPLOY 上棋、SWAP 替換、SHOP_1..5 買牌、SELL 賣牌、F_LEVEL 升等、D_REROLL 刷牌、WAIT）
     均由 8192 神經元 PPOBrain 直接對原子動作遮罩做前向推論選出，完全不經 UnifiedEvaluator / StrategyWeights。
   - 支援實戰對局中的線上自主強化學習（PPOOnlineLearner）：每回合依血量變化累積獎勵、完賽結算名次安全微調權重，
     未完賽或中途退出自動回滾快照不汙染存檔。
   - 直接輸出 PPOBrain.activity_ui()（8192 顆真實神經元放電）驅動 FLYLOCK 3D 腦波點雲。
3. 當指定 --brain commander（或尚未訓練出 ppo_best.pt 時自動退回）則維持原有 CommanderFly + UnifiedEvaluator 流程。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from typing import Iterable, Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
import torch
from torch.distributions import Categorical

from tft_auto_queue import RANK_REWARDS
from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import (
    ActionCandidate,
    Catalog,
    GameState,
    MAX_BENCH,
    MAX_LEVEL,
    StrategyWeights,
    UnifiedEvaluator,
    UnitState,
    simulate_add_unit,
)
from tft_ppo_brain import PPOBrain, PPOOnlineLearner, load_brain, save_brain
from tft_ppo_env import (
    A_BUY,
    A_DEPLOY,
    A_END,
    A_LEVEL,
    A_RETURN,
    A_REROLL,
    A_SELL_BENCH,
    A_SELL_BOARD,
    A_SWAP,
    MAX_ACTIONS_PER_ROUND,
    MAX_BOARD,
    MAX_ROLLS_PER_ROUND,
    N_ACTIONS,
    Shared,
    action_name,
    stage_to_index,
)


@dataclass(frozen=True)
class LiveDecision:
    act_code: str
    neural_24: list[float]  # 相容舊欄位名；PPO 模式下攜帶完整 8192 維正規化神經元活化
    weights: StrategyWeights
    candidate: ActionCandidate
    sell_target: Optional[tuple[int, int, str, str]] = None  # (x, y+48, name, reason)
    summary: str = ""


def _shop_slots_bought_since_roll(used: Sequence[str]) -> set[int]:
    bought: set[int] = set()
    for code in used:
        if code == "D_REROLL":
            bought.clear()
        elif code.startswith("SHOP_"):
            try:
                bought.add(int(code.split("_")[1]) - 1)
            except ValueError:
                pass
    return bought


def _bench_slot_index(x: int) -> int:
    return round((x - 408) / 121)


def _resolve_torch_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


class LiveCommanderBridge:
    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        source_path: Path | str | None = None,
        commander_path: Path | str | None = None,
        ppo_path: Path | str | None = None,
        brain: str = "ppo",
        device: str = "auto",
        autonomous: bool = False,
        catalog: Catalog | None = None,
        commander: Optional[CommanderFly] = None,
        ppo_brain: Optional[PPOBrain] = None,
    ):
        root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        src = Path(source_path) if source_path else (root / "choko_s19_source.json")
        cmd_file = Path(commander_path) if commander_path else (root / "commander_best.npz")
        ppo_file = Path(ppo_path) if ppo_path else (root / "ppo_best.pt")

        self.root = root
        self.device = _resolve_torch_device(device)
        self.autonomous = bool(autonomous)
        self.requested_brain = brain
        self.catalog = catalog if catalog is not None else Catalog.from_source_file(src)
        self.evaluator = UnifiedEvaluator(self.catalog)

        self.ppo_path: Path = ppo_file
        self.ppo_brain: Optional[PPOBrain] = ppo_brain
        self.ppo_shared: Optional[Shared] = None
        self.ppo_learner: Optional[PPOOnlineLearner] = None

        self.commander: Optional[CommanderFly] = commander
        self.commander_path: Path = cmd_file

        if brain in ("ppo", "auto"):
            try:
                shared = Shared(source_path=src if src.exists() else None)
                if self.ppo_brain is None and ppo_file.exists():
                    loaded = load_brain(ppo_file, device=self.device)
                    if loaded.obs_dim == shared.obs_dim and loaded.n_actions == N_ACTIONS:
                        self.ppo_brain = loaded
                    else:
                        print(
                            f"[PPO大腦] {ppo_file.name} 維度 ({loaded.obs_dim}) 與目前環境 ({shared.obs_dim}) 不符，退回 CommanderFly"
                        )
                if self.ppo_brain is not None:
                    self.ppo_brain = self.ppo_brain.to(self.device)
                    self.ppo_brain.eval()
                    self.ppo_shared = shared
                    self.ppo_learner = PPOOnlineLearner(self.ppo_brain, device=self.device)
                    self.ppo_learner.capture_snapshot()
                    print(
                        f"[PPO大腦] 已啟用 8192 神經元端到端自主決策大腦 "
                        f"({ppo_file.name if ppo_file.exists() else 'in-memory'}, device={self.device}, "
                        f"零攻略自主={self.autonomous})"
                    )
            except Exception as exc:
                print(f"[PPO大腦] 載入失敗（{exc}），自動退回 CommanderFly")
                self.ppo_brain = None
                self.ppo_shared = None
                self.ppo_learner = None

        if self.commander is None and cmd_file.exists():
            try:
                self.commander = CommanderFly.load(cmd_file)
                if self.ppo_brain is None:
                    print(
                        f"[指揮官] 已載入離線演化冠軍 {cmd_file.name} "
                        f"(Gen {self.commander.gen}, 驗證適應度 {self.commander.fitness:+.2f})"
                    )
            except Exception as exc:
                print(f"[指揮官] 載入 {cmd_file.name} 失敗（{exc}），改用預設統一評分權重")
                self.commander = None
        elif self.commander is None and self.ppo_brain is None:
            print("[指揮官] 未偵測到權重檔，使用預設統一評分權重")

        self.active_brain: str = "ppo" if (brain in ("ppo", "auto") and self.ppo_brain is not None) else "commander"

        self.last_level: int = 1
        self.last_hp: Optional[int] = None
        self.last_stage: Optional[str] = None
        self.pvp_wins: int = 0
        self.pvp_total: int = 0
        self.sell_failed_slots: set[int] = set()
        self.failed_shop_slots: set[int] = set()
        self.just_bought_this_stage: set[str] = set()
        self._last_recorded_sig: Optional[tuple[str, int, int]] = None
        self._match_settled: bool = False
        self.last_weights: StrategyWeights = StrategyWeights()
        self.last_action_biases: dict[str, float] = {}
        self.last_neural_24: list[float] = [0.05] * (8192 if self.active_brain == "ppo" else 96)

    def persist_ppo(self, reason: str = "實戰自主學習") -> None:
        if self.ppo_brain is None:
            return
        try:
            bak = self.ppo_path.with_name(self.ppo_path.stem + ".backup.pt")
            if self.ppo_path.exists() and not bak.exists():
                shutil.copy2(self.ppo_path, bak)
            updates = self.ppo_learner.online_updates if self.ppo_learner is not None else 0
            save_brain(self.ppo_brain, self.ppo_path, {"online_updates": updates, "reason": reason})
            print(f"[PPO大腦][自主學習] 已安全更新權重至 {self.ppo_path.name}（{reason}，累計實戰進化 {updates} 場）")
        except Exception as exc:
            print(f"[PPO大腦][自主學習] 存檔失敗：{exc}")

    def persist_commander(self, reason: str = "持續學習") -> None:
        if self.commander is None:
            return
        try:
            bak = self.commander_path.with_name(self.commander_path.stem + ".backup.npz")
            if self.commander_path.exists() and not bak.exists():
                shutil.copy2(self.commander_path, bak)
            self.commander.save(self.commander_path)
            print(
                f"[指揮官][持續學習] 已自動存檔至 {self.commander_path.name}"
                f"（{reason}，累計微調 {getattr(self.commander, 'online_updates', 0)} 次）"
            )
        except Exception as exc:
            print(f"[指揮官][持續學習] 存檔失敗：{exc}")

    def on_match_end(self, rank: int) -> Optional[float]:
        """完賽讀到正式名次 (1..8) 時觸發端到端 PPO 自主學習更新並存檔。"""
        if rank not in RANK_REWARDS or self._match_settled:
            return None
        self._match_settled = True
        if self.active_brain == "ppo" and self.ppo_learner is not None:
            term_r = RANK_REWARDS[rank] / 10.0
            n_steps = len(self.ppo_learner.act_buf)
            loss = self.ppo_learner.finish_episode_update(terminal_reward=term_r, min_steps=3, epochs=2)
            if n_steps >= 3:
                self.persist_ppo(f"完賽第 {rank} 名 ({n_steps} 步決策)")
            return loss
        return None

    def abort_match(self) -> None:
        """中途離開或未完賽：回滾本場未結算權重快照，嚴防殘局汙染大腦。"""
        if self.ppo_learner is not None and not self._match_settled:
            self.ppo_learner.restore_snapshot()

    def reset_match(self) -> None:
        if self.active_brain == "ppo" and self.ppo_learner is not None:
            if not self._match_settled:
                # 若上一場未讀到結算名次，安全丟棄未結算軌跡並回滾快照
                self.ppo_learner.restore_snapshot()
            self.ppo_learner.capture_snapshot()
        elif self.pvp_total > 0 and self.commander is not None:
            self.persist_commander(f"完賽存檔 勝場={self.pvp_wins}/{self.pvp_total}")

        self.last_level = 1
        self.last_hp = None
        self.last_stage = None
        self.pvp_wins = 0
        self.pvp_total = 0
        self.sell_failed_slots.clear()
        self.failed_shop_slots.clear()
        self.just_bought_this_stage.clear()
        self._last_recorded_sig = None
        self._match_settled = False
        if self.commander is not None and hasattr(self.commander, "reset_memory"):
            self.commander.reset_memory()

    def on_stage_change(self, stage: str, hp: Optional[int]) -> None:
        if stage and stage != self.last_stage:
            if (
                self.last_stage
                and not self.last_stage.startswith("1-")
                and not self.last_stage.endswith(("-4", "-7"))
                and self.last_hp is not None
                and hp is not None
            ):
                self.pvp_total += 1
                if hp >= self.last_hp:
                    self.pvp_wins += 1
                    if self.active_brain == "ppo" and self.ppo_learner is not None:
                        self.ppo_learner.add_reward(0.03)
                    elif self.commander is not None and hasattr(self.commander, "online_learn"):
                        self.commander.online_learn(0.25)
                else:
                    drop = self.last_hp - hp
                    if 0 < drop <= 40:
                        if self.active_brain == "ppo" and self.ppo_learner is not None:
                            self.ppo_learner.add_reward(-0.0025 * drop)
                        elif self.commander is not None and hasattr(self.commander, "online_learn"):
                            self.commander.online_learn(-min(1.0, drop / 12.0))
                if self.active_brain != "ppo" and self.pvp_total % 4 == 0:
                    self.persist_commander(f"對局中第 {self.pvp_total} 回合")
            self.last_stage = stage
            self.sell_failed_slots.clear()
            self.failed_shop_slots.clear()
            self.just_bought_this_stage.clear()
            self._last_recorded_sig = None
        if hp is not None and 0 < hp <= 100:
            self.last_hp = int(hp)

    @property
    def recent_win_rate(self) -> float:
        return self.pvp_wins / float(self.pvp_total) if self.pvp_total > 0 else 0.5

    def sync_level(self, observed_level: Optional[int], board_len: int) -> int:
        if observed_level is not None and 1 <= int(observed_level) <= MAX_LEVEL:
            self.last_level = max(self.last_level, int(observed_level))
        return max(self.last_level, min(MAX_LEVEL, max(1, int(board_len))))

    # ------------------------------------------------------------------
    # PPO 8192 端到端編碼與記錄工具
    # ------------------------------------------------------------------
    def _encode_ppo_state(self, state: GameState, used: Sequence[str]) -> np.ndarray:
        assert self.ppo_shared is not None
        st_str = state.stage or (self.last_stage or "2-1")
        s_idx, major, minor = stage_to_index(st_str)
        is_pve = (major == 1) or (minor == 7)
        is_carousel = (major >= 2) and (minor == 4)
        hp_val = state.hp if state.hp is not None else (self.last_hp if self.last_hp is not None else 100)
        return self.ppo_shared.encode_obs(
            hp=hp_val,
            gold=max(0, int(state.gold or 0)),
            level=state.level,
            xp=state.xp,
            streak=state.streak,
            s_idx=s_idx,
            major=major,
            minor=minor,
            is_pve=is_pve,
            is_carousel=is_carousel,
            actions_this_round=min(MAX_ACTIONS_PER_ROUND, len(used)),
            rolls_this_round=min(MAX_ROLLS_PER_ROUND, used.count("D_REROLL")),
            board=state.board[:MAX_BOARD],
            bench=state.bench[:MAX_BENCH],
            shop=state.shop[:5],
            win_rate=self.recent_win_rate,
            core_targets=state.core_targets,
            flex_targets=state.flex_targets,
            hide_guide=self.autonomous,
        )

    def _record_ppo_action(
        self,
        stage: str,
        used_len: int,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        action: int,
        logits_1d: torch.Tensor,
        val_scalar: float,
    ) -> None:
        if self.ppo_learner is None or action == A_END:
            return
        sig = (stage, used_len, action)
        if sig == self._last_recorded_sig:
            return
        self._last_recorded_sig = sig
        dist = Categorical(logits=logits_1d)
        lp = float(dist.log_prob(torch.tensor(action, device=self.device)).item())
        self.ppo_learner.record_step(obs_np, mask_np, action, lp, val_scalar)

    # ------------------------------------------------------------------
    def infer_weights(
        self,
        state: GameState,
        *,
        locked: bool,
        shop_hits: Optional[Sequence[float]] = None,
    ) -> tuple[StrategyWeights, list[float]]:
        pn = extract_macro_pn(
            state,
            self.catalog,
            locked=locked,
            shop_hits=shop_hits,
            recent_win_rate=self.recent_win_rate,
        )
        if self.commander is not None:
            weights, raw_mbon, neural_96 = self.commander.forward(pn)
            self.last_action_biases = self.commander.action_biases_from_raw(raw_mbon)
        else:
            weights = StrategyWeights()
            self.last_action_biases = {}
            pn_vis = np.clip(pn.reshape(8, 3).max(axis=1) * 1.15, 0.12, 1.0)
            neural_96 = np.concatenate([pn_vis, np.full(88, 0.35, dtype=np.float32)]).tolist()
        self.last_weights = weights
        if self.active_brain != "ppo":
            self.last_neural_24 = neural_96
        return weights, self.last_neural_24

    def pulse(self, gold: Optional[int] = None, hp: Optional[int] = None, stage: str = "") -> list[float]:
        """非決策畫面時回傳 8192 大腦或指揮官真實神經活化，供 FLYLOCK 3D 儀表板顯示。"""
        st = GameState(
            level=self.last_level,
            gold=max(0, int(gold or 0)),
            stage=stage or (self.last_stage or "2-1"),
            hp=hp if hp is not None else self.last_hp,
        )
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(st, ())
            obs_t = torch.as_tensor(obs_np[None], device=self.device)
            self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
            return self.last_neural_24
        if self.commander is None:
            return list(self.last_neural_24)
        pn = extract_macro_pn(st, self.catalog, recent_win_rate=self.recent_win_rate)
        self.last_neural_24 = self.commander.activity(pn)
        return self.last_neural_24

    def _compute_place_dest(self, board_plan, name: Optional[str], safe_level: int, board, front, back, front_dest):
        suggested = board_plan.guide.position(name, safe_level)
        ranged = board_plan.stats.get(name, {}).get("range", 1) > 2
        place_dest = front_dest
        if ranged:
            place_dest = next(
                (
                    (u, 635)
                    for u in (1305, 607, 1195, 722, 1080, 836, 957)
                    if all(abs(u - v) > 85 for v, _ in back)
                ),
                None,
            )
        if suggested:
            row, col = suggested
            if ranged and row < 2:
                row = 3
            tx = (607, 722, 836, 957, 1080, 1195, 1305)[col]
            ty = (410, 480, 555, 635)[row]
            if all(abs(u - tx) > 85 or abs(v + 48 - ty) > 52 for u, v in board):
                place_dest = (tx, ty)
        if not place_dest:
            row_order = (635, 555, 480, 410) if ranged else (441, 480, 555, 635)
            col_order = (
                (1305, 607, 1195, 722, 1080, 836, 957)
                if ranged
                else (957, 1080, 836, 1195, 722, 1305, 607)
            )
            place_dest = next(
                (
                    (tx, ty)
                    for ty in row_order
                    for tx in col_order
                    if all(abs(u - tx) > 85 or abs(v + 48 - ty) > 52 for u, v in board)
                ),
                None,
            )
        return place_dest

    def choose_board_plan(
        self,
        board_plan,
        frame,
        level: Optional[int],
        used: Sequence[str],
        *,
        board_positions: Optional[Sequence[tuple[int, int]]] = None,
        bench_positions: Optional[Sequence[tuple[int, int]]] = None,
        has_open_space: Optional[bool] = None,
        stage: str = "",
        hp: Optional[int] = None,
        gold: Optional[int] = None,
        streak: int = 0,
        core_names: Iterable[str] = (),
        shop_names: Sequence[Optional[str]] = (),
        allow_equip: bool = True,
    ):
        """決定 BENCH / POSITION / SWAP / EQUIP，回傳與 BoardPlan.plan() 完全相容的 tuple。"""
        if board_positions is None or bench_positions is None:
            from tft_board import roster

            board, bench = roster(frame)
        else:
            board, bench = list(board_positions), list(bench_positions)

        if not bench or not board:
            return None
        safe_level = self.sync_level(level, len(board))
        if not level or len(board) > safe_level:
            return None

        if has_open_space is None:
            from tft_board import has_space

            open_space = has_space(frame)
        else:
            open_space = bool(has_open_space)

        state = GameState.from_board_plan(
            board_plan,
            board_positions=board,
            bench_positions=bench,
            shop_names=shop_names,
            gold=gold,
            level=safe_level,
            stage=stage,
            hp=hp,
            streak=streak,
            core_names=core_names,
            catalog=self.catalog,
        )

        front = [p for p in board if p[1] < 475]
        back = [p for p in board if p[1] >= 475]

        def front_target():
            for x in (957, 1080, 836, 1195, 722, 1305, 607):
                if all(abs(x - u) > 85 for u, _ in front):
                    return (x, 441)
            return None

        front_dest = front_target()

        # ==============================================================
        # 模式 A：8192 神經元 PPO 端到端決策（不呼叫 UnifiedEvaluator）
        # ==============================================================
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(state, used)
            obs_t = torch.as_tensor(obs_np[None], device=self.device)

            # 1. 上棋（DEPLOY）
            if len(board) < safe_level and open_space and used.count("BENCH") < 2:
                dep_mask = np.zeros(N_ACTIONS, dtype=bool)
                valid_dep_slots: dict[int, tuple[int, int, Optional[str]]] = {}
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    bslot_i = _bench_slot_index(bx)
                    if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(
                        board_plan, "bench_failed_slots", ()
                    ):
                        continue
                    name = board_plan.known.get(bx)
                    if not board_plan.can_fit(name, safe_level, board):
                        continue
                    dep_mask[A_DEPLOY + bi] = True
                    valid_dep_slots[A_DEPLOY + bi] = (bx, by, name)
                if valid_dep_slots:
                    with torch.no_grad():
                        logits, val = self.ppo_brain(obs_t, torch.as_tensor(dep_mask[None], device=self.device))
                        self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                    best_a = int(logits[0].argmax(-1).item())
                    bx, by, name = valid_dep_slots[best_a]
                    place_dest = self._compute_place_dest(
                        board_plan, name, safe_level, board, front, back, front_dest
                    )
                    if place_dest:
                        self._record_ppo_action(
                            stage, len(used), obs_np, dep_mask, best_a, logits[0], float(val[0].item())
                        )
                        return "BENCH", (bx, by + 47), place_dest, len(board)

            # 2. 前排近戰補位（POSITION）
            melee_back = [
                p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
            ]
            if len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
                x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
                return "POSITION", (x, y + 48), front_dest, len(front)

            # 3. 滿人口替換（SWAP）：由 PPOBrain 直接比較 SWAP(bi, fj) 與 A_END logits
            if len(board) == safe_level and not board_plan.pending_pair and used.count("SWAP") < 1:
                sw_mask = np.zeros(N_ACTIONS, dtype=bool)
                sw_mask[A_END] = True
                swap_meta: dict[int, tuple[int, int, int, int, str, str]] = {}
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    bn = board_plan.known.get(bx)
                    if not bn or board_plan.stats.get(bn, {}).get("slots", 1) != 1:
                        continue
                    for fj, fu in enumerate(state.board[:MAX_BOARD]):
                        if fu.slot_key is None:
                            continue
                        fx, fy = fu.slot_key
                        fn = board_plan.roles.get((fx, fy))
                        if not fn or fn == bn or (fx, fy) in board_plan.itemized:
                            continue
                        if board_plan.stats.get(fn, {}).get("slots", 1) != 1:
                            continue
                        pair_key = (_bench_slot_index(bx), round(fx / 40), round(fy / 40))
                        if pair_key in board_plan.swap_failed:
                            continue
                        act_idx = A_SWAP + bi * MAX_BOARD + fj
                        sw_mask[act_idx] = True
                        swap_meta[act_idx] = (bx, by, fx, fy, bn, fn)
                if swap_meta:
                    with torch.no_grad():
                        logits, val = self.ppo_brain(obs_t, torch.as_tensor(sw_mask[None], device=self.device))
                        self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                    best_a = int(logits[0].argmax(-1).item())
                    if best_a != A_END and best_a in swap_meta:
                        bx, by, fx, fy, bn, fn = swap_meta[best_a]
                        self._record_ppo_action(
                            stage, len(used), obs_np, sw_mask, best_a, logits[0], float(val[0].item())
                        )
                        return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)

            # 4. 裝備合成與穿戴
            if allow_equip and frame is not None and used.count("EQUIP") < 4:
                return board_plan.equip(frame, board, strict=bool(board_plan.observed_stage))
            return None

        # ==============================================================
        # 模式 B：CommanderFly + UnifiedEvaluator 傳統模式
        # ==============================================================
        weights, _ = self.infer_weights(state, locked=bool(state.all_targets()))
        board_actions = self.evaluator.evaluate_actions(
            state,
            weights,
            include_board_moves=True,
            include_economy=False,
            min_swap_delta=0.65,
        )

        if len(board) < safe_level and open_space and used.count("BENCH") < 2:
            for cand in board_actions:
                if cand.kind != "DEPLOY" or cand.bench_key is None:
                    continue
                bx, by = cand.bench_key
                bslot_i = _bench_slot_index(bx)
                if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(
                    board_plan, "bench_failed_slots", ()
                ):
                    continue
                name = board_plan.known.get(bx)
                if not board_plan.can_fit(name, safe_level, board):
                    continue
                place_dest = self._compute_place_dest(board_plan, name, safe_level, board, front, back, front_dest)
                if place_dest:
                    return "BENCH", (bx, by + 47), place_dest, len(board)

        melee_back = [
            p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
        ]
        if len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
            x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
            return "POSITION", (x, y + 48), front_dest, len(front)

        if len(board) == safe_level and not board_plan.pending_pair and used.count("SWAP") < 1:
            for cand in board_actions:
                if cand.kind != "SWAP" or cand.bench_key is None or cand.board_key is None:
                    continue
                bx, by = cand.bench_key
                fx, fy = cand.board_key
                bn = board_plan.known.get(bx)
                fn = board_plan.roles.get((fx, fy))
                if not bn or not fn or (fx, fy) in board_plan.itemized:
                    continue
                if (
                    board_plan.stats.get(bn, {}).get("slots", 1) != 1
                    or board_plan.stats.get(fn, {}).get("slots", 1) != 1
                ):
                    continue
                pair_key = (_bench_slot_index(bx), round(fx / 40), round(fy / 40))
                if pair_key in board_plan.swap_failed:
                    continue
                return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)

        if allow_equip and frame is not None and used.count("EQUIP") < 4:
            return board_plan.equip(frame, board, strict=bool(board_plan.observed_stage))
        return None

    def decide_economy(
        self,
        board_plan,
        frame,
        shop_names: Sequence[Optional[str]],
        gold: Optional[int],
        level: Optional[int],
        used: Sequence[str],
        *,
        board_positions: Optional[Sequence[tuple[int, int]]] = None,
        bench_positions: Optional[Sequence[tuple[int, int]]] = None,
        stage: str = "",
        hp: Optional[int] = None,
        streak: int = 0,
        core_names: Iterable[str] = (),
        shop_hits: Optional[Sequence[float]] = None,
        blocked_orb: bool = False,
        allow_sell: bool = True,
        in_prep: bool = True,
        board_full_ui: Optional[bool] = None,
    ) -> LiveDecision:
        """決定本拍經濟動作（SHOP_1..5 / SELL / F_LEVEL / D_REROLL / WAIT）。"""
        if board_positions is None or bench_positions is None:
            from tft_board import roster

            board, bench = roster(frame)
        else:
            board, bench = list(board_positions), list(bench_positions)

        safe_level = self.sync_level(level, len(board))
        state = GameState.from_board_plan(
            board_plan,
            board_positions=board,
            bench_positions=bench,
            shop_names=shop_names,
            gold=gold,
            level=safe_level,
            stage=stage,
            hp=hp,
            streak=streak,
            core_names=core_names,
            catalog=self.catalog,
        )
        if board_full_ui and len(state.board) < state.level:
            pad = tuple(UnitState(name=None) for _ in range(state.level - len(state.board)))
            state = replace(state, board=state.board + pad)

        bought_slots = _shop_slots_bought_since_roll(used)
        total_buys = sum(code.startswith("SHOP_") for code in used)
        sell_limit = 2 if ((gold or 0) >= 50 or len(bench) >= 9) else 1
        sells_done = used.count("SELL")
        sell_misses = used.count("SELL_MISS")
        can_sell = allow_sell and sells_done < sell_limit and sell_misses < 2
        bench_full = len(bench) >= 9 or bool(getattr(board_plan, "blocked", False))

        # ==============================================================
        # 模式 A：8192 神經元 PPO 端到端經濟決策（不呼叫 UnifiedEvaluator）
        # ==============================================================
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(state, used)
            obs_t = torch.as_tensor(obs_np[None], device=self.device)
            neural_ui = self.ppo_brain.activity_ui(obs_t)
            self.last_neural_24 = neural_ui
            dummy_w = self.last_weights

            if not in_prep:
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_or_transition")
                return LiveDecision("WAIT", neural_ui, dummy_w, wait, summary="PPO:WAIT(戰鬥/轉場等待)")

            if gold is None or not any(shop_names):
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="no_shop_or_gold")
                return LiveDecision("WAIT", neural_ui, dummy_w, wait, summary="PPO:WAIT(無商店/金幣)")

            m = np.zeros(N_ACTIONS, dtype=bool)
            m[A_END] = True

            shop_notes: dict[int, tuple[str, str]] = {}
            for si in range(min(5, len(state.shop))):
                if si in bought_slots or si in self.failed_shop_slots or total_buys >= 6:
                    continue
                cname = state.shop[si]
                info = self.catalog.get(cname) if cname else None
                if not info or gold < info.cost:
                    continue
                res = simulate_add_unit(state.board, state.bench, UnitState(name=info.name, star=1), state.max_bench)
                if res is None:
                    continue
                is_merge = res[2] > 0
                if bench_full and not is_merge:
                    continue
                if bench_full and info.name in getattr(board_plan, "merge_failed", set()):
                    continue
                m[A_BUY + si] = True
                shop_notes[si] = (info.name, "merge_buy" if is_merge else "ppo_buy")

            sell_meta: dict[int, tuple[int, int, str]] = {}
            if can_sell:
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if not bu.name or bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    if _bench_slot_index(bx) in self.sell_failed_slots:
                        continue
                    if bu.name in self.just_bought_this_stage and not blocked_orb:
                        continue
                    m[A_SELL_BENCH + bi] = True
                    sell_meta[bi] = (bx, by, bu.name)

            if gold >= 4 and safe_level < MAX_LEVEL and used.count("F_LEVEL") < 8:
                m[A_LEVEL] = True
            if gold >= 2 and used.count("D_REROLL") < min(12, MAX_ROLLS_PER_ROUND):
                m[A_REROLL] = True

            if blocked_orb and bench_full and can_sell and sell_meta:
                m[:] = False
                for bi in sell_meta:
                    m[A_SELL_BENCH + bi] = True

            with torch.no_grad():
                logits, val = self.ppo_brain(obs_t, torch.as_tensor(m[None], device=self.device))
            l1d = logits[0]
            v_pred = float(val[0].item())
            best_a = int(l1d.argmax(-1).item())
            margin = float((l1d[best_a] - l1d[A_END]).item()) if m[A_END] else float(l1d[best_a].item())

            self._record_ppo_action(stage, len(used), obs_np, m, best_a, l1d, v_pred)

            if A_BUY <= best_a < A_SELL_BENCH:
                si = best_a - A_BUY
                uname, note = shop_notes[si]
                self.just_bought_this_stage.add(uname)
                code = f"SHOP_{si + 1}"
                cand = ActionCandidate(
                    kind="BUY", score=v_pred, delta=margin, shop_slot=si, unit_name=uname, note=note
                )
                return LiveDecision(
                    act_code=code,
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:{code}({uname}, {note}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )
            if A_SELL_BENCH <= best_a < A_SELL_BOARD:
                bi = best_a - A_SELL_BENCH
                bx, by, uname = sell_meta[bi]
                reason = "晶球空位" if blocked_orb else "PPO清倉/湊息"
                cand = ActionCandidate(
                    kind="SELL",
                    score=v_pred,
                    delta=margin,
                    bench_idx=bi,
                    unit_name=uname,
                    bench_key=(bx, by),
                    note=reason,
                )
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    sell_target=(bx, by + 48, uname, reason),
                    summary=f"PPO:SELL({uname}, 原因={reason}, adv={margin:+.2f})",
                )
            if best_a == A_LEVEL:
                cand = ActionCandidate(kind="F_LEVEL", score=v_pred, delta=margin, note="ppo_level")
                return LiveDecision(
                    act_code="F_LEVEL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:F_LEVEL(Lv{safe_level}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )
            if best_a == A_REROLL:
                self.just_bought_this_stage.clear()
                cand = ActionCandidate(kind="D_REROLL", score=v_pred, delta=margin, note="ppo_reroll")
                return LiveDecision(
                    act_code="D_REROLL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:D_REROLL(金={gold}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )

            cand = ActionCandidate(kind="WAIT", score=v_pred, delta=0.0, note="ppo_end")
            return LiveDecision(
                act_code="WAIT",
                neural_24=neural_ui,
                weights=dummy_w,
                candidate=cand,
                summary=f"PPO:WAIT({action_name(best_a)}, V={v_pred:+.2f})",
            )

        # ==============================================================
        # 模式 B：CommanderFly + UnifiedEvaluator 傳統模式
        # ==============================================================
        weights, neural_24 = self.infer_weights(
            state,
            locked=bool(state.all_targets()),
            shop_hits=shop_hits,
        )

        if not in_prep:
            wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_or_transition")
            return LiveDecision("WAIT", neural_24, weights, wait, summary="WAIT(戰鬥/轉場等待)")

        if gold is None or not any(shop_names):
            wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="no_shop_or_gold")
            return LiveDecision("WAIT", neural_24, weights, wait, summary="WAIT(無商店/金幣)")

        candidates = self.evaluator.evaluate_actions(
            state,
            weights,
            include_board_moves=False,
            include_economy=True,
            allow_sell_unknown=False,
            action_biases=self.last_action_biases,
        )

        if blocked_orb and bench_full and can_sell:
            best_orb_sell = self._least_harmful_sell(state, weights)
            if best_orb_sell is not None:
                bx, by = best_orb_sell.bench_key
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=best_orb_sell,
                    sell_target=(bx, by + 48, best_orb_sell.unit_name, "晶球空位"),
                    summary=f"SELL({best_orb_sell.unit_name}, 原因=晶球空位)",
                )

        for cand in candidates:
            if cand.kind == "WAIT":
                return LiveDecision(
                    act_code="WAIT",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"WAIT(Δ=0.00, econ={weights.w_econ:.2f}, roll={weights.w_roll:.2f})",
                )
            if cand.kind == "BUY":
                if (
                    cand.shop_slot is None
                    or cand.shop_slot in bought_slots
                    or cand.shop_slot in self.failed_shop_slots
                    or total_buys >= 6
                ):
                    continue
                if bench_full and cand.note != "merge_buy":
                    continue
                if bench_full and cand.unit_name in getattr(board_plan, "merge_failed", set()):
                    continue
                code = f"SHOP_{cand.shop_slot + 1}"
                return LiveDecision(
                    act_code=code,
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"{code}({cand.unit_name}, {cand.note}, Δ={cand.delta:+.2f})",
                )
            if cand.kind in ("SELL_BUY", "SELL"):
                if not can_sell or cand.bench_key is None or not cand.unit_name:
                    continue
                bx, by = cand.bench_key
                if _bench_slot_index(bx) in self.sell_failed_slots:
                    continue
                reason = (
                    f"換買{cand.target_name}"
                    if cand.kind == "SELL_BUY" and cand.target_name
                    else "清倉/利息"
                )
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    sell_target=(bx, by + 48, cand.unit_name, reason),
                    summary=f"{cand.kind}({cand.unit_name}->{cand.target_name or '金幣'}, Δ={cand.delta:+.2f})",
                )
            if cand.kind == "F_LEVEL":
                if safe_level >= MAX_LEVEL or used.count("F_LEVEL") >= 8:
                    continue
                return LiveDecision(
                    act_code="F_LEVEL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"F_LEVEL(Lv{safe_level}, Δ={cand.delta:+.2f})",
                )
            if cand.kind == "D_REROLL":
                if used.count("D_REROLL") >= 12:
                    continue
                return LiveDecision(
                    act_code="D_REROLL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"D_REROLL(金={gold}, Δ={cand.delta:+.2f})",
                )

        fallback = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="fallback")
        return LiveDecision("WAIT", neural_24, weights, fallback, summary="WAIT(備援)")

    def _least_harmful_sell(
        self,
        state: GameState,
        weights: StrategyWeights,
    ) -> Optional[ActionCandidate]:
        from tft_evaluator import score_state, sell_value, unit_cost

        w = weights.effective(state.stage, state.hp, state.streak)
        base = score_state(state, self.catalog, w)["total"]
        best: Optional[ActionCandidate] = None
        for bi, bu in enumerate(state.bench):
            if not bu.name or bu.slot_key is None:
                continue
            bx, _ = bu.slot_key
            if _bench_slot_index(bx) in self.sell_failed_slots:
                continue
            refund = sell_value(unit_cost(bu, self.catalog), bu.star)
            ns = GameState(
                level=state.level,
                gold=state.gold + refund,
                board=state.board,
                bench=state.bench[:bi] + state.bench[bi + 1:],
                stage=state.stage,
                hp=state.hp,
                streak=state.streak,
                core_targets=state.core_targets,
                flex_targets=state.flex_targets,
                max_bench=state.max_bench,
            )
            sc = score_state(ns, self.catalog, w)["total"]
            cand = ActionCandidate(
                kind="SELL",
                score=sc,
                delta=sc - base,
                bench_idx=bi,
                unit_name=bu.name,
                bench_key=bu.slot_key,
                note="unblock_orb",
            )
            if best is None or cand.delta > best.delta:
                best = cand
        return best


def main() -> None:
    ap = argparse.ArgumentParser(description="TFT 實戰決策橋接器診斷工具")
    ap.add_argument("--brain", choices=("ppo", "commander", "auto"), default="ppo")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--autonomous", action="store_true", help="啟用零攻略純自主組陣模式")
    args = ap.parse_args()
    bridge = LiveCommanderBridge(brain=args.brain, device=args.device, autonomous=args.autonomous)
    vec = bridge.pulse(gold=32, hp=84, stage="3-2")
    print(f"active_brain={bridge.active_brain} neural_dim={len(vec)} sample={vec[:6]}")


if __name__ == "__main__":
    main()
