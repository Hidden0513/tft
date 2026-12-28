"""S19 無畫面離線戰棋沙盒與果蠅指揮官極速演化訓練器（步驟 2）。

用法範例：
  # 快速煙霧測試（約 5 秒）
  py -3.12 -X utf8 tft_sim_trainer.py --smoke

  # 正式多核心離線演化（約 1~2 分鐘，產出 commander_best.npz）
  py -3.12 -X utf8 tft_sim_trainer.py --pop 24 --gens 20 --games 8 --val-games 24
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import random
import time
from typing import Optional, Sequence
try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np

from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import (
    Catalog,
    COPY_EQUIV,
    GameState,
    MAX_BENCH,
    MAX_LEVEL,
    StrategyWeights,
    UnifiedEvaluator,
    UnitState,
    _board_combat_power,
    sell_value,
    simulate_add_unit,
    total_trait_score,
    unit_cost,
)

RANK_REWARDS: dict[int, float] = {
    1: 10.0,
    2: 7.0,
    3: 4.5,
    4: 2.5,
    5: -1.5,
    6: -4.0,
    7: -6.5,
    8: -9.0,
}

# 完整回合表：1-2..1-4，以及 2-1..7-6
STAGES: tuple[str, ...] = (
    "1-2", "1-3", "1-4",
    *[f"{maj}-{mn}" for maj in range(2, 8) for mn in range(1, 8)],
)

# 7 名大廳對手的打法原型（早期/中期/後期相對強度曲線 + 變異度）
BOT_ARCHETYPES: tuple[tuple[str, float, float, float], ...] = (
    ("highroller", 1.06, 1.12, 1.14),
    ("aggro_tempo", 1.14, 1.04, 0.94),
    ("fast8_econ", 0.88, 1.00, 1.15),
    ("reroll_mid", 0.98, 1.10, 0.98),
    ("balanced_a", 1.00, 1.02, 1.02),
    ("balanced_b", 0.96, 0.98, 1.00),
    ("lowroller", 0.86, 0.88, 0.86),
)


@dataclass(frozen=True)
class CompDef:
    name: str
    tier: str
    core: frozenset[str]
    flex: frozenset[str]


@dataclass(frozen=True)
class MatchSummary:
    rank: int
    rounds_survived: int
    final_hp: int
    final_level: int
    final_power: float
    fitness: float


def load_meta_comps(catalog: Catalog, meta_path: Path | None = None) -> list[CompDef]:
    path = meta_path or Path(__file__).with_name("choko_meta.json")
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out: list[CompDef] = []
    for c in data.get("comps") or []:
        if not isinstance(c, dict):
            continue
        core = frozenset(
            r for x in (c.get("core") or []) if isinstance(x, str) and (r := catalog.resolve(x))
        )
        flex = frozenset(
            r for x in (c.get("flex") or []) if isinstance(x, str) and (r := catalog.resolve(x))
        ) - core
        if core or flex:
            out.append(
                CompDef(
                    name=str(c.get("name") or "Comp"),
                    tier=str(c.get("tier") or "B"),
                    core=core,
                    flex=flex,
                )
            )
    return out


def objective_combat_power(board: Sequence[UnitState], catalog: Catalog) -> float:
    """純客觀戰鬥強度（不依賴任何策略權重，杜絕刷分作弊）。"""
    if not board:
        return 0.0
    power = _board_combat_power(board, catalog)
    context = getattr(catalog,"combat_context",None)
    if catalog.combat_v2 and context and context.cards:
        from tft_combat_augments import quick_multiplier
        power *= quick_multiplier(board,catalog,context)
    return power + 1.35 * total_trait_score(
        [u.name for u in board], catalog, board=board if catalog.combat_v2 else None
    )


def _stage_base_damage(major: int) -> int:
    return {1: 0, 2: 2, 3: 5, 4: 8, 5: 10, 6: 12}.get(major, 15)


def _roll_shop(
    level: int,
    catalog: Catalog,
    owned: Counter[str],
    rng: random.Random,
) -> tuple[Optional[str], ...]:
    odds = catalog.odds_for(level)
    shop: list[Optional[str]] = []
    for _ in range(5):
        r = rng.random()
        acc = 0.0
        chosen_cost = 1
        for c in range(1, 6):
            acc += odds[c - 1]
            if r <= acc:
                chosen_cost = c
                break
        tier_champs = catalog.by_cost.get(chosen_cost)
        if not tier_champs:
            # 退回有資料的最低費池
            non_empty = [v for v in catalog.by_cost.values() if v]
            tier_champs = non_empty[0] if non_empty else ()
        if not tier_champs:
            shop.append(None)
            continue
        pool = catalog.pool_sizes.get(chosen_cost, 15)
        weights = [max(1, pool - owned.get(ch.name, 0)) for ch in tier_champs]
        picked = rng.choices(tier_champs, weights=weights, k=1)[0]
        shop.append(picked.name)
    return tuple(shop)


def _owned_counter(board: Sequence[UnitState], bench: Sequence[UnitState]) -> Counter[str]:
    cnt: Counter[str] = Counter()
    for u in list(board) + list(bench):
        if u.name:
            cnt[u.name] += COPY_EQUIV.get(u.star, 1)
    return cnt


def _grant_item(
    board: tuple[UnitState, ...],
    core_targets: frozenset[str],
    catalog: Catalog,
    item_name: str | None = None,
) -> tuple[UnitState, ...]:
    if not board:
        return board
    # 優先把裝備交給場上未滿 3 裝的最強核心／高星棋
    eligible = [i for i, u in enumerate(board) if u.items < 3]
    if not eligible:
        return board
    best_i = max(
        eligible,
        key=lambda i: (
            1 if board[i].name in core_targets else 0,
            board[i].star,
            unit_cost(board[i], catalog),
            board[i].items,
        ),
    )
    u = board[best_i]
    if item_name:
        updated = replace(u, items=u.items+1, item_names=(*u.item_names, item_name),
                          gear_source="simulated")
    else:
        updated = replace(u, items=u.items+1)
    return board[:best_i] + (updated,) + board[best_i + 1:]


def _bot_power_at(
    archetype: tuple[str, float, float, float],
    stage_idx: int,
    base_curve: Sequence[float],
    noise_offset: float,
    rng: random.Random,
) -> float:
    _, m_early, m_mid, m_late = archetype
    # stage_idx: 3..9 為第 2 階段, 10..16 為第 3 階段, 17+ 為第 4+ 階段
    if stage_idx <= 9:
        mult = m_early
    elif stage_idx <= 16:
        t = (stage_idx - 9) / 7.0
        mult = m_early * (1.0 - t) + m_mid * t
    else:
        t = min(1.0, (stage_idx - 16) / 10.0)
        mult = m_mid * (1.0 - t) + m_late * t
    base = base_curve[min(stage_idx, len(base_curve) - 1)]
    return max(2.0, base * (mult + noise_offset) * rng.uniform(0.93, 1.07))


def simulate_match(
    fly: Optional[CommanderFly],
    catalog: Catalog,
    evaluator: UnifiedEvaluator,
    comps: Sequence[CompDef],
    base_curve: Optional[Sequence[float]],
    seed: int,
    *,
    record_power_trace: Optional[list[list[float]]] = None,
) -> MatchSummary:
    """執行一場完整離線對戰並回傳客觀名次與適應度。"""
    rng = random.Random(seed)
    hp = 100
    gold = 3
    level = 2
    xp = 0
    streak = 0
    wins_recent = 0
    pvp_played = 0

    # 開局給 1 隻隨機 1 費棋
    one_costs = catalog.by_cost.get(1) or next(v for v in catalog.by_cost.values() if v)
    starter = rng.choice(one_costs).name
    board: tuple[UnitState, ...] = (UnitState(name=starter, star=1),)
    bench: tuple[UnitState, ...] = ()

    # 攻略鎖陣追蹤（與 ChokoMetaGuard 相同機制）
    comp_scores = [0] * len(comps)
    locked_comp: Optional[CompDef] = None
    ocr_reads = 0
    tier_order = {"S": 0, "A": 1, "B": 2, "C": 3}

    def update_comp_lock(shop_names: Sequence[Optional[str]]) -> None:
        nonlocal locked_comp, ocr_reads
        if locked_comp is not None or not comps:
            return
        ocr_reads += 1
        for idx, c in enumerate(comps):
            comp_scores[idx] += sum(1 for n in shop_names if n and n in c.core)
        best_i = max(
            range(len(comps)),
            key=lambda i: (comp_scores[i], -tier_order.get(comps[i].tier, 9), -i),
        )
        if comp_scores[best_i] >= 2 or (ocr_reads >= 12 and comp_scores[best_i] >= 1):
            locked_comp = comps[best_i]

    if fly is not None and hasattr(fly, "reset_memory"):
        fly.reset_memory()
    # 7 名大廳對手血量與個體偏移
    bot_hps = [100] * len(BOT_ARCHETYPES)
    bot_offsets = [rng.uniform(-0.04, 0.04) for _ in BOT_ARCHETYPES]
    eliminated_bots = 0
    rounds_survived = 0

    for s_idx, stage in enumerate(STAGES):
        major, minor = int(stage[0]), int(stage[2])
        is_pve = (major == 1) or (minor == 7)
        is_carousel = (major >= 2) and (minor == 4)

        # 1. 回合收入與自然經驗
        if s_idx >= 1 and level < MAX_LEVEL:
            xp += 2
            while level < MAX_LEVEL and xp >= catalog.xp_needed(level):
                xp -= catalog.xp_needed(level)
                level += 1

        if major == 1:
            base_inc = {2: 2, 3: 3, 4: 4}.get(minor, 4)
            interest = 0
            streak_inc = 0
        else:
            base_inc = 5
            interest = min(5, gold // 10)
            abs_s = abs(streak)
            streak_inc = 3 if abs_s >= 5 else 2 if abs_s >= 4 else 1 if abs_s >= 2 else 0
        gold += base_inc + interest + streak_inc

        # 野怪與選秀掉落
        if is_pve:
            gold += rng.randint(2, 4) if major == 1 else rng.randint(4, 6)
            if major == 1 and minor in (2, 3):
                drop_name = rng.choice(one_costs).name
                added = simulate_add_unit(board, bench, UnitState(name=drop_name, star=1), MAX_BENCH)
                if added is not None:
                    board, bench, _ = added
            if minor in (4, 7):
                board = _grant_item(board, locked_comp.core if locked_comp else frozenset(), catalog)
        elif is_carousel:
            # 選秀拿 1 件裝備 + 1 張可用棋
            car_cost = min(5, max(1, major - 1))
            pool_c = catalog.by_cost.get(car_cost) or one_costs
            if locked_comp:
                preferred = [ch for ch in pool_c if ch.name in (locked_comp.core | locked_comp.flex)]
                pick_name = rng.choice(preferred or pool_c).name
            else:
                pick_name = rng.choice(pool_c).name
            added = simulate_add_unit(board, bench, UnitState(name=pick_name, star=1), MAX_BENCH)
            if added is not None:
                board, bench, _ = added
            board = _grant_item(board, locked_comp.core if locked_comp else frozenset(), catalog)

        # 刷新自然商店
        shop = _roll_shop(level, catalog, _owned_counter(board, bench), rng)
        update_comp_lock(shop)

        core_t = locked_comp.core if locked_comp else frozenset()
        flex_t = locked_comp.flex if locked_comp else frozenset()

        # 2. 果蠅指揮官為本回合決定策略權重
        def make_state() -> GameState:
            return GameState(
                level=level,
                gold=gold,
                board=board,
                bench=bench,
                shop=shop,
                stage=stage,
                hp=hp,
                streak=streak,
                xp=xp,
                core_targets=core_t,
                flex_targets=flex_t,
                max_bench=MAX_BENCH,
            )

        if fly is not None:
            win_rate = wins_recent / float(pvp_played) if pvp_played > 0 else 0.5
            pn = extract_macro_pn(
                make_state(),
                catalog,
                locked=locked_comp is not None,
                recent_win_rate=win_rate,
            )
            weights, raw_mbon, _ = fly.forward(pn)
            action_biases = fly.action_biases_from_raw(raw_mbon)
        else:
            weights = StrategyWeights()
            action_biases = None

        # 3. 備戰操作迴圈（先整隊再決策經濟，最多 16 步防死循環）
        def optimize_board(max_moves: int = 4) -> None:
            nonlocal board, bench
            for _ in range(max_moves):
                b_act = evaluator.choose_board_action(make_state(), weights)
                if b_act.kind == "DEPLOY" and b_act.bench_idx is not None:
                    u = bench[b_act.bench_idx]
                    board = board + (u,)
                    bench = bench[:b_act.bench_idx] + bench[b_act.bench_idx + 1:]
                elif (
                    b_act.kind == "SWAP"
                    and b_act.bench_idx is not None
                    and b_act.board_idx is not None
                ):
                    bu = bench[b_act.bench_idx]
                    fu = board[b_act.board_idx]
                    board = board[:b_act.board_idx] + (bu,) + board[b_act.board_idx + 1:]
                    bench = bench[:b_act.bench_idx] + (fu,) + bench[b_act.bench_idx + 1:]
                else:
                    break

        optimize_board(4)
        rolls_this_round = 0
        for _ in range(14):
            act = evaluator.best_action(make_state(), weights, include_board_moves=False, include_economy=True, action_biases=action_biases)
            if act.kind == "WAIT":
                break
            if act.kind == "BUY" and act.shop_slot is not None:
                cname = shop[act.shop_slot]
                info = catalog.get(cname) if cname else None
                if not info or gold < info.cost:
                    break
                res = simulate_add_unit(board, bench, UnitState(name=info.name, star=1), MAX_BENCH)
                if res is None:
                    break
                board, bench, _ = res
                gold -= info.cost
                shop_list = list(shop)
                shop_list[act.shop_slot] = None
                shop = tuple(shop_list)
                optimize_board(2)
            elif act.kind == "SELL_BUY" and act.shop_slot is not None and act.bench_idx is not None:
                cname = shop[act.shop_slot]
                info = catalog.get(cname) if cname else None
                if not info or act.bench_idx >= len(bench):
                    break
                sold = bench[act.bench_idx]
                refund = sell_value(unit_cost(sold, catalog), sold.star)
                if gold + refund < info.cost:
                    break
                trimmed = bench[:act.bench_idx] + bench[act.bench_idx + 1:]
                res = simulate_add_unit(board, trimmed, UnitState(name=info.name, star=1), MAX_BENCH)
                if res is None:
                    break
                board, bench, _ = res
                gold = gold + refund - info.cost
                shop_list = list(shop)
                shop_list[act.shop_slot] = None
                shop = tuple(shop_list)
                optimize_board(2)
            elif act.kind == "SELL" and act.bench_idx is not None and act.bench_idx < len(bench):
                sold = bench[act.bench_idx]
                gold += sell_value(unit_cost(sold, catalog), sold.star)
                bench = bench[:act.bench_idx] + bench[act.bench_idx + 1:]
            elif act.kind == "F_LEVEL" and level < MAX_LEVEL and gold >= 4:
                gold -= 4
                xp += 4
                while level < MAX_LEVEL and xp >= catalog.xp_needed(level):
                    xp -= catalog.xp_needed(level)
                    level += 1
                optimize_board(2)
            elif act.kind == "D_REROLL" and gold >= 2 and rolls_this_round < 10:
                gold -= 2
                rolls_this_round += 1
                shop = _roll_shop(level, catalog, _owned_counter(board, bench), rng)
                update_comp_lock(shop)
                core_t = locked_comp.core if locked_comp else frozenset()
                flex_t = locked_comp.flex if locked_comp else frozenset()
            else:
                break

        optimize_board(3)
        rounds_survived = s_idx + 1
        my_power = objective_combat_power(board, catalog)
        if record_power_trace is not None:
            while len(record_power_trace) <= s_idx:
                record_power_trace.append([])
            record_power_trace[s_idx].append(my_power)

        # 4. 戰鬥結算（PvP 回合）
        if is_pve or is_carousel:
            continue

        if base_curve is None:
            # 校準模式：無需真實淘汰，跑完整場記錄戰力曲線
            continue

        living_bots = [i for i, bhp in enumerate(bot_hps) if bhp > 0]
        if not living_bots:
            break

        # 計算所有存活對手的本回合戰力
        bot_powers = {
            i: _bot_power_at(BOT_ARCHETYPES[i], s_idx, base_curve, bot_offsets[i], rng)
            for i in living_bots
        }
        opp_idx = rng.choice(living_bots)
        my_roll = my_power * rng.uniform(0.94, 1.06)
        opp_roll = bot_powers[opp_idx]
        pvp_played += 1
        base_dmg = _stage_base_damage(major)

        if my_roll >= opp_roll:
            wins_recent += 1
            gold += 1  # 勝利獎勵 +1 金
            streak = streak + 1 if streak >= 0 else 1
            margin = (my_roll - opp_roll) / max(4.0, my_roll)
            dmg = base_dmg + min(8, max(1, int(round(1 + margin * 10))))
            bot_hps[opp_idx] -= dmg
        else:
            streak = streak - 1 if streak <= 0 else -1
            margin = (opp_roll - my_roll) / max(4.0, opp_roll)
            dmg = base_dmg + min(8, max(1, int(round(1 + margin * 10))))
            hp -= dmg

        # 其餘存活對手互打，自然推進大廳淘汰節奏
        others = [i for i in living_bots if i != opp_idx]
        rng.shuffle(others)
        for k in range(0, len(others) - 1, 2):
            a, b = others[k], others[k + 1]
            pa, pb = bot_powers[a], bot_powers[b]
            if pa >= pb:
                margin = (pa - pb) / max(4.0, pa)
                bot_hps[b] -= base_dmg + min(8, max(1, int(round(1 + margin * 10))))
            else:
                margin = (pb - pa) / max(4.0, pb)
                bot_hps[a] -= base_dmg + min(8, max(1, int(round(1 + margin * 10))))
        if len(others) % 2 == 1:
            # 奇數對手打幽靈（50% 扣血）
            ghost = others[-1]
            if rng.random() < 0.5:
                bot_hps[ghost] -= base_dmg + 2

        newly_dead = sum(1 for i in living_bots if bot_hps[i] <= 0)
        eliminated_bots += newly_dead

        if hp <= 0:
            # 同回合有多人陣亡時依負血量排序名次
            alive_now = sum(1 for bhp in bot_hps if bhp > 0)
            rank = max(1, min(8, alive_now + 1))
            fitness = RANK_REWARDS[rank] + 0.08 * rounds_survived
            return MatchSummary(rank, rounds_survived, max(0, hp), level, my_power, fitness)

        if eliminated_bots >= len(BOT_ARCHETYPES):
            rank = 1
            fitness = RANK_REWARDS[rank] + 0.08 * rounds_survived + 0.03 * hp
            return MatchSummary(rank, rounds_survived, hp, level, my_power, fitness)

    # 撐到最終回合仍存活：依剩餘血量決定名次
    higher_hp = sum(1 for bhp in bot_hps if bhp > hp)
    rank = max(1, min(8, higher_hp + 1))
    fitness = RANK_REWARDS[rank] + 0.08 * rounds_survived + 0.03 * max(0, hp)
    return MatchSummary(rank, rounds_survived, max(0, hp), level, objective_combat_power(board, catalog), fitness)


def calibrate_bot_curve(
    catalog: Catalog,
    evaluator: UnifiedEvaluator,
    comps: Sequence[CompDef],
    n_games: int = 12,
    seed_base: int = 90000,
) -> list[float]:
    """用預設權重跑 n_games 場量測真實戰力曲線，作為 7 名對手的校準基準。"""
    trace: list[list[float]] = []
    for i in range(n_games):
        simulate_match(
            None,
            catalog,
            evaluator,
            comps,
            base_curve=None,
            seed=seed_base + i,
            record_power_trace=trace,
        )
    curve: list[float] = []
    prev = 4.0
    for vals in trace:
        avg = float(np.mean(vals)) if vals else prev
        prev = max(prev * 0.95, avg)
        curve.append(round(prev, 3))
    while len(curve) < len(STAGES):
        curve.append(prev)
    return curve


# ---- 多程序 Worker 初始化（避免每個任務重複序列化 Catalog）----
_W_CATALOG: Optional[Catalog] = None
_W_EVALUATOR: Optional[UnifiedEvaluator] = None
_W_COMPS: list[CompDef] = []
_W_CURVE: list[float] = []


def _init_worker(source_path: str, meta_path: str, base_curve: list[float]) -> None:
    global _W_CATALOG, _W_EVALUATOR, _W_COMPS, _W_CURVE
    _W_CATALOG = Catalog.from_source_file(source_path)
    _W_EVALUATOR = UnifiedEvaluator(_W_CATALOG)
    _W_COMPS = load_meta_comps(_W_CATALOG, Path(meta_path))
    _W_CURVE = base_curve


def _eval_fly_payload(args: tuple) -> tuple[float, float, float]:
    fly_dict, seeds = args
    if fly_dict is None:
        fly = None
    else:
        fly = CommanderFly.from_state_dict(fly_dict)

    summaries = [
        simulate_match(fly, _W_CATALOG, _W_EVALUATOR, _W_COMPS, _W_CURVE, s)
        for s in seeds
    ]
    avg_fit = float(np.mean([m.fitness for m in summaries]))
    avg_rank = float(np.mean([m.rank for m in summaries]))
    avg_rounds = float(np.mean([m.rounds_survived for m in summaries]))
    return avg_fit, avg_rank, avg_rounds


def _pack_fly(fly: Optional[CommanderFly]) -> Optional[dict]:
    if fly is None:
        return None
    return fly.to_state_dict()


def evaluate_population(
    flies: Sequence[Optional[CommanderFly]],
    seeds: Sequence[int],
    *,
    catalog: Catalog,
    evaluator: UnifiedEvaluator,
    comps: Sequence[CompDef],
    base_curve: Sequence[float],
    pool: Optional[ProcessPoolExecutor] = None,
) -> list[tuple[float, float, float]]:
    if pool is not None:
        payloads = [(_pack_fly(f), list(seeds)) for f in flies]
        return list(pool.map(_eval_fly_payload, payloads))
    results = []
    for f in flies:
        summaries = [simulate_match(f, catalog, evaluator, comps, base_curve, s) for s in seeds]
        results.append((
            float(np.mean([m.fitness for m in summaries])),
            float(np.mean([m.rank for m in summaries])),
            float(np.mean([m.rounds_survived for m in summaries])),
        ))
    return results


def train_commander(
    *,
    pop_size: int = 24,
    generations: int = 20,
    games_per_eval: int = 8,
    val_games: int = 24,
    workers: int = 1,
    seed: int = 42,
    out_path: Path = Path("commander_best.npz"),
    source_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
) -> dict:
    t_start = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    src_file = source_path or (base_dir / "choko_s19_source.json")
    meta_file = meta_path or (base_dir / "choko_meta.json")

    catalog = Catalog.from_source_file(src_file)
    if not catalog.champs:
        raise RuntimeError(f"無法由 {src_file} 載入英雄資料")
    evaluator = UnifiedEvaluator(catalog)
    comps = load_meta_comps(catalog, meta_file)
    print(f"[沙盒] 載入 S19 英雄 {len(catalog.champs)} 隻、真實羈絆 {len(catalog.trait_breakpoints)} 種、攻略陣容 {len(comps)} 套")

    print("[校準] 量測預設權重戰力曲線...")
    base_curve = calibrate_bot_curve(catalog, evaluator, comps, n_games=max(8, games_per_eval))

    rng = np.random.default_rng(seed)
    val_seeds = [100000 + i * 17 for i in range(val_games)]

    pool = (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(src_file), str(meta_file), base_curve),
        )
        if workers > 1
        else None
    )

    try:
        base_fit, base_rank, base_rd = evaluate_population(
            [None], val_seeds, catalog=catalog, evaluator=evaluator, comps=comps, base_curve=base_curve, pool=pool
        )[0]
        print(
            f"[基準] 預設權重（{val_games} 場獨立驗證）| 平均名次: {base_rank:.2f} | "
            f"平均存活: {base_rd:.1f} 回合 | 適應度: {base_fit:+.2f}"
        )

        # 建立初代族群（若已有舊冠軍檔可接續演化）
        flies: list[CommanderFly] = []
        if out_path.exists():
            try:
                prev_best = CommanderFly.load(out_path)
                flies.append(prev_best)
                print(f"[續訓] 已載入既有冠軍 {out_path.name}（Gen {prev_best.gen}）作為種原")
            except Exception:
                pass
        while len(flies) < pop_size:
            flies.append(CommanderFly(seed=int(rng.integers(0, 1_000_000))))

        elite_k = max(2, min(4, pop_size // 5))
        champion: Optional[CommanderFly] = None
        champ_val_fit = -1e9
        champ_val_rank = 8.0

        for gen in range(1, generations + 1):
            g_t0 = time.perf_counter()
            # 每代換一批新種子，同代所有果蠅跑同一批種子（CRN 低雜訊公平對比）
            gen_seeds = [int(rng.integers(1000, 90000)) for _ in range(games_per_eval)]
            stats = evaluate_population(
                flies, gen_seeds, catalog=catalog, evaluator=evaluator, comps=comps, base_curve=base_curve, pool=pool
            )
            fits = [s[0] for s in stats]
            order = list(np.argsort(fits)[::-1])
            top_fit, top_rank, top_rd = stats[order[0]]
            mean_fit = float(np.mean(fits))
            mean_rank = float(np.mean([s[1] for s in stats]))

            # 定期或在最後一代驗證當代冠軍
            val_msg = ""
            if gen in (1, generations) or gen % max(1, generations // 4) == 0:
                cand = flies[order[0]].clone()
                cand.gen = gen
                v_fit, v_rank, v_rd = evaluate_population(
                    [cand], val_seeds, catalog=catalog, evaluator=evaluator, comps=comps, base_curve=base_curve, pool=pool
                )[0]
                cand.fitness = v_fit
                val_msg = f" | 驗證名次 {v_rank:.2f} (fit {v_fit:+.2f})"
                if v_fit > champ_val_fit:
                    champ_val_fit = v_fit
                    champ_val_rank = v_rank
                    champion = cand
                    champion.save(out_path)
                    val_msg += " ★新冠軍已存檔"

            dt = time.perf_counter() - g_t0
            print(
                f"[Gen {gen:02d}/{generations}] 冠軍名次 {top_rank:.2f} (fit {top_fit:+.2f}, 存活 {top_rd:.1f}) | "
                f"族群均名 {mean_rank:.2f} (fit {mean_fit:+.2f}){val_msg} [{dt:.1f}s]"
            )

            if gen == generations:
                break

            # 世代交替：菁英保留 + 交配突變（變異幅度隨世代收斂）
            decay = max(0.35, 1.0 - 0.65 * (gen / float(generations)))
            elites = [flies[i].clone() for i in order[:elite_k]]
            next_gen: list[CommanderFly] = list(elites)
            parents_pool = [flies[i] for i in order[: max(elite_k, pop_size // 3)]]
            while len(next_gen) < pop_size:
                p1, p2 = rng.choice(len(parents_pool), size=2, replace=False)
                child = parents_pool[int(p1)].crossover(parents_pool[int(p2)], rng)
                child.mutate(
                    rng,
                    sigma=0.14 * decay,
                    pn_sigma=0.07 * decay,
                    rewire_prob=0.02 * decay,
                )
                child.gen = gen + 1
                next_gen.append(child)
            flies = next_gen
    finally:
        if pool is not None:
            pool.shutdown()

    total_sec = time.perf_counter() - t_start
    report = {
        "out_path": str(out_path),
        "baseline_val_rank": round(base_rank, 3),
        "baseline_val_fitness": round(base_fit, 3),
        "champion_val_rank": round(champ_val_rank, 3),
        "champion_val_fitness": round(champ_val_fit, 3),
        "improved_vs_baseline": bool(champ_val_fit > base_fit),
        "elapsed_sec": round(total_sec, 2),
        "pop_size": pop_size,
        "generations": generations,
        "games_per_eval": games_per_eval,
        "val_games": val_games,
    }
    meta_out = out_path.with_suffix(".json")
    meta_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("==========================================")
    print(f"[完成] 總耗時 {total_sec:.1f}s | 基準名次 {base_rank:.2f} -> 冠軍名次 {champ_val_rank:.2f}")
    print(f"[輸出] 權重：{out_path} | 報告：{meta_out}")
    print("==========================================")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TFT S19 離線果蠅指揮官演化訓練器")
    parser.add_argument("--smoke", action="store_true", help="快速煙霧測試（小規模 3 代）")
    parser.add_argument("--pop", type=int, default=24, help="族群數量（預設 24）")
    parser.add_argument("--gens", type=int, default=20, help="演化代數（預設 20）")
    parser.add_argument("--games", type=int, default=8, help="每代每隻對局數（預設 8）")
    parser.add_argument("--val-games", type=int, default=24, help="獨立驗證場數（預設 24）")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="平行核心數")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("commander_best.npz"))
    args = parser.parse_args()

    if args.smoke:
        args.pop, args.gens, args.games, args.val_games = 8, 3, 4, 8

    train_commander(
        pop_size=args.pop,
        generations=args.gens,
        games_per_eval=args.games,
        val_games=args.val_games,
        workers=max(1, args.workers),
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()