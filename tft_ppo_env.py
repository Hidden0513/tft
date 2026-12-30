"""TFT S19 端到端 PPO 環境與統一狀態觀測編碼器（原子動作版）。

基於 tft_sim_trainer.simulate_match，另依 S19 解鎖進度限定個人卡池和交易價格。
每一步由 PPO 大腦直接選擇原子動作，
推論時不經過 UnifiedEvaluator / StrategyWeights。紅線檔案只被 import，不被修改。

同時提供 Shared.encode_obs() 與 Shared.build_mask()，讓離線模擬環境與實戰橋接器
（LiveCommanderBridge）共用完全一致的特徵與動作遮罩，並支援無攻略（hide_guide=True）
純自主組陣決策。
"""
from __future__ import annotations

import json
from dataclasses import replace
from tft_combat_augments import Context
import tft_augment_events as aug_events
import math
from pathlib import Path
import random
from typing import Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
from tft_unlocks import UnlockTracker

from tft_evaluator import (
    COPY_EQUIV,
    Catalog,
    GameState,
    MAX_BENCH,
    MAX_LEVEL,
    UnifiedEvaluator,
    UnitState,
    _board_combat_power,
    parse_stage,
    sell_value,
    simulate_add_unit,
    trait_tier_score,
    unit_base_power,
    unit_cost,
    unit_slots,
)
from tft_sim_trainer import (
    BOT_ARCHETYPES,
    RANK_REWARDS,
    STAGES,
    _bot_power_at,
    _grant_item,
    _owned_counter,
    _stage_base_damage,
    calibrate_bot_curve,
    load_meta_comps,
    objective_combat_power,
)

ROOT = Path(__file__).resolve().parent
CURVE_CACHE = ROOT / "reports" / "ppo_bot_curve_s19.json"
MAX_BOARD = MAX_LEVEL
MAX_ACTIONS_PER_ROUND = 30
MAX_ROLLS_PER_ROUND = 10
MAX_SELLS_PER_ROUND = 3
MAX_BOARD_MOVES_STREAK = 6

# ---- 136 原子動作表 ----
A_END, A_REROLL, A_LEVEL = 0, 1, 2
A_BUY = 3                                # 5 (3..7)
A_SELL_BENCH = A_BUY + 5                 # 9 (8..16)
A_SELL_BOARD = A_SELL_BENCH + MAX_BENCH  # 10 (17..26)
A_DEPLOY = A_SELL_BOARD + MAX_BOARD      # 9 (27..35)
A_RETURN = A_DEPLOY + MAX_BENCH          # 10 (36..45)
A_SWAP = A_RETURN + MAX_BOARD            # 9*10 (46..135)
N_ACTIONS = A_SWAP + MAX_BENCH * MAX_BOARD  # 136

GLOBAL_DIM = 32
SHOP_EXTRA_DIM = 12
UNIT_EXTRA_DIM = 14


def action_name(a: int) -> str:
    if a == A_END:
        return "END"
    if a == A_REROLL:
        return "REROLL"
    if a == A_LEVEL:
        return "LEVEL"
    if a < A_SELL_BENCH:
        return f"BUY{a - A_BUY}"
    if a < A_SELL_BOARD:
        return f"SELL_BENCH{a - A_SELL_BENCH}"
    if a < A_DEPLOY:
        return f"SELL_BOARD{a - A_SELL_BOARD}"
    if a < A_RETURN:
        return f"DEPLOY{a - A_DEPLOY}"
    if a < A_SWAP:
        return f"RETURN{a - A_RETURN}"
    k = a - A_SWAP
    return f"SWAP{k // MAX_BOARD}_{k % MAX_BOARD}"


def stage_to_index(stage: str) -> tuple[int, int, int]:
    """將 '3-2' 等回合字串對齊至 STAGES 索引與 (major, minor)。"""
    if stage in STAGES:
        idx = STAGES.index(stage)
        maj, mn = int(stage[0]), int(stage[2])
        return idx, maj, mn
    maj, mn = parse_stage(stage)
    if maj <= 0:
        return 0, 1, 2
    if maj == 1:
        idx = max(0, min(2, mn - 2))
    else:
        idx = min(len(STAGES) - 1, 3 + (maj - 2) * 7 + max(0, mn - 1))
    return idx, maj, mn


class Shared:
    """所有環境與實戰橋接共用的唯讀資料（Catalog、陣容、對手曲線、快速向量化編碼表）。"""

    def __init__(self, curve_games: int = 12, source_path: Path | str | None = None):
        self.catalog = Catalog.from_source_file(source_path) if source_path else Catalog.from_source_file()
        from tft_level_prior import configure_xp
        configure_xp(self.catalog)
        self.evaluator = UnifiedEvaluator(self.catalog)
        self.comps = load_meta_comps(self.catalog)
        self.champ_names = sorted(self.catalog.champs)
        self.champ_idx = {n: i for i, n in enumerate(self.champ_names)}
        self.traits = sorted({t for c in self.catalog.champs.values() for t in c.traits})
        self.trait_idx = {t: i for i, t in enumerate(self.traits)}
        self.n_champ = len(self.champ_names)
        self.n_trait = len(self.traits)

        # 預計算每位英雄的羈絆索引與各羈絆門檻，讓單步觀測編碼維持 ~30 微秒
        self.champ_trait_ids: dict[str, tuple[int, ...]] = {
            name: tuple(self.trait_idx[t] for t in info.traits if t in self.trait_idx)
            for name, info in self.catalog.champs.items()
        }
        self.trait_bps: list[tuple[int, ...]] = [
            self.catalog.trait_breakpoints.get(t, ()) for t in self.traits
        ]
        self.trait_bp_sets: list[frozenset[int]] = [frozenset(bps) for bps in self.trait_bps]

        self.base_curve = self._load_curve(curve_games)
        self.shop_dim = self.n_champ + SHOP_EXTRA_DIM
        self.unit_dim = self.n_champ + UNIT_EXTRA_DIM
        self.obs_dim = (
            GLOBAL_DIM
            + 5 * self.shop_dim
            + (MAX_BOARD + MAX_BENCH) * self.unit_dim
            + 2 * self.n_trait
        )

    def _load_curve(self, n_games: int) -> list[float]:
        key = f"{len(self.champ_names)}:{len(self.comps)}:{len(STAGES)}:xp19"
        if CURVE_CACHE.exists():
            try:
                d = json.loads(CURVE_CACHE.read_text(encoding="utf-8"))
                if d.get("key") == key:
                    return [float(x) for x in d["curve"]]
            except Exception:
                pass
        curve = calibrate_bot_curve(self.catalog, self.evaluator, self.comps, n_games=n_games)
        CURVE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        CURVE_CACHE.write_text(json.dumps({"key": key, "curve": curve}), encoding="utf-8")
        return curve

    def encode_obs(
        self,
        *,
        hp: int,
        gold: int,
        level: int,
        xp: int,
        streak: int,
        s_idx: int,
        major: int,
        minor: int,
        is_pve: bool,
        is_carousel: bool,
        actions_this_round: int,
        rolls_this_round: int,
        board: Sequence[UnitState],
        bench: Sequence[UnitState],
        shop: Sequence[Optional[str]],
        win_rate: float = 0.5,
        core_targets: frozenset[str] = frozenset(),
        flex_targets: frozenset[str] = frozenset(),
        alive_bots: Optional[int] = None,
        avg_bot_hp: Optional[float] = None,
        hide_guide: bool = False,
        prices: Optional[dict[str, int]] = None,
    ) -> np.ndarray:
        """將盤面完整內在戰棋特徵（對子、升星、羈絆斷點邊際、利息、戰力差）編碼為定長向量。"""
        cat = self.catalog
        o = np.zeros(self.obs_dim, dtype=np.float32)

        core = frozenset() if hide_guide else core_targets
        flex = frozenset() if hide_guide else flex_targets
        has_guide = bool(core or flex)

        safe_hp = max(0, min(100, int(hp)))
        safe_gold = max(0, int(gold))
        safe_level = max(1, min(MAX_LEVEL, int(level)))
        xp_need = cat.xp_needed(safe_level)
        xp_rem = max(0, xp_need - xp) if safe_level < MAX_LEVEL else 0

        # 1. 統計場上／備戰席持有張數、星級對子與場上重複棋
        copy_eq: dict[str, int] = {}
        star1_cnt: dict[str, int] = {}
        star2_cnt: dict[str, int] = {}
        board_cnt: dict[str, int] = {}
        used_slots = 0

        for u in board:
            used_slots += unit_slots(u, cat)
            if u.name:
                resolved = cat.resolve(u.name) or u.name
                board_cnt[resolved] = board_cnt.get(resolved, 0) + 1
                copy_eq[resolved] = copy_eq.get(resolved, 0) + COPY_EQUIV.get(u.star, 1)
                if u.star == 1:
                    star1_cnt[resolved] = star1_cnt.get(resolved, 0) + 1
                elif u.star == 2:
                    star2_cnt[resolved] = star2_cnt.get(resolved, 0) + 1

        for u in bench:
            if u.name:
                resolved = cat.resolve(u.name) or u.name
                copy_eq[resolved] = copy_eq.get(resolved, 0) + COPY_EQUIV.get(u.star, 1)
                if u.star == 1:
                    star1_cnt[resolved] = star1_cnt.get(resolved, 0) + 1
                elif u.star == 2:
                    star2_cnt[resolved] = star2_cnt.get(resolved, 0) + 1

        # 2. 預計算場上真實羈絆數與 +1 / -1 邊際斷點收益
        t_counts = [0] * self.n_trait
        for bname in board_cnt:
            for ti in self.champ_trait_ids.get(bname, ()):
                t_counts[ti] += 1

        cur_t_score = [0.0] * self.n_trait
        plus1_delta = [0.0] * self.n_trait
        minus1_delta = [0.0] * self.n_trait
        hits_bp_plus1 = [False] * self.n_trait
        total_t_val = 0.0

        for ti in range(self.n_trait):
            c = t_counts[ti]
            bps = self.trait_bps[ti]
            if bps:
                cs = trait_tier_score(c, bps) if c > 0 else 0.0
                ps = trait_tier_score(c + 1, bps)
                ms = trait_tier_score(c - 1, bps) if c > 1 else 0.0
                hits_bp_plus1[ti] = (c + 1) in self.trait_bp_sets[ti]
            else:
                cs = (0.8 + 0.2 * min(c, 4)) if c >= 2 else 0.0
                ps = (0.8 + 0.2 * min(c + 1, 4)) if (c + 1) >= 2 else 0.0
                ms = (0.8 + 0.2 * min(c - 1, 4)) if (c - 1) >= 2 else 0.0
                hits_bp_plus1[ti] = (c + 1) == 2
            cur_t_score[ti] = cs
            plus1_delta[ti] = max(0.0, ps - cs)
            minus1_delta[ti] = max(0.0, cs - ms) if c > 0 else 0.0
            total_t_val += cs

        my_power = (_board_combat_power(board, cat) + 1.35 * total_t_val) if board else 0.0
        if getattr(cat, "tactical_obs", False):
            my_power = objective_combat_power(board,cat)
        clamped_s_idx = max(0, min(s_idx, len(self.base_curve) - 1))
        ref_power = self.base_curve[clamped_s_idx] if self.base_curve else 10.0

        # 實戰未讀大廳對手血量時，使用回合進度平滑估計值
        prog = s_idx / max(1, len(STAGES))
        est_alive = max(1.0, 7.0 * (1.0 - max(0.0, prog - 0.32) * 1.15)) if alive_bots is None else float(alive_bots)
        est_bot_hp = max(8.0, 100.0 * (1.0 - prog * 1.05)) if avg_bot_hp is None else float(avg_bot_hp)

        cur_interest = min(safe_gold // 10, 5)
        free_slots = max(0, safe_level - used_slots)

        o[:GLOBAL_DIM] = [
            safe_hp / 100.0,
            min(safe_gold, 100) / 50.0,
            safe_level / 10.0,
            xp / max(1, xp_need or 1),
            xp_rem / 84.0,
            float(safe_level < MAX_LEVEL and safe_gold >= max(4, ((xp_rem + 3) // 4) * 4)),
            max(-6, min(6, streak)) / 5.0,
            s_idx / max(1, len(STAGES)),
            major / 7.0,
            minor / 7.0,
            float(is_pve),
            float(is_carousel),
            actions_this_round / MAX_ACTIONS_PER_ROUND,
            rolls_this_round / MAX_ROLLS_PER_ROUND,
            len(board) / MAX_BOARD,
            len(bench) / MAX_BENCH,
            used_slots / 10.0,
            free_slots / 5.0,
            cur_interest / 5.0,
            (safe_gold % 10) / 10.0,
            min(50, max(0, safe_gold - 50)) / 50.0,
            float(win_rate),
            float(has_guide),
            est_alive / 7.0,
            est_bot_hp / 100.0,
            my_power / 100.0,
            ref_power / 100.0,
            math.tanh((my_power - ref_power) / 15.0),
            float(safe_gold >= 50),
            float(safe_hp <= 35),
            float(len(bench) >= MAX_BENCH),
            float(len(bench) >= MAX_BENCH - 1),
        ]

        off = GLOBAL_DIM
        n_c = self.n_champ

        # 3. 5 格商店特徵（含對子、直升 2★/3★、不掉息可買、新羈絆斷點）
        for i in range(5):
            raw_name = shop[i] if i < len(shop) else None
            info = cat.get(raw_name) if raw_name else None
            if info:
                cname = info.name
                c_idx = self.champ_idx.get(cname)
                if c_idx is not None:
                    o[off + c_idx] = 1.0
                cost = prices.get(cname, info.cost) if prices else info.cost
                can_buy = safe_gold >= cost
                keep_int = can_buy and (min((safe_gold - cost) // 10, 5) >= cur_interest)
                s1 = star1_cnt.get(cname, 0)
                s2 = star2_cnt.get(cname, 0)
                on_b = cname in board_cnt
                t_ids = self.champ_trait_ids.get(cname, ())
                shared_t = sum(1 for ti in t_ids if t_counts[ti] > 0)
                bp_hit = (not on_b) and any(hits_bp_plus1[ti] for ti in t_ids)

                base = off + n_c
                o[base + 0] = cost / 5.0
                o[base + 1] = float(can_buy)
                o[base + 2] = float(keep_int)
                o[base + 3] = min(copy_eq.get(cname, 0), 9) / 9.0
                o[base + 4] = float(s1 == 1)
                o[base + 5] = float(s1 >= 2)
                o[base + 6] = float(s1 >= 2 and s2 >= 2)
                o[base + 7] = float(on_b)
                o[base + 8] = min(shared_t, 3) / 3.0
                o[base + 9] = float(bp_hit)
                o[base + 10] = float(cname in core)
                o[base + 11] = float(cname in flex)
            off += self.shop_dim

        # 4. 場上 10 格 + 備戰席 9 格特徵
        def _fill_unit(slot_off: int, u: UnitState, is_board: bool) -> None:
            info = cat.get(u.name) if u.name else None
            cname = info.name if info else None
            if cname is not None:
                c_idx = self.champ_idx.get(cname)
                if c_idx is not None:
                    o[slot_off + c_idx] = 1.0
            cost = info.cost if info else 1
            if prices and info:
                cost = prices.get(info.name, cost)
            star = max(1, min(3, u.star))
            refund = sell_value(cost, star)
            bumps_int = (safe_gold < 50) and ((safe_gold + refund) // 10 > (safe_gold // 10))
            base = slot_off + n_c
            o[base + 0] = cost / 5.0
            o[base + star] = 1.0  # +1, +2, +3 為 1★/2★/3★
            o[base + 4] = min(3, max(0, u.items)) / 3.0
            o[base + 5] = 1.0  # occupied
            o[base + 6] = unit_base_power(u, cat) / 35.0
            o[base + 7] = refund / 15.0
            o[base + 8] = float(bumps_int)
            if cname is not None:
                t_ids = self.champ_trait_ids.get(cname, ())
                if is_board:
                    is_dup = board_cnt.get(cname, 0) > 1
                    t_contrib = 0.0 if is_dup else sum(minus1_delta[ti] for ti in t_ids)
                else:
                    is_dup = board_cnt.get(cname, 0) >= 1
                    t_contrib = 0.0 if is_dup else sum(plus1_delta[ti] for ti in t_ids)
                o[base + 9] = min(copy_eq.get(cname, 0), 9) / 9.0
                o[base + 10] = float(star == 1 and star1_cnt.get(cname, 0) >= 2)
                o[base + 11] = float(is_dup)
                o[base + 12] = min(4.0, t_contrib) / 4.0
                o[base + 13] = 1.0 if cname in core else (0.5 if cname in flex else 0.0)

        for j in range(MAX_BOARD):
            if j < len(board):
                _fill_unit(off, board[j], True)
            off += self.unit_dim

        for j in range(MAX_BENCH):
            if j < len(bench):
                _fill_unit(off, bench[j], False)
            off += self.unit_dim

        # 5. 全羈絆計數與斷點強度
        for ti in range(self.n_trait):
            c = t_counts[ti]
            if c > 0:
                o[off + 2 * ti] = min(c, 8) / 6.0
                o[off + 2 * ti + 1] = min(cur_t_score[ti], 6.0) / 5.0

        return o

    def build_mask(
        self,
        *,
        done: bool,
        gold: int,
        level: int,
        rolls_this_round: int,
        board: Sequence[UnitState],
        bench: Sequence[UnitState],
        shop: Sequence[Optional[str]],
        board_moves_streak: int = 0,
        sells_this_round: int = 0,
        just_bought_names: frozenset[str] | set[str] = frozenset(),
        allow_sell_board: bool = True,
        allow_return: bool = True,
        prices: Optional[dict[str, int]] = None,
    ) -> np.ndarray:
        m = np.zeros(N_ACTIONS, dtype=bool)
        m[A_END] = True
        if done:
            return m
        cat = self.catalog
        nb, nf = len(bench), len(board)
        safe_gold = max(0, int(gold))
        safe_level = max(1, min(MAX_LEVEL, int(level)))

        if safe_gold >= 2 and rolls_this_round < MAX_ROLLS_PER_ROUND:
            m[A_REROLL] = True
        if safe_gold >= 4 and safe_level < MAX_LEVEL:
            m[A_LEVEL] = True

        for i in range(min(5, len(shop))):
            name = shop[i]
            info = cat.get(name) if name else None
            if info and safe_gold >= (prices.get(info.name, info.cost) if prices else info.cost):
                if nb < MAX_BENCH or simulate_add_unit(board, bench, UnitState(name=info.name), MAX_BENCH) is not None:
                    m[A_BUY + i] = True

        if sells_this_round < MAX_SELLS_PER_ROUND:
            for i in range(min(MAX_BENCH, nb)):
                u_name = bench[i].name
                if u_name and u_name in just_bought_names:
                    continue
                m[A_SELL_BENCH + i] = True
            if allow_sell_board and nf > 1:
                for j in range(min(MAX_BOARD, nf)):
                    if board[j].items > 0 or board[j].star >= 2:
                        continue
                    m[A_SELL_BOARD + j] = True

        if board_moves_streak < MAX_BOARD_MOVES_STREAK:
            used = sum(unit_slots(u, cat) for u in board)
            for i in range(min(MAX_BENCH, nb)):
                u = bench[i]
                if nf < MAX_BOARD and used + unit_slots(u, cat) <= safe_level:
                    m[A_DEPLOY + i] = True
            if allow_return and nb < MAX_BENCH and nf > 1:
                m[A_RETURN:A_RETURN + min(MAX_BOARD, nf)] = True
            for i in range(min(MAX_BENCH, nb)):
                bu = bench[i]
                sb = unit_slots(bu, cat)
                for j in range(min(MAX_BOARD, nf)):
                    fu = board[j]
                    if (
                        bu.name
                        and bu.name == fu.name
                        and bu.star == fu.star
                        and bu.items == fu.items
                    ):
                        continue
                    if used - unit_slots(fu, cat) + sb <= safe_level:
                        m[A_SWAP + i * MAX_BOARD + j] = True
        return m


class TFTEnv:
    def __init__(
        self,
        shared: Shared,
        seed: int = 0,
        *,
        hide_guide: bool = False,
        opponent_scale_range: tuple[float, float] = (1.0, 1.0),
        low_hp_drill_prob: float = 0.0,
        simulate_unlock_events: bool = False,
        combat_v2: bool = False,
        combat_context: Context = Context(),
        enemy_context: Context = Context(),
        opponent_board=None,  # callback(stage_index, opponent_index) -> roster or None
    ):
        self.S = shared
        self.simulate_unlock_events = simulate_unlock_events
        self._event_seed = int(seed or 0)
        from copy import copy
        self.cat = copy(shared.catalog)
        self.initial_context = combat_context
        self.enemy_context = enemy_context
        if combat_v2 or opponent_board or combat_context.cards:
            self.cat.combat_v2 = True
        self.start_combat_v2 = self.cat.combat_v2
        self.opponent_board = opponent_board
        self.hide_guide = bool(hide_guide)
        lo, hi = float(opponent_scale_range[0]), float(opponent_scale_range[1])
        if lo > hi:
            lo, hi = hi, lo
        self.opponent_scale_range: tuple[float, float] = (lo, hi)
        self.low_hp_drill_prob: float = max(0.0, min(1.0, float(low_hp_drill_prob)))
        self.opponent_scale: float = 1.0
        self._low_hp_drill_active: bool = False
        self._low_hp_drill_applied: bool = False
        self.rng = random.Random(seed)
        self.reset(seed)

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, *, hide_guide: Optional[bool] = None) -> np.ndarray:
        if seed is not None:
            self.rng = random.Random(seed)
        if hide_guide is not None:
            self.hide_guide = bool(hide_guide)
        rng = self.rng
        self.hp, self.gold, self.level, self.xp = 100, 3, 2, 0
        self.streak = 0
        self.wins, self.pvp = 0, 0
        self.cat.combat_v2 = self.start_combat_v2
        self.cat.combat_context = self.initial_context
        self.free_rolls = 0
        self.pending_components = 0
        self.augment_inventory = []
        self.augment_picks = {}
        self.pending_units = []
        self.last_battle = None
        self._gear_rng = random.Random(self._event_seed if seed is None else seed)
        self.unlocks = UnlockTracker(self.cat)
        self.event_sim = None
        if self.simulate_unlock_events:
            from tft_unlock_events import EventSimulation
            self._event_seed = int(seed) if seed is not None else self._event_seed + 1
            self.event_sim = EventSimulation(self.cat, self._event_seed ^ 0x1902)
        one = tuple(c for c in self.cat.by_cost[1] if self.unlocks.allowed(c.name))
        self.one_costs = one
        self.board: tuple[UnitState, ...] = (UnitState(name=rng.choice(one).name, star=1),)
        self.bench: tuple[UnitState, ...] = ()
        self.comp_scores = [0] * len(self.S.comps)
        self.locked = None
        self.ocr_reads = 0
        self.bot_hps = [100] * len(BOT_ARCHETYPES)
        self.bot_offsets = [rng.uniform(-0.04, 0.04) for _ in BOT_ARCHETYPES]
        if self.opponent_scale_range != (1.0, 1.0):
            lo, hi = self.opponent_scale_range
            self.opponent_scale = lo if abs(hi - lo) < 1e-9 else rng.uniform(lo, hi)
        else:
            self.opponent_scale = 1.0
        if self.low_hp_drill_prob > 0.0:
            self._low_hp_drill_active = rng.random() < self.low_hp_drill_prob
        else:
            self._low_hp_drill_active = False
        self._low_hp_drill_applied = False
        self.eliminated = 0
        self.s_idx = -1
        self.done = False
        self.result: Optional[dict] = None
        self._begin_next_stage()
        return self.obs()

    # ------------------------------------------------------------------
    def _update_lock(self, shop) -> None:
        comps = self.S.comps
        if self.locked is not None or not comps:
            return
        self.ocr_reads += 1
        tier_order = {"S": 0, "A": 1, "B": 2, "C": 3}
        for i, c in enumerate(comps):
            self.comp_scores[i] += sum(1 for n in shop if n and n in c.core)
        b = max(range(len(comps)), key=lambda i: (self.comp_scores[i], -tier_order.get(comps[i].tier, 9), -i))
        if self.comp_scores[b] >= 2 or (self.ocr_reads >= 12 and self.comp_scores[b] >= 1):
            self.locked = comps[b]

    def _add(self, name: str) -> bool:
        res = simulate_add_unit(self.board, self.bench, UnitState(name=name, star=1), MAX_BENCH)
        if res is None:
            return False
        self.board, self.bench, _ = res
        return True

    def acquire_augment(self,title):
        """Apply a new verified/specified pick once, never to the shared catalog."""
        return aug_events.acquire(self,title)

    def equip_augment_reward(self, index, item):
        return aug_events.equip_reward(self,index,item)

    def _level_up(self) -> None:
        while self.level < MAX_LEVEL and self.xp >= self.cat.xp_needed(self.level):
            self.xp -= self.cat.xp_needed(self.level)
            self.level += 1
            names = self.cat.combat_context.names
            if "向上流動" in names:
                self.hp += 2
                self.free_rolls += 2
            if self.level==8 and "史詩重抽" in names:
                self.free_rolls += 20
            if self.level==9 and "專打後期" in names:
                self.gold += 27
            if "生日禮物" in names:
                self.gold += 1

    def _equipment_drop(self, core):
        before = self.board
        item = None
        if self.cat.combat_v2:
            from tft_combat import ITEMS
            item = self._gear_rng.choice([g for g,key in ITEMS.items() if key!="ThiefsGloves"])
        self.board = _grant_item(before, core, self.cat, item)
        if self.event_sim:
            self.event_sim.on_item(before, self.board)

    def _refresh(self):
        self.shop = self.unlocks.shop(self.level, _owned_counter(self.board, self.bench), self.rng)
        if self.event_sim:
            self.event_sim.on_refresh(self.board)
        self._update_lock(self.shop)

    def _begin_next_stage(self) -> None:
        self.s_idx += 1
        stage = STAGES[self.s_idx]
        major, minor = int(stage[0]), int(stage[2])
        self.major, self.minor = major, minor
        self.is_pve = major == 1 or minor == 7
        self.is_carousel = major >= 2 and minor == 4
        rng = self.rng
        if self.s_idx >= 1 and self.level < MAX_LEVEL:
            self.xp += 2
            self._level_up()
        interest = aug_events.new_round(self,major,minor)
        if major == 1:
            inc = {2: 2, 3: 3, 4: 4}.get(minor, 4)
        else:
            a = abs(self.streak)
            inc = 5 + interest + (3 if a >= 5 else 2 if a >= 4 else 1 if a >= 2 else 0)
        self.gold += inc
        use_lock = None if self.hide_guide else self.locked
        core = use_lock.core if use_lock else frozenset()
        if self.is_pve:
            self.gold += rng.randint(2, 4) if major == 1 else rng.randint(4, 6)
            if major == 1 and minor in (2, 3):
                self._add(rng.choice(self.one_costs).name)
            if minor in (4, 7):
                self._equipment_drop(core)
        elif self.is_carousel:
            tier = self.cat.by_cost.get(min(5, max(1, major - 1))) or self.one_costs
            pool = tuple(c for c in tier if self.unlocks.allowed(c.name)) or self.one_costs
            if use_lock:
                pref = [c for c in pool if c.name in (use_lock.core | use_lock.flex)]
                pick = rng.choice(pref or pool).name
            else:
                pick = rng.choice(pool).name
            self._add(pick)
            self._equipment_drop(core)
        self._refresh()
        if (
            self._low_hp_drill_active
            and not self._low_hp_drill_applied
            and ((major == 3 and minor >= 5) or major >= 4)
        ):
            self._low_hp_drill_applied = True
            self.hp = min(self.hp, rng.randint(24, 42))
        self.actions_this_round = 0
        self.rolls_this_round = 0
        self.sells_this_round = 0
        self.board_moves_streak = 0
        self.just_bought_names: set[str] = set()

    def _board_slots(self) -> int:
        return sum(unit_slots(u, self.cat) for u in self.board)

    def to_game_state(self, *, hide_guide: Optional[bool] = None) -> GameState:
        hg = self.hide_guide if hide_guide is None else bool(hide_guide)
        core = frozenset() if (hg or not self.locked) else self.locked.core
        flex = frozenset() if (hg or not self.locked) else self.locked.flex
        return GameState(
            level=self.level,
            gold=self.gold,
            board=self.board,
            bench=self.bench,
            shop=self.shop,
            stage=STAGES[min(self.s_idx, len(STAGES) - 1)],
            hp=self.hp,
            streak=self.streak,
            xp=self.xp,
            core_targets=core,
            flex_targets=flex,
            max_bench=MAX_BENCH,
        )

    # ------------------------------------------------------------------
    def mask(self) -> np.ndarray:
        mask = self.S.build_mask(
            done=self.done,
            gold=self.gold,
            level=self.level,
            rolls_this_round=self.rolls_this_round,
            board=self.board,
            bench=self.bench,
            shop=self.shop,
            board_moves_streak=self.board_moves_streak,
            sells_this_round=self.sells_this_round,
            just_bought_names=self.just_bought_names,
            prices=self.unlocks.prices,
        )
        if not self.done:
            if self.free_rolls and self.rolls_this_round<MAX_ROLLS_PER_ROUND:
                mask[A_REROLL] = True
            if self.level<MAX_LEVEL and self.gold>=3 and "向上流動" in self.cat.combat_context.names:
                mask[A_LEVEL] = True
        return mask

    # ------------------------------------------------------------------
    def step(self, a: int) -> tuple[np.ndarray, float, bool, dict]:
        assert not self.done
        a = int(a)
        if not self.mask()[a]:
            a = A_END
        self.actions_this_round += 1
        cat = self.cat
        if a == A_END:
            pass
        elif a == A_REROLL:
            if self.free_rolls:
                self.free_rolls -= 1
            else:
                self.gold -= 2
            if "稜鏡票券" in cat.combat_context.names and self._gear_rng.random()<.45:
                self.free_rolls += 1
            self.rolls_this_round += 1
            self.unlocks.reroll(STAGES[self.s_idx])
            self._refresh()
            self.board_moves_streak = 0
        elif a == A_LEVEL:
            names = cat.combat_context.names
            self.gold -= 3 if "向上流動" in names else 4
            self.xp += 6 if "升級！" in names else 4
            self._level_up()
            self.board_moves_streak = 0
        elif a < A_SELL_BENCH:
            i = a - A_BUY
            info = cat.get(self.shop[i])
            if info and self._add(info.name):
                self.gold -= self.unlocks.prices.get(info.name, info.cost)
                s = list(self.shop)
                s[i] = None
                self.shop = tuple(s)
                self.just_bought_names.add(info.name)
                self.board_moves_streak = 0
        elif a < A_SELL_BOARD:
            i = a - A_SELL_BENCH
            u = self.bench[i]
            if getattr(self.cat, "tactical_obs", False):
                self.augment_inventory.extend(u.item_names)
                if u.component:
                    self.augment_inventory.append(u.component)
            self.gold += sell_value(self.unlocks.prices.get(u.name, unit_cost(u, cat)), u.star)
            self.bench = self.bench[:i] + self.bench[i + 1:]
            self.sells_this_round += 1
            self.board_moves_streak = 0
        elif a < A_DEPLOY:
            i = a - A_SELL_BOARD
            u = self.board[i]
            if getattr(self.cat, "tactical_obs", False):
                self.augment_inventory.extend(u.item_names)
                if u.component:
                    self.augment_inventory.append(u.component)
            self.gold += sell_value(self.unlocks.prices.get(u.name, unit_cost(u, cat)), u.star)
            self.board = self.board[:i] + self.board[i + 1:]
            self.sells_this_round += 1
            self.board_moves_streak = 0
        elif a < A_RETURN:
            i = a - A_DEPLOY
            self.board = self.board + (self.bench[i],)
            self.bench = self.bench[:i] + self.bench[i + 1:]
            self.board_moves_streak += 1
        elif a < A_SWAP:
            j = a - A_RETURN
            self.bench = self.bench + (self.board[j],)
            self.board = self.board[:j] + self.board[j + 1:]
            self.board_moves_streak += 1
        elif a >= A_SWAP:
            k = a - A_SWAP
            i, j = k // MAX_BOARD, k % MAX_BOARD
            bu, fu = self.bench[i], self.board[j]
            self.board = self.board[:j] + (bu,) + self.board[j + 1:]
            self.bench = self.bench[:i] + (fu,) + self.bench[i + 1:]
            if fu.name:
                self.just_bought_names.discard(fu.name)
            self.board_moves_streak += 1

        reward = 0.0
        if a == A_END or self.actions_this_round >= MAX_ACTIONS_PER_ROUND:
            reward = self._end_round()
        return self.obs(), reward, self.done, (self.result or {})

    # ------------------------------------------------------------------
    def _finish(self, rank: int, hp_bonus: bool) -> float:
        self.done = True
        rounds = self.s_idx + 1
        fit = RANK_REWARDS[rank] + 0.08 * rounds + (0.03 * max(0, self.hp) if hp_bonus else 0.0)
        self.result = {
            "rank": rank,
            "rounds": rounds,
            "hp": max(0, self.hp),
            "level": self.level,
            "power": round(objective_combat_power(self.board, self.cat), 2),
            "fitness": fit,
        }
        return (RANK_REWARDS[rank] + (0.03 * max(0, self.hp) if hp_bonus else 0.0)) / 10.0

    def _auto_fill(self) -> None:
        """比照真實 TFT：開戰時場上有空位會自動由備戰席補上（先補高費高星）。"""
        order = sorted(
            range(len(self.bench)),
            key=lambda i: (self.bench[i].star, unit_cost(self.bench[i], self.cat)),
            reverse=True,
        )
        used = self._board_slots()
        moved = []
        for i in order:
            u = self.bench[i]
            if len(self.board) + len(moved) >= MAX_BOARD:
                break
            if used + unit_slots(u, self.cat) <= self.level:
                moved.append(i)
                used += unit_slots(u, self.cat)
        if moved:
            self.board = self.board + tuple(self.bench[i] for i in moved)
            self.bench = tuple(u for k, u in enumerate(self.bench) if k not in moved)

    def _unlock_combat(self, won, damage=0):
        xayah = any(c and c.key == "Xayah" for c in (self.cat.get(u.name) for u in self.board))
        if self.event_sim:
            units, instruments, spans, kills = self.event_sim.forecast(self.board, self.level, won)
            self.event_sim.apply(self.unlocks, self.s_idx, self.level, units, pvp=not self.is_pve,
                                 won=won, gold=self.gold, instruments=instruments,
                                 spans=spans, kills=kills, player_damage=damage)
        elif self.is_pve:
            self.unlocks.event(self.s_idx, self.level, gold=self.gold)
        else:
            self.unlocks.event(self.s_idx, self.level, pvp=True, won=won,
                               gold=self.gold, xayah=xayah, xayah_player_damage=damage)

    def _end_round(self) -> float:
        rng = self.rng
        reward = 0.0
        self._auto_fill()
        if not self.is_carousel and not self.event_sim:
            self.unlocks.board(self.board, self.level, combat=True)
        xayah = any(c and c.key == "Xayah" for c in (self.cat.get(u.name) for u in self.board))
        if self.is_pve:
            self._unlock_combat(True)
        self.last_battle = None
        ctx = self.cat.combat_context
        if ctx.cards:
            ctx = self.cat.combat_context = replace(ctx, level=self.level, hp=self.hp, stage=self.major)
        fielded = self.board[:1] if ctx.solo else self.board
        my_power = objective_combat_power(fielded, self.cat)
        ref = self.S.base_curve[min(self.s_idx, len(self.S.base_curve) - 1)]
        reward += 0.03 * float(np.tanh(my_power / max(1.0, ref) - 1.0))
        if not (self.is_pve or self.is_carousel):
            if "私房錢" in ctx.names:
                self.gold += 3
            if "大器晚成" in ctx.names:
                self.xp += 2
                self._level_up()
            living = [i for i, h in enumerate(self.bot_hps) if h > 0]
            if living:
                powers = {
                    i: _bot_power_at(BOT_ARCHETYPES[i], self.s_idx, self.S.base_curve, self.bot_offsets[i], rng)
                    * self.opponent_scale
                    for i in living
                }
                opp = rng.choice(living)
                my_roll = my_power * rng.uniform(0.94, 1.06)
                opp_roll = powers[opp]
                # Power-curve bots have no real units. Only resolve a fight for a supplied board.
                roster = self.opponent_board(self.s_idx, opp) if self.opponent_board else None
                if roster is not None:
                    from tft_combat import fight, unit_damage as calibrated_damage
                    self.last_battle = fight(fielded, roster, self.cat,
                                             left_context=ctx,right_context=self.enemy_context)
                    battle = self.last_battle
                    survivors = battle.left if battle.winner > 0 else battle.right
                    fraction = sum(r.hp > 0 for r in survivors)/max(1,len(survivors))
                    unit_damage = calibrated_damage(self.major, fraction)
                else:
                    margin = abs(my_roll-opp_roll)/max(4.0, my_roll, opp_roll)
                    unit_damage = min(8, max(1, int(round(1 + margin*10))))
                    if self.cat.combat_v2:
                        from tft_combat import unit_damage as calibrated_damage
                        unit_damage = calibrated_damage(self.major,(1+margin*10)/8)
                self.pvp += 1
                if ctx.cards:
                    self.cat.combat_context = replace(ctx, rounds=ctx.rounds+1)
                base = _stage_base_damage(self.major)
                before_hp = self.bot_hps[opp]
                won = self.last_battle.winner > 0 if self.last_battle else my_roll >= opp_roll
                if self.last_battle and not self.last_battle.winner:
                    self.streak = 0
                    self.hp -= base+1
                    self.bot_hps[opp] -= base+1
                    reward -= .0025*(base+1)
                elif won:
                    self.wins += 1
                    self.gold += 1
                    self.streak = self.streak + 1 if self.streak >= 0 else 1
                    self.bot_hps[opp] -= base + unit_damage
                    reward += 0.025
                else:
                    self.streak = self.streak - 1 if self.streak <= 0 else -1
                    dmg = (base + unit_damage)*(2 if "詛咒之冠" in ctx.names else 1)
                    self.hp -= dmg
                    reward -= 0.0025 * dmg
                self._unlock_combat(won, before_hp-self.bot_hps[opp])
                aug_events.after_pvp(self,won)
                others = [i for i in living if i != opp]
                rng.shuffle(others)
                for k in range(0, len(others) - 1, 2):
                    x, y = others[k], others[k + 1]
                    px, py = powers[x], powers[y]
                    if px >= py:
                        self.bot_hps[y] -= base + min(8, max(1, int(round(1 + (px - py) / max(4.0, px) * 10))))
                    else:
                        self.bot_hps[x] -= base + min(8, max(1, int(round(1 + (py - px) / max(4.0, py) * 10))))
                if len(others) % 2 == 1 and rng.random() < 0.5:
                    self.bot_hps[others[-1]] -= base + 2
                self.eliminated += sum(1 for i in living if self.bot_hps[i] <= 0)
                if self.hp <= 0:
                    alive = sum(1 for h in self.bot_hps if h > 0)
                    return reward + self._finish(max(1, min(8, alive + 1)), False)
                if self.eliminated >= len(BOT_ARCHETYPES):
                    return reward + self._finish(1, True)
        if self.s_idx + 1 >= len(STAGES):
            higher = sum(1 for h in self.bot_hps if h > self.hp)
            return reward + self._finish(max(1, min(8, higher + 1)), True)
        if ctx.solo and not self.is_carousel:
            if self.last_battle:
                self.xp += sum(f.hp<=0 for f in self.last_battle.right)
                self._level_up()
            self.cat.combat_context = replace(self.cat.combat_context,solo_combats=ctx.solo_combats+1)
            if ctx.solo_combats==4:
                self.pending_components += 2
        if xayah and int(STAGES[self.s_idx + 1][0]) >= 2 and not self.is_carousel:
            self.unlocks.event(("interest", self.s_idx), self.level, xayah=True,
                               xayah_interest=min(5, self.gold // 10))
        self._begin_next_stage()
        return reward

    # ------------------------------------------------------------------
    def obs(self, *, hide_guide: Optional[bool] = None) -> np.ndarray:
        hg = self.hide_guide if hide_guide is None else bool(hide_guide)
        win_rate = (self.wins / float(self.pvp)) if self.pvp > 0 else 0.5
        core = frozenset() if (hg or not self.locked) else self.locked.core
        flex = frozenset() if (hg or not self.locked) else self.locked.flex
        alive = sum(1 for h in self.bot_hps if h > 0)
        avg_bhp = float(np.mean([max(0, h) for h in self.bot_hps]))
        return self.S.encode_obs(
            hp=self.hp,
            gold=self.gold,
            level=self.level,
            xp=self.xp,
            streak=self.streak,
            s_idx=self.s_idx,
            major=self.major,
            minor=self.minor,
            is_pve=self.is_pve,
            is_carousel=self.is_carousel,
            actions_this_round=self.actions_this_round,
            rolls_this_round=self.rolls_this_round,
            board=self.board,
            bench=self.bench,
            shop=self.shop,
            win_rate=win_rate,
            core_targets=core,
            flex_targets=flex,
            alive_bots=alive,
            avg_bot_hp=avg_bhp,
            hide_guide=hg,
            prices=self.unlocks.prices,
        )
