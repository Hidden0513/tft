"""TFT 自主多步推演思考引擎（階段 B：動態 Top-3 攻略參考 + 2~3 步前瞻推演 + 對局工作記憶 + 全程 神經活化）。

核心設計：
1. 多線動態攻略參考（Flexible Top-3 Comp Tracking）：
   - 讀取 choko_meta.json 作為版本字典（唯讀），依場上/備戰星級進度、成型距離與裝備組件動態計算相容分。
   - 3-5 前保持多線彈性不鎖死；3-5 / 4-1 若進高費 2★ 核心或關鍵裝備可自動平滑轉陣。
2. 多步盤面推演（2~3 步 Lookahead Beam Search）：
   - 結合 神經元 PPOBrain 先驗/價值 V 與戰棋物理（對子升 2★/3★、羈絆斷點、利息門檻、標準升等節奏）做多步推演。
3. 對局內工作記憶與止血機制（Working Memory & Survival Urgency）：
   - 追蹤近 3 回合掉血與當前階段血量計算 urgency (0..1)；高急迫度時自動破除 50 金利息限制，優先拉等補人口與高頻 D 牌搜二星鎖血。
4. 統一棋子動態保留評分（Unified Unit Valuation）：
   - 統一評估所有棋子保留價值，最低分非核心/非對子 1★ 雜牌進入清倉佇列；裝備優先配給當前最強過渡打工仔。
5. 背景反事實推演（Background Deliberation）：
   - 戰鬥與待機期間以 2~3 Hz 模擬下一回合進牌與血量分支並前向推論 PPOBrain，維持 神經元全程真實活化。
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Iterable, Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
import torch

from tft_evaluator import (
    COPY_EQUIV,
    Catalog,
    GameState,
    MAX_BENCH,
    MAX_LEVEL,
    UnitState,
    _board_combat_power,
    combat_traits,
    parse_stage,
    sell_value,
    simulate_add_unit,
    total_trait_score,
    trait_counts,
    trait_tier_score,
    unit_base_power,
    unit_cost,
    unit_slots,
)
from tft_ppo_brain import PPOBrain
from tft_level_prior import preference as level_preference
from tft_strategy import MAX_LEVEL_KEYS_PER_BURST
from tft_ppo_env import (
    A_BUY,
    A_DEPLOY,
    A_END,
    A_LEVEL,
    A_REROLL,
    A_SELL_BENCH,
    A_SWAP,
    MAX_ACTIONS_PER_ROUND,
    MAX_BOARD,
    MAX_ROLLS_PER_ROUND,
    N_ACTIONS,
    Shared,
    stage_to_index,
)
from tft_sim_trainer import CompDef, load_meta_comps, objective_combat_power

# 基礎散裝編號對應定位：1弓(AD) 2斗篷(Tank) 3鎖甲(Tank) 4大劍(AD) 5魔棒(AP) 6眼淚(AP) 7腰帶(Tank) 8手套(Carry)
AD_COMPONENTS = frozenset({1, 4, 8})
AP_COMPONENTS = frozenset({5, 6, 8})
TANK_COMPONENTS = frozenset({2, 3, 7})

# 標準營運目標等級曲線：(major, minor) -> 理想最低等級
STANDARD_TEMPO_LEVEL: dict[tuple[int, int], int] = {
    (2, 1): 4,
    (2, 5): 5,
    (3, 2): 6,
    (3, 5): 6,
    (4, 1): 7,
    (4, 2): 8,
    (4, 5): 8,
    (5, 1): 8,
    (5, 2): 9,
    (5, 5): 9,
}


@dataclass(frozen=True)
class CompRoute:
    name: str
    tier: str
    weight: float          # 正規化於 Top-3 之權重 (0..1)
    raw_score: float       # 原始相容總分
    core: frozenset[str]
    flex: frozenset[str]
    matched_core: tuple[str, ...]
    core_2star: int


@dataclass(frozen=True)
class UnitValuation:
    location: str          # "board" | "bench"
    index: int
    name: Optional[str]
    star: int
    cost: int
    items: int
    score: float
    is_pair: bool
    is_route_core: bool
    route_weight: float
    trait_delta: float
    replaceable_junk: bool


@dataclass(frozen=True)
class PlanRecommendation:
    act_code: str                  # "SHOP_1..5" | "SELL" | "F_LEVEL" | "D_REROLL" | "WAIT"
    ppo_action: int                # 對應 0..135 原子動作
    beam_score: float
    expected_power: float
    expected_gold: int
    sell_bench_idx: Optional[int] = None
    shop_slot: Optional[int] = None
    reason: str = ""
    review_board: bool = False
    review_shop_for: Optional[str] = None


def compute_survival_urgency(
    stage: str,
    hp: Optional[int],
    recent_hp_drops: Sequence[int] = (),
    streak: int = 0,
) -> float:
    """依階段、當前血量與近 2~3 回合失血速度計算保血急迫度 urgency (0.0 ~ 1.0)。"""
    major, minor = parse_stage(stage)
    safe_hp = 100 if hp is None else max(0, min(100, int(hp)))

    # 1. 基礎血量壓力
    if safe_hp >= 78:
        u = 0.08
    elif safe_hp > 45:
        u = 0.12 + ((78.0 - safe_hp) / 33.0) * 0.36
    else:
        u = 0.62 + ((45.0 - safe_hp) / 45.0) * 0.38

    # 2. 第 4 階段以後殘血 (HP <= 45) 強制拉高急迫度破息鎖血
    if major >= 4 and safe_hp <= 45:
        u = max(u, 0.74 + ((45.0 - safe_hp) / 45.0) * 0.26)
    elif major >= 5 and safe_hp <= 60:
        u = max(u, 0.65)
    elif major == 3 and minor >= 5 and safe_hp <= 42:
        u = max(u, 0.68)

    # 3. 連續失血止血觸發：連續 2 回合掉血 >= 10，或近 2 回合累計失血 >= 22
    drops = [int(d) for d in recent_hp_drops if d is not None]
    if len(drops) >= 2 and drops[-1] >= 10 and drops[-2] >= 10:
        u = max(u + 0.25, 0.78)
    elif len(drops) >= 2 and (drops[-1] + drops[-2]) >= 22:
        u = max(u + 0.20, 0.72)
    elif drops and drops[-1] >= 15:
        u = max(u + 0.16, 0.66)

    if streak <= -4 and major >= 3 and safe_hp <= 58:
        u += 0.12

    return round(float(max(0.0, min(1.0, u))), 3)


def target_tempo_level(stage: str) -> int:
    major, minor = parse_stage(stage)
    if major <= 1:
        return 3
    best_lv = 4
    for (mj, mn), lv in STANDARD_TEMPO_LEVEL.items():
        if (major, minor) >= (mj, mn):
            best_lv = max(best_lv, lv)
    return best_lv


class WorkingMemory:
    """對局內短期工作記憶：記錄回合血量軌跡、連敗失血、主線轉陣歷史與最新推演理由。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.last_stage: Optional[str] = None
        self.last_hp: Optional[int] = None
        self.recent_hp_drops: deque[int] = deque(maxlen=3)
        self.primary_route_history: deque[str] = deque(maxlen=6)
        self.pivot_count: int = 0
        self.urgency: float = 0.08
        self.reserve_gold: int = 50
        self.last_reason: str = "開局觀察進牌"
        self.bg_tick: int = 0

    def observe_round(self, stage: str, hp: Optional[int], streak: int = 0) -> float:
        if stage and stage != self.last_stage:
            if (
                self.last_stage
                and not self.last_stage.startswith("1-")
                and not self.last_stage.endswith(("-4", "-7"))
                and self.last_hp is not None
                and hp is not None
            ):
                drop = max(0, int(self.last_hp) - int(hp))
                if drop <= 45:
                    self.recent_hp_drops.append(drop)
            self.last_stage = stage
        if hp is not None and 0 < int(hp) <= 100:
            self.last_hp = int(hp)
        self.urgency = compute_survival_urgency(
            stage or (self.last_stage or "2-1"),
            hp if hp is not None else self.last_hp,
            tuple(self.recent_hp_drops),
            streak=streak,
        )
        return self.urgency

    def record_primary_route(self, route_name: str, stage: str) -> bool:
        """記錄當前第一順位路線；若 3-5 後發生實質主線切換則計為一次主動轉陣。"""
        if not route_name:
            return False
        pivoted = False
        if self.primary_route_history and self.primary_route_history[-1] != route_name:
            maj, mn = parse_stage(stage)
            if (maj == 3 and mn >= 5) or maj >= 4:
                self.pivot_count += 1
                pivoted = True
        self.primary_route_history.append(route_name)
        return pivoted


class ThinkEngine:
    """整合多線動態攻略參考、2~3 步前瞻推演、統一棋子評分與背景 神經推演之思考核心。"""

    def __init__(
        self,
        catalog: Catalog,
        *,
        ppo_brain: Optional[PPOBrain] = None,
        ppo_shared: Optional[Shared] = None,
        meta_path: Path | None = None,
        device: str = "cpu",
        autonomous: bool = False,
        align_ppo_power: bool = True,
        require_route_evidence: bool = False,
    ):
        self.require_route_evidence = require_route_evidence
        self.catalog = catalog
        self.ppo_brain = ppo_brain
        self.activity_size = ppo_brain.total_neurons if ppo_brain is not None else 96
        self.ppo_shared = ppo_shared
        self.device = device
        self.autonomous = bool(autonomous)
        self.power_search = self.autonomous and getattr(ppo_brain, "total_neurons", None) == 24576
        if self.power_search:
            from copy import copy
            self.catalog = copy(catalog)
            self.catalog.combat_v2 = True
            # Use the same item, star, formation and augment state for search
            # and PPO. Keep the caller's encoder and other matches isolated.
            if align_ppo_power and self.ppo_shared is not None:
                self.ppo_shared = copy(self.ppo_shared)
                self.ppo_shared.catalog = self.catalog
                self.catalog.tactical_obs = True
        self.comps: list[CompDef] = [] if self.autonomous else load_meta_comps(catalog, meta_path)
        self.comp_profiles: dict[str, str] = {c.name: self._infer_comp_item_profile(c) for c in self.comps}
        self.memory = WorkingMemory()
        self.top_routes: list[CompRoute] = []
        self.five = None
        self.route_purchases = True
        self.shop_tracker = None
        self.last_roll_chance = 0.
        self._last_bg_ts: float = 0.0
        self._last_bg_neural: list[float] = [0.05] * self.activity_size
        self._last_state: Optional[GameState] = None
        self._last_components: tuple[int, ...] = ()
        self._last_obs_np: Optional[np.ndarray] = None
        self._last_logits_1d: Optional[torch.Tensor] = None
        self._last_v_pred: float = 0.0
        self._joint_guide = None

    def _infer_comp_item_profile(self, comp: CompDef) -> str:
        """由核心高費英雄射程與名稱推斷陣容主要裝備屬性偏好 (ad / ap / balanced)。"""
        ap_kws = ("法", "魔", "星朵拉", "安妮", "歐羅拉", "卡爾瑟斯", "馬爾札哈", "柔依", "珍娜", "梅爾", "弗拉迪米爾")
        ad_kws = ("剎雅", "吉茵珂絲", "達瑞文", "凱爾", "姬亞娜", "燼", "凱莎", "法洛士", "煞蜜拉", "歐拉夫")
        ap_hits = sum(1 for n in comp.core if any(k in n for k in ap_kws))
        ad_hits = sum(1 for n in comp.core if any(k in n for k in ad_kws))
        if ad_hits > ap_hits:
            return "ad"
        if ap_hits > ad_hits:
            return "ap"
        return "balanced"

    def enable_five_routes(self):
        from tft_five_routes import FiveCoach
        if not self.power_search:
            raise ValueError("需要 24576 自主推演")
        self.five = FiveCoach(self.catalog)
        self.top_routes = []

    def reset_match(self) -> None:
        self.memory.reset()
        self.shop_tracker = None
        self.last_roll_chance = 0.
        if self.five:
            self.five.reset()
        self.top_routes = []
        self._last_state = None
        self._last_components = ()

    def on_stage_change(self, stage: str, hp: Optional[int], streak: int = 0) -> float:
        return self.memory.observe_round(stage, hp, streak=streak)

    # ------------------------------------------------------------------
    # 1. 多線動態攻略參考（Top-3 Routes & Stage 3-5/4-1 Smooth Pivot）
    # ------------------------------------------------------------------
    def update_comp_routes(
        self,
        state: GameState,
        component_ids: Sequence[int] = (),
    ) -> list[CompRoute]:
        self._last_state = state
        self._last_components = tuple(int(c) for c in component_ids)
        if self.five:
            coach = self.five
            coach.tracker = self.shop_tracker
            ranked = coach.rank(state, component_ids)
            self.top_routes = []
            for score,r in ranked[:3]:
                core = frozenset(r["core"])
                flex = frozenset(n for n,p in coach.profiles[r["name"],state.level].items()
                                 if p >= .28 and n not in core)
                self.top_routes.append(CompRoute(
                    r["name"],r["tier"],coach.weights[r["name"]],score,core,flex,
                    tuple(n for n in r["core"] if coach.copies[n]),
                    sum(coach.copies[n] >= 3 for n in core)))
            if not self.memory.primary_route_history or self.memory.primary_route_history[-1] != coach.primary["name"]:
                self.memory.record_primary_route(coach.primary["name"], state.stage)
            return self.top_routes
        if self.autonomous or not self.comps:
            self.top_routes = []
            return []

        cat = self.catalog
        major, minor = parse_stage(state.stage)
        early_flex_phase = (major < 3) or (major == 3 and minor < 5)

        # 統計場上與備戰每位英雄最高星級與等價張數
        max_star: dict[str, int] = {}
        copies: Counter[str] = Counter()
        itemized_names: set[str] = set()
        for u in state.board + state.bench:
            if not u.name:
                continue
            rname = cat.resolve(u.name) or u.name
            max_star[rname] = max(max_star.get(rname, 0), int(u.star))
            copies[rname] += COPY_EQUIV.get(u.star, 1)
            if u.items > 0:
                itemized_names.add(rname)

        shop_resolved = [cat.resolve(s) or s for s in state.shop if s]
        comp_set = Counter(int(x) for x in component_ids)
        ad_cnt = sum(comp_set[k] for k in AD_COMPONENTS)
        ap_cnt = sum(comp_set[k] for k in AP_COMPONENTS)

        tier_bonus_map = {"S": 0.95, "A": 0.65, "B": 0.30, "C": 0.0}
        tier_decay = 1.0 if early_flex_phase else 0.45

        scored: list[tuple[float, CompDef, list[str], int]] = []
        for comp in self.comps:
            sc = tier_bonus_map.get(comp.tier, 0.1) * tier_decay
            matched_c: list[str] = []
            c_2star = 0

            for cname in comp.core:
                st = max_star.get(cname, 0)
                info = cat.get(cname)
                cost = info.cost if info else 2
                if st > 0:
                    matched_c.append(cname)
                    if st == 1:
                        sc += 2.4 + (0.85 if copies[cname] >= 2 else 0.0)
                    elif st == 2:
                        c_2star += 1
                        # 高費 2★ 核心大幅拉升路線分數，驅動 3-5 / 4-1 自然轉陣
                        sc += 6.6 + 1.35 * max(0, cost - 2)
                    else:
                        c_2star += 1
                        sc += 10.5 + 1.5 * max(0, cost - 2)
                    if cname in itemized_names:
                        sc += 2.6 + 0.4 * max(0, cost - 2)
                elif cname in shop_resolved and ( info is None or state.gold >= info.cost ):
                    sc += 1.15

            for fname in comp.flex:
                st = max_star.get(fname, 0)
                info = cat.get(fname)
                cost = info.cost if info else 2
                if st == 1:
                    sc += 1.05 + (0.40 if copies[fname] >= 2 else 0.0)
                elif st >= 2:
                    sc += 2.65 + 0.55 * max(0, cost - 2)
                elif fname in shop_resolved:
                    sc += 0.35

            # 成型距離加分
            if comp.core:
                sc += 2.4 * (len(matched_c) / float(len(comp.core)))

            # 裝備組件契合度加分
            prof = self.comp_profiles.get(comp.name, "balanced")
            if prof == "ad" and ad_cnt > ap_cnt:
                sc += min(2.6, 0.85 * (ad_cnt - ap_cnt + 1))
            elif prof == "ap" and ap_cnt > ad_cnt:
                sc += min(2.6, 0.85 * (ap_cnt - ad_cnt + 1))
            elif comp_set:
                sc += 0.45

            scored.append((sc, comp, matched_c, c_2star))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_raw = scored[:3]
        if not top_raw:
            self.top_routes = []
            return []

        # 3-5 前高溫度保持多線彈性；3-5 後低溫度聚焦主線但允許高費 2★ 超車轉陣
        tau = 3.1 if early_flex_phase else 1.75
        max_s = top_raw[0][0]
        exps = [math.exp((item[0] - max_s) / tau) for item in top_raw]
        sum_e = sum(exps) or 1.0

        routes: list[CompRoute] = []
        for (sc, comp, mc, c2), e_val in zip(top_raw, exps):
            routes.append(
                CompRoute(
                    name=comp.name,
                    tier=comp.tier,
                    weight=round(e_val / sum_e, 3),
                    raw_score=round(sc, 2),
                    core=comp.core,
                    flex=comp.flex,
                    matched_core=tuple(mc),
                    core_2star=c2,
                )
            )
        self.top_routes = routes
        if routes:
            self.memory.record_primary_route(routes[0].name, state.stage)
        return routes

    def unit_route_weight(self, name: Optional[str]) -> tuple[float, bool]:
        """回傳該英雄在當前 Top-3 路線中的綜合權重 (0..1) 與是否為任一 Top-2 核心。"""
        if self.five:
            # Ranking a provisional route must not protect reserves or
            # create apparent board value before we own evidence for it.
            if not self.route_purchases or (self.require_route_evidence and not self.five.committed):
                return 0., False
            return self.five.unit_weight(name)
        if not name or not self.top_routes:
            return 0.0, False
        rname = self.catalog.resolve(name) or name
        w_sum = 0.0
        is_core = False
        for idx, r in enumerate(self.top_routes):
            if rname in r.core:
                w_sum += r.weight * 1.0
                if idx < 2 and r.weight >= 0.25:
                    is_core = True
            elif rname in r.flex:
                w_sum += r.weight * 0.55
        return min(1.0, w_sum), is_core

    def dynamic_target_sets(self) -> tuple[frozenset[str], frozenset[str]]:
        """匯出動態 Top-3 參考目標集合供 PPO 觀測與棋盤過渡使用（不鎖死單陣）。"""
        if self.five and self.top_routes:
            return self.top_routes[0].core, self.top_routes[0].flex
        if self.autonomous or not self.top_routes:
            return frozenset(), frozenset()
        primary = self.top_routes[0]
        cores = set(primary.core)
        flexes = set(primary.flex)
        for r in self.top_routes[1:]:
            if r.weight >= 0.22:
                flexes.update(r.core)
                flexes.update(r.flex)
        return frozenset(cores), frozenset(flexes - cores)

    # ------------------------------------------------------------------
    # 2. 對局工作記憶預算規劃（打破 50 元利息死守）
    # ------------------------------------------------------------------
    def compute_budget_reserve(self, state: GameState) -> tuple[int, str]:
        """依當前 urgency 與階段決定最低保留金幣（高急迫度自動破息鎖血）。"""
        u = self.memory.observe_round(state.stage, state.hp, streak=state.streak)
        major, _ = parse_stage(state.stage)
        gold = max(0, int(state.gold or 0))

        if major <= 1:
            res, tag = 0, "野怪開局全買"
        elif u >= 0.80 or (state.hp is not None and state.hp <= 28):
            res, tag = 0, f"極危止血(Urg={u:.2f})全花破息鎖血"
        elif u >= 0.65:
            res, tag = 10, f"高壓止血(Urg={u:.2f})破50息降底10金"
        elif u >= 0.45:
            res = min(30, (gold // 10) * 10)
            res = max(0, res - 10) if gold >= 30 else 0
            tag = f"中度承壓(Urg={u:.2f})彈性保20~30息提節奏"
        else:
            res = min(50, (gold // 10) * 10)
            if major == 2 and res > 30:
                res = 30
            tag = f"穩血營運(Urg={u:.2f})保{res}金利息"

        if major >= 4 and state.level <= 6 and gold >= 24:
            res = min(res, 20)
            tag = f"4階拉7破卡等(Lv{state.level}, 保底{res}金)"
        elif major >= 4 and state.level == 7 and gold >= 48 and u >= 0.45:
            res = min(res, 20)
            tag = f"4階7等拉升/搜牌(Urg={u:.2f}, 保底{res}金)"

        if self.five and self.five.primary:
            res = self.five.budget(state,res)
            tag = f"{self.five.plan} 預留{res}金"
        self.memory.reserve_gold = res
        return res, tag

    # ------------------------------------------------------------------
    # 3. 統一棋子動態保留評分與爛牌清倉佇列
    # ------------------------------------------------------------------
    def valuate_units(self, state: GameState) -> tuple[list[UnitValuation], list[UnitValuation]]:
        """計算場上與備戰席所有棋子之統一保留價值，標記可優先清倉的備戰席雜牌。"""
        cat = self.catalog
        star1_cnt: Counter[str] = Counter()
        star2_cnt: Counter[str] = Counter()
        board_cnt: Counter[str] = Counter()

        for u in state.board:
            if u.name:
                rn = cat.resolve(u.name) or u.name
                board_cnt[rn] += 1
                if u.star == 1:
                    star1_cnt[rn] += 1
                elif u.star == 2:
                    star2_cnt[rn] += 1
        for u in state.bench:
            if u.name:
                rn = cat.resolve(u.name) or u.name
                if u.star == 1:
                    star1_cnt[rn] += 1
                elif u.star == 2:
                    star2_cnt[rn] += 1

        base_t_score = total_trait_score([u.name for u in state.board], cat)

        def _eval_one(u: UnitState, loc: str, idx: int) -> UnitValuation:
            rname = (cat.resolve(u.name) or u.name) if u.name else None
            cost = unit_cost(u, cat)
            star = max(1, min(3, int(u.star)))
            items = max(0, int(u.items))
            is_pair = bool(
                rname
                and ((star == 1 and star1_cnt[rname] >= 2) or (star == 2 and star2_cnt[rname] >= 2))
            )
            rw, is_core = self.unit_route_weight(rname)

            if loc == "board":
                if not rname or board_cnt[rname] > 1:
                    t_delta = 0.0
                else:
                    without = [x.name for k, x in enumerate(state.board) if k != idx]
                    t_delta = max(0.0, base_t_score - total_trait_score(without, cat))
                dep_bonus = 3.4 if (not rname or board_cnt[rname] == 1) else -1.5
            else:
                if not rname or board_cnt[rname] >= 1:
                    t_delta = 0.0
                else:
                    with_u = [x.name for x in state.board] + [rname]
                    t_delta = max(0.0, total_trait_score(with_u, cat) - base_t_score)
                dep_bonus = 0.0

            star_val = {1: 2.0 * cost, 2: 5.8 * cost + 4.5, 3: 14.0 * cost + 10.0}[star]
            sc = (
                star_val
                + dep_bonus
                + 9.5 * items
                + (5.2 + 0.7 * cost if is_pair else 0.0)
                + 2.5 * t_delta
                + 6.8 * rw
                + (2.2 if is_core else 0.0)
            )
            if rname is None:
                sc = 4.0 + 9.5 * items

            is_junk = bool(
                loc == "bench"
                and rname is not None
                and star == 1
                and items == 0
                and not is_pair
                and not is_core
                and rw < 0.26
            )
            return UnitValuation(
                location=loc,
                index=idx,
                name=rname,
                star=star,
                cost=cost,
                items=items,
                score=round(sc, 2),
                is_pair=is_pair,
                is_route_core=is_core,
                route_weight=round(rw, 3),
                trait_delta=round(t_delta, 2),
                replaceable_junk=is_junk,
            )

        board_vals = [_eval_one(u, "board", i) for i, u in enumerate(state.board)]
        bench_vals = [_eval_one(u, "bench", i) for i, u in enumerate(state.bench)]
        return board_vals, bench_vals

    def get_clearance_queue(self, state: GameState) -> list[UnitValuation]:
        """回傳備戰席可安全清倉賣出之低價值雜牌佇列（滿席/擁擠時自動降級清出最低價值1★無裝牌）。"""
        _, bench_vals = self.valuate_units(state)
        junk = [v for v in bench_vals if v.replaceable_junk]
        junk.sort(key=lambda v: (v.score, v.cost))
        if junk:
            return junk
        major, _ = parse_stage(state.stage)
        crowded = len(state.bench) >= state.max_bench or (len(state.bench) >= state.max_bench - 1 and (major >= 3 or (state.gold or 0) >= 40))
        if crowded:
            fb = [v for v in bench_vals if v.name is not None and v.star == 1 and v.items == 0]
            fb.sort(key=lambda v: (v.is_route_core, v.is_pair, v.score, v.cost))
            return fb[:3]
        return []

    def rank_item_holders(self, state: GameState, role: str = "carry") -> list[int]:
        """為當前裝備挑選場上最佳過渡打工／主C配戴順位（不苦等未抽到的高費卡）。"""
        board_vals, _ = self.valuate_units(state)
        scored: list[tuple[float, int]] = []
        for bv in board_vals:
            if bv.items >= 3:
                continue
            info = self.catalog.get(bv.name) if bv.name else None
            rng = info.attack_range if info else 1
            role_fit = 0.0
            if role == "front":
                role_fit = 4.5 if rng <= 2 else -2.0
            elif role in ("ad", "ap", "carry"):
                role_fit = 3.5 if rng >= 3 else 1.0
            profile = self.catalog.profile(bv.name) if self.catalog.combat_v2 else None
            if profile:
                kind = profile["role"]
                if role == "front" and "Tank" in kind:
                    role_fit += 2
                elif role in ("ap", "ad"):
                    role_fit += 2 if (role == "ap") == kind.startswith("Magic") else -2
            scored.append((bv.score + role_fit, bv.index))
        scored.sort(reverse=True)
        return [idx for _, idx in scored]

    # ------------------------------------------------------------------
    # 4. 多步前瞻盤面推演（2~3 步 Lookahead Beam Search + PPO 先驗）
    # ------------------------------------------------------------------
    def _ppo_priors(
        self,
        state: GameState,
        used: Sequence[str],
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, list[float]]:
        """執行 神經元前向推論，取得各原子動作 log-prob 先驗、價值 V 與 完整神經活性。"""
        if self.ppo_brain is None or self.ppo_shared is None:
            uniform = np.where(legal_mask, 0.0, -1e9).astype(np.float32)
            self._last_obs_np = None
            self._last_logits_1d = None
            self._last_v_pred = 0.0
            return uniform, 0.0, [0.05] * self.activity_size
        st_str = state.stage or "2-1"
        s_idx, major, minor = stage_to_index(st_str)
        c_t, f_t = self.dynamic_target_sets()
        obs_np = self.ppo_shared.encode_obs(
            hp=state.hp if state.hp is not None else (self.memory.last_hp or 100),
            gold=max(0, int(state.gold or 0)),
            level=state.level,
            xp=state.xp,
            streak=state.streak,
            s_idx=s_idx,
            major=major,
            minor=minor,
            is_pve=(major == 1) or (minor == 7),
            is_carousel=(major >= 2) and (minor == 4),
            actions_this_round=min(MAX_ACTIONS_PER_ROUND, len(used)),
            rolls_this_round=min(MAX_ROLLS_PER_ROUND, used.count("D_REROLL")),
            board=state.board[:MAX_BOARD],
            bench=state.bench[:MAX_BENCH],
            shop=state.shop[:5],
            win_rate=0.5,
            core_targets=c_t,
            flex_targets=f_t,
            hide_guide=self.autonomous,
            prices=self.shop_tracker.prices if self.shop_tracker is not None else None,
        )
        obs_t = torch.as_tensor(obs_np[None], device=self.device)
        mask_t = torch.as_tensor(legal_mask[None], device=self.device)
        with torch.no_grad():
            logits, val = self.ppo_brain(obs_t, mask_t)
            log_probs = torch.log_softmax(logits[0], dim=-1).cpu().numpy()
            v_pred = float(val[0].item())
            activity_vec = self.ppo_brain.activity_ui(obs_t)
        self._last_obs_np = obs_np
        self._last_logits_1d = logits[0]
        self._last_v_pred = v_pred
        self._last_bg_neural = activity_vec
        return log_probs, v_pred, activity_vec

    @staticmethod
    def swap_worthwhile(gain: float, replaces_duplicate: bool) -> bool:
        # Confirmed swaps have a pair cooldown. Allow a neutral trade to restore
        # distinct traits, but never trade away an objectively stronger unit.
        return gain >= (0.0 if replaces_duplicate else 0.5)

    def active_tiers(self, board):
        counts = combat_traits(board, self.catalog)
        return {(trait, point) for trait, count in counts.items()
                for point in self.catalog.trait_breakpoints.get(trait, ()) if count >= point}

    def tier_coverage(self, board):
        """Count distinct recipients per active tier. K/DA stars unlock a
        tier, but a two-star member still only receives it once."""
        active = Counter(t for t,_ in self.active_tiers(board))
        members = trait_counts((u.name for u in board), self.catalog)
        return sum(members[t]*k for t,k in active.items())

    def lineup_finish(self, before, after):
        names = {u.name for u in before}
        trial = {u.name for u in after}
        return any(goal <= trial and not goal <= names for goal in self.five.lineup_goals)

    def safe_lineup_trade(self, before, after, gain):
        # Do not replace combat strength with a template score. Only break a
        # near tie when a new tier opens without reducing total coverage.
        return (self._last_state and (self._last_state.hp or 0) >= 45
                and gain >= -1.5 and self.lineup_finish(before,after)
                and gain >= -.02*objective_combat_power(before,self.catalog)
                and bool(self.active_tiers(after)-self.active_tiers(before))
                and self.tier_coverage(after) >= self.tier_coverage(before))

    def equipped_swap_floor(self, reserve, field, *, live=False, board=None):
        """Price the swap with the items staying on the outgoing champion."""
        coach = self.five
        if (not coach or not coach.learning or not coach.primary or field.component
                or field.items not in (1,2,3) or len(field.item_names) != field.items
                or field.name in coach.primary["core"] or field.star >= 3
                or reserve.star_source == "unknown" or field.star_source == "unknown"):
            return None
        if live and (not field.verified_live_star or not reserve.verified_live_star
                     or field.verified_completed_slots != field.items):
            return None
        if (coach.lineup_goals and field.items==1 and reserve.star>=field.star and self._last_state):
            current = self._last_state.board if board is None else board
            incoming = replace(reserve,slot_key=field.slot_key) if live else reserve
            trial = tuple(incoming if u is field else u for u in current)
            if self.lineup_finish(current,trial):
                delta = objective_combat_power(trial,self.catalog)-objective_combat_power(current,self.catalog)
                if delta >= .5:
                    return .5
                if self.safe_lineup_trade(current,trial,delta):
                    return max(-1.5, -.02*objective_combat_power(current,self.catalog))
        # Only the last missing star may temporarily bench a one-item
        # transition unit. The holder keeps its gear throughout the swap.
        if (coach.primary["name"]=="葛汎" and coach.finish_margin>3.
                and field.items==1 and field.star==1 and self._last_state
                and reserve.name in coach.unlock_finishers):
            current = self._last_state.board if board is None else board
            if any(spec[2] and field.name not in spec[0] and
                   coach.measure(current,spec)<spec[1]<=coach.measure((*current,reserve),spec)
                   for spec in coach.unlock_goals):
                return -coach.finish_margin
        if (self._last_state and self._last_state.level >= max(8,coach.primary["target"])
                and reserve.name in coach.primary["core"] and reserve.star >= field.star):
            return (.5,2.,3.)[field.items-1]
        if field.star == 1 and reserve.star >= 2 and field.items == 1:
            return 2.
        return None

    def transition_score(self, before, after, incoming, outgoing, gain, duplicate):
        """Share the same trait check between shop previews and real swaps."""
        score = self.five.swap_score(incoming, outgoing, gain, duplicate)
        if self.five.learning and self.five.primary:
            cores = set(self.five.primary["core"])
            deployed = cores.intersection(u.name for u in before)
            if self.five.smeech_goal:
                goal = self.five.smeech_goal
                old = self.five.smeech_count(before)
                new = self.five.smeech_count(after)
                if old>=goal>new and gain<=2.:
                    return None
                if old<goal<=new and outgoing not in cores:
                    margin = min(5.,.035*objective_combat_power(before,self.catalog))
                    if gain>=-margin:
                        return max(score or 0.,gain+margin+2.)
            targeted = self.five.primary["name"] in ("葛汎","迅捷凱爾")
            if (targeted and not self.five.panic and any(outgoing in spec[0] and
                    self.five.measure(after,spec)<spec[1]<=self.five.measure(before,spec)
                    for spec in self.five.pending_goals)):
                return None
            if (targeted and self.five.graves_progress and self.five.primary["name"]=="葛汎"
                    and gain <= 1.5 and self.five.reachable_goals):
                # A and B can each be a helper. Do not swap them back and
                # forth for two independent bonuses. Prefer a real finish,
                # then the smaller gap on a gate that can be reached now.
                def remaining(units):
                    return sorted(max(0,s[1]-self.five.measure(units,s))
                                  for s in self.five.reachable_goals)
                if remaining(after)>remaining(before) and not self.five.completes(before,after):
                    return None
            if (targeted and self.five.unlock_margin > 1.5 and gain <= self.five.unlock_margin and incoming not in cores
                    and any(outgoing in spec[0] and self.five.measure(after,spec)<self.five.measure(before,spec)
                            for spec in self.five.reachable_goals)):
                return None
            gate = self.five.gate_swap(before,after,incoming,outgoing,gain)
            if gate is not None:
                score = max(score or 0.,gate)
            if (not self.five.panic and (deployed==cores or (targeted and len(deployed)>=2)) and not duplicate
                    and outgoing in cores and incoming not in cores and gain <= 1.5):
                return None
            if outgoing not in cores and incoming in cores - deployed and deployed and gain >= 0.:
                score = max(score or 0., gain + 2.)
            if self.five.lineup_goals and not duplicate:
                for goal in self.five.lineup_goals:
                    if incoming in goal and outgoing not in goal and outgoing not in cores:
                        if self.lineup_finish(before,after) and (gain>=0 or self.safe_lineup_trade(before,after,gain)):
                            score = max(score or 0.,gain+2.5)
                        elif (gain>=0 and len(goal.difference(u.name for u in after))<=2
                              and self.tier_coverage(after)>self.tier_coverage(before)):
                            score = max(score or 0.,gain+1.)
                    elif (not self.five.panic and gain<=1.5 and outgoing in goal and incoming not in goal
                          and goal.issubset(u.name for u in before)
                          and not self.lineup_finish(before,after)):
                        return None
            # Distinct progress matters before the final unlock. Count the
            # outgoing unit too, so swapping two helpers earns no credit.
            if outgoing not in cores and gain >= 0. and any(
                    self.five.measure(before, spec) < min(spec[1], self.five.measure(after, spec))
                    for spec in self.five.unlock_goals):
                score = max(score or 0., gain + .75)
        if (self.five.learning and outgoing not in self.five.primary["core"]
                and gain >= (0 if self.five.panic else -1.5)
                and (self.five.completes(before,after) or self.five.last_core(before,incoming))):
            return max(score or 0.,gain+3.)
        if score is None and 0 < gain < .5 and not duplicate:
            # Combat power already includes traits. Only relax the drag threshold
            # when a real tier activates without sacrificing another tier or a core.
            if (outgoing not in self.five.primary["core"]
                    and self.active_tiers(before) < self.active_tiers(after)):
                return gain
        return score

    def lineup_pair_scores(self, board, bench, *, live=False):
        """Reorder safe first swaps by a realizable second tier activation.
        Only the first move is submitted. Re-read both rosters for the next."""
        if (not self.five or not self.five.lineup_goals or self.five.panic or len(bench)<2
                or self.five.pending_goals or self.five.reachable_goals):
            return {}
        goal = self.five.lineup_goals[0]
        missing = goal.difference(u.name for u in board)
        if not 2 <= len(missing) <= 4 or len(missing.intersection(u.name for u in bench))<2:
            return {}
        def eligible(u):
            return (u.name and u.star_source!="unknown" and unit_slots(u,self.catalog)==1
                    and (not live or u.verified_live_star))
        reserves = [(k,u) for k,u in enumerate(bench) if u.name in missing and eligible(u)]
        outgoing = [(j,u) for j,u in enumerate(board) if u.name not in goal and eligible(u)
                    and not (u.items or u.item_names or u.component) and u.star<3]
        if len(reserves)<2 or len(outgoing)<2:
            return {}
        def swap(units,j,u):
            result = list(units)
            result[j] = replace(u,slot_key=units[j].slot_key) if live else u
            return result
        base = objective_combat_power(board,self.catalog)
        coverage = self.tier_coverage(board)
        scores = {}
        for k,a in reserves:
            for j,b in outgoing:
                mid = swap(board,j,a)
                power = objective_combat_power(mid,self.catalog)
                if power < base:
                    continue
                for _,c in reserves:
                    if a.name==c.name:
                        continue
                    for i,d in outgoing:
                        if i==j:
                            continue
                        end = swap(mid,i,c)
                        delta = objective_combat_power(end,self.catalog)-power
                        if (delta<.5 or self.tier_coverage(end)<=coverage
                                or not self.active_tiers(end)-self.active_tiers(mid)
                                or self.transition_score(mid,end,c.name,d.name,delta,False) is None):
                            continue
                        scores[k,j] = max(scores.get((k,j),0.), power-base + .7*delta)
        return scores

    def _gear_guide(self):
        """Load the guide lazily for offline board search only."""
        if self._joint_guide is None:
            from tft_strategy import Guide
            self._joint_guide = Guide()
        if self.five and self.five.primary:
            self._joint_guide.choose(self.five.primary["name"])
        return self._joint_guide

    def _rehomed_swap(self, board, index, incoming, *, live=False):
        """Apply one swap and safely rehome verified gear from the outgoing unit.

        A simulated swap is rejected when a component or an unlabelled item
        would be stranded. Completed items may move to a compatible holder.
        """
        outgoing = board[index]
        if incoming.item_names or incoming.component:
            return
        if outgoing.component:
            return
        item_names = tuple(outgoing.item_names)
        if outgoing.items and len(item_names) != outgoing.items:
            return
        result = list(board)
        result[index] = replace(incoming, slot_key=outgoing.slot_key) if live else incoming
        if not item_names:
            return result
        guide = self._gear_guide()
        # Keep role and guide data in one place. Assign the most constrained
        # items first and never overfill a destination.
        assignments = [[] for _ in result]
        for item in sorted(item_names, key=lambda x: sum(guide.holder_fit(x, u.name) > 0 for u in result)):
            choices = []
            for i, unit in enumerate(result):
                # The caller maps the incoming unit back to its original
                # reserve slot. Keep that identity stable. A later live
                # equipment pass can still give the item after the swap.
                if i == index:
                    continue
                if len(assignments[i]) + len(unit.item_names) >= 3:
                    continue
                fit = guide.holder_fit(item, unit.name)
                if fit:
                    core = bool(self.five and self.five.primary and unit.name in self.five.primary["core"])
                    choices.append((fit, core, -len(assignments[i]), i))
            if not choices:
                return
            assignments[max(choices)[-1]].append(item)
        for i, unit in enumerate(result):
            if assignments[i]:
                old = tuple(unit.item_names)
                result[i] = replace(unit, item_names=old + tuple(assignments[i]),
                                    items=len(old) + len(assignments[i]), gear_source="simulated")
        return result

    def _joint_swap_candidates(self, board, bench, *, live=False):
        """Return the best one or two safe swaps with a shared final board."""
        if not self.five or not board or not bench or self.five.panic:
            return None
        base_power = objective_combat_power(board, self.catalog)
        best = None
        for k, reserve in enumerate(bench):
            if (not reserve.name or reserve.star_source == "unknown" or reserve.items
                    or unit_slots(reserve, self.catalog) != 1):
                continue
            for j, field in enumerate(board):
                if unit_slots(field, self.catalog) != 1 or field.star >= 3:
                    continue
                trial = self._rehomed_swap(board, j, reserve, live=live)
                if trial is None:
                    continue
                gain = objective_combat_power(trial, self.catalog) - base_power
                transition = self.transition_score(board, trial, reserve.name, field.name, gain,
                                                   reserve.name in {u.name for i,u in enumerate(board) if i != j})
                if transition is None:
                    continue
                score = transition + .45 * self.tier_coverage(trial) + .25 * len(self.active_tiers(trial))
                candidate = (score, trial, list(bench[:k]) + [field] + list(bench[k+1:]),
                             [(k, j, reserve.name, field.name, round(gain, 2))])
                # A second compatible swap is evaluated on the resulting board,
                # so two new members can activate one tier together.
                for k2, reserve2 in enumerate(candidate[2]):
                    if (not reserve2.name or reserve2.items or reserve2.star_source == "unknown"
                            or reserve2.name == reserve.name or unit_slots(reserve2, self.catalog) != 1):
                        continue
                    for j2, field2 in enumerate(trial):
                        if field2.name == reserve.name or field2.star >= 3 or unit_slots(field2, self.catalog) != 1:
                            continue
                        trial2 = self._rehomed_swap(trial, j2, reserve2, live=live)
                        if trial2 is None:
                            continue
                        gain2 = objective_combat_power(trial2, self.catalog) - objective_combat_power(trial, self.catalog)
                        trans2 = self.transition_score(trial, trial2, reserve2.name, field2.name, gain2, False)
                        if trans2 is None:
                            continue
                        if self.active_tiers(trial2) <= self.active_tiers(trial):
                            continue
                        score2 = score + trans2 + .45 * self.tier_coverage(trial2)
                        if score2 > candidate[0]:
                            candidate = (score2, trial2,
                                        candidate[2][:k2] + [field2] + candidate[2][k2+1:]
                                        if k2 < len(candidate[2]) else candidate[2],
                                        candidate[3] + [(k2, j2, reserve2.name, field2.name, round(gain2, 2))])
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best and best[0] > 0:
            # Keep the operational result identity-stable. The scored board
            # may contain simulated equipment moves, while the executor must
            # still find each incoming champion in its original reserve slot.
            out_board, out_bench = list(board), list(bench)
            for k, j, _, _ , _ in best[3]:
                if not (0 <= k < len(out_bench) and 0 <= j < len(out_board)):
                    return
                out_board[j], out_bench[k] = out_bench[k], out_board[j]
            # Never return a synthetic or displaced unit to the executor.
            # If the bounded swap trace cannot map one-to-one to the original
            # board and reserve objects, keep the existing safe fill result.
            if any(u != board[i] and u not in bench for i, u in enumerate(out_board)):
                return
            return best[0], tuple(out_board), tuple(out_bench), best[3]

    def _joint_search_ready(self, state):
        """Enable the wider search only for a late, evidence-backed pair."""
        if not (self.power_search and self.five and state.level >= 8
                and parse_stage(state.stage)[0] >= 5 and self.five.lineup_goals):
            return False
        goal = self.five.lineup_goals[0]
        missing = goal.difference(u.name for u in state.board)
        return (2 <= len(missing) <= 4
                and len(missing.intersection(u.name for u in state.bench)) >= 2)

    def _simulate_best_board_fill(self, board: tuple[UnitState, ...], bench: tuple[UnitState, ...],
                                  level: int, *, allow_swap: bool = True, plan_pair: bool = False):
        """在推演分支內部模擬買牌或升等後的最佳自動上陣／強換弱結果（推演第 2~3 步）。"""
        cat = self.catalog
        sim_b = list(board)
        sim_bn = list(bench)
        used_slots = sum(unit_slots(u, cat) for u in sim_b)
        b_names = {(cat.resolve(u.name) or u.name) for u in sim_b if u.name}

        # Step A: 補滿空人口（優先不重複高戰力/羈絆棋）
        while used_slots < level and sim_bn and len(sim_b) < MAX_BOARD:
            best_k = None
            best_gain = -1e9
            cur_p = objective_combat_power(sim_b, cat)
            unique_available = self.power_search and any(
                u.name and (cat.resolve(u.name) or u.name) not in b_names
                and used_slots + unit_slots(u, cat) <= level for u in sim_bn)
            for k, u in enumerate(sim_bn):
                sl = unit_slots(u, cat)
                if used_slots + sl > level:
                    continue
                rn = (cat.resolve(u.name) or u.name) if u.name else None
                if unique_available and (not rn or rn in b_names):
                    continue
                dup_pen = -4.0 if (rn and rn in b_names and u.star <= 1) else 0.0
                rw, _ = self.unit_route_weight(rn)
                cand_p = objective_combat_power(sim_b + [u], cat) - cur_p + (1. if self.five else 2.5)*rw + dup_pen
                if self.five and self.five.learning:
                    cand_p += self.five.bonus.get(rn,0.)
                    if self.five.smeech_finish(sim_b,(*sim_b,u)):
                        cand_p += min(5.,.035*cur_p)
                    if self.five.completes(sim_b,(*sim_b,u)) or self.five.last_core(sim_b,rn):
                        cand_p += 3.
                if cand_p > best_gain:
                    best_gain = cand_p
                    best_k = k
            if best_k is None:
                break
            chosen = sim_bn.pop(best_k)
            sim_b.append(chosen)
            used_slots += unit_slots(chosen, cat)
            if chosen.name:
                b_names.add(cat.resolve(chosen.name) or chosen.name)

        # Step B: 若備戰有明顯更強的 2★/高費核心可替換場上無裝 1★ 弱棋
        if allow_swap and sim_b and sim_bn:
            cur_p = objective_combat_power(sim_b, cat)
            pairs = self.lineup_pair_scores(sim_b,sim_bn) if plan_pair else {}
            best_pair = None
            best_delta = -math.inf if self.power_search else 1.25
            for k, bu in enumerate(sim_bn):
                if unit_slots(bu, cat) != 1 or not bu.name:
                    continue
                rbn = cat.resolve(bu.name) or bu.name
                rw_in, _ = self.unit_route_weight(rbn)
                for j, fu in enumerate(sim_b):
                    if unit_slots(fu,cat)!=1:
                        continue
                    floor = self.equipped_swap_floor(bu,fu,board=sim_b) if fu.items else None
                    if fu.items and floor is None:
                        continue
                    rfn = (cat.resolve(fu.name) or fu.name) if fu.name else None
                    if rbn == rfn or (self.power_search and not rfn):
                        continue
                    others = {(cat.resolve(x.name) or x.name) for idx_x, x in enumerate(sim_b) if idx_x != j and x.name}
                    if (bu.star <= 1 or self.power_search) and rbn in others:
                        continue
                    rw_out, _ = self.unit_route_weight(rfn)
                    trial_b = sim_b[:j] + [bu] + sim_b[j + 1:]
                    raw = objective_combat_power(trial_b, cat) - cur_p
                    if fu.items and raw<floor:
                        continue
                    gain = raw + 2.2 * (rw_in - rw_out)
                    if self.five:
                        gain = self.transition_score(sim_b, trial_b, rbn, rfn, raw, rfn in others)
                        if (k,j) in pairs:
                            gain = max(gain or 0.,pairs[k,j])
                        if gain is None:
                            continue
                    elif self.power_search:
                        duplicate = rfn in others
                        if not self.swap_worthwhile(gain, duplicate):
                            continue
                        gain += 0.75 if duplicate else 0.
                    if gain > best_delta:
                        best_delta = gain
                        best_pair = (k, j)
            if best_pair is not None:
                k, j = best_pair
                sim_b[j], sim_bn[k] = sim_bn[k], sim_b[j]

            joint = self._joint_swap_candidates(tuple(sim_b), tuple(sim_bn)) if plan_pair else None
            if joint is not None and len(joint[3]) >= 2:
                current_power = objective_combat_power(sim_b, cat)
                joint_power = objective_combat_power(joint[1], cat)
                current_tiers = self.active_tiers(sim_b)
                joint_tiers = self.active_tiers(joint[1])
                current_core = ({u.name for u in sim_b}
                                & set(self.five.primary["core"])) if self.five and self.five.primary else set()
                joint_core = ({u.name for u in joint[1]}
                              & set(self.five.primary["core"])) if self.five and self.five.primary else set()
                if (joint_power >= current_power - .01 and current_core <= joint_core
                        and joint_tiers > current_tiers):
                    candidate_board = list(joint[1])
                    if all(u == board[i] or u in bench for i, u in enumerate(candidate_board)):
                        sim_b = candidate_board
                        sim_bn = list(joint[2])

        return tuple(sim_b), tuple(sim_bn)

    def _score_lookahead_state(
        self,
        board: tuple[UnitState, ...],
        bench: tuple[UnitState, ...],
        gold: int,
        level: int,
        xp: int,
        stage: str,
        urgency: float,
    ) -> float:
        """評估 2~3 步推演終端盤面之綜合效用（即時戰力 + 對子/路線潛力 + 動態利息效用 + 等級節奏）。"""
        cat = self.catalog
        combat_p = objective_combat_power(board, cat)

        # 對子與路線成型潛力
        s1_cnt: Counter[str] = Counter()
        s2_cnt: Counter[str] = Counter()
        route_pot = 0.0
        for loc_w, units in ((1.0, board), (0.62, bench)):
            for u in units:
                if not u.name:
                    continue
                rn = cat.resolve(u.name) or u.name
                if u.star == 1:
                    s1_cnt[rn] += 1
                elif u.star == 2:
                    s2_cnt[rn] += 1
                rw, is_core = self.unit_route_weight(rn)
                route_pot += loc_w * (2.6 * rw + (1.1 if is_core else 0.0)) * (1.7 if u.star >= 2 else 1.0)

        pair_pot = 0.0
        for name, c in s1_cnt.items():
            if c >= 2:
                info = cat.get(name)
                cost = info.cost if info else 1
                rw, _ = self.unit_route_weight(name)
                pair_pot += (2.4 + 0.9 * cost) * (1.0 + 0.6 * rw)
        for name, c in s2_cnt.items():
            if c >= 2:
                info = cat.get(name)
                cost = info.cost if info else 1
                pair_pot += 3.5 + 1.2 * cost

        # 動態利息與金幣效用：urgency 越高，死守 50 金利息權重越低（直接歸零破息）
        safe_g = max(0, int(gold))
        capped = min(50, safe_g)
        excess = max(0, safe_g - 50)
        econ_weight = max(0.08, 1.0 - 0.92 * urgency)
        interest_brackets = capped // 10
        econ_val = econ_weight * (1.85 * interest_brackets + 0.16 * capped) + 0.03 * excess

        # 標準營運等級節奏與 XP 進度
        ideal_lv = target_tempo_level(stage)
        lv_gap = level - ideal_lv
        tempo_val = 2.8 * min(0, lv_gap) + 1.4 * max(0, lv_gap)
        xp_need = cat.xp_needed(level) if level < MAX_LEVEL else 0
        xp_prog = (0.9 * (xp / float(xp_need))) if xp_need > 0 else 0.0

        # 備戰席滿席擁擠微懲罰
        congestion = 1.6 if len(bench) >= MAX_BENCH else (0.6 if len(bench) == MAX_BENCH - 1 else 0.0)

        combat_mult = 1.05 + 1.45 * urgency
        if self.power_search:
            # A speculative pair should not outweigh a playable early upgrade.
            # A small board loses a larger fraction of its power per weak slot.
            combat_mult += 1.4 / max(1, level)
            pair_pot *= 0.45
            if self.five:
                # Owned composition affinity is a tie-breaker, not free board power.
                route_pot *= .28
                if self.five.learning:
                    on={u.name for u in board}
                    reserves={u.name for u in bench}-on
                    route_pot+=sum(self.five.bonus.get(n,0.) for n in on)
                    route_pot+=.48*sum(self.five.bonus.get(n,0.) for n in reserves)
            if len(bench) >= MAX_BENCH:
                congestion += 1.5
        return (
            combat_mult * combat_p
            + pair_pot
            + route_pot
            + econ_val
            + tempo_val
            + xp_prog
            - congestion
        )

    def shop_price(self, info):
        tracker = self.shop_tracker
        return tracker.prices.get(info.name,info.cost) if tracker is not None else info.cost

    def shop_odds(self, state):
        """Approximate one draw from each tier's eligible remaining copies.
        Live OCR evidence only expands predicted eligibility. Never use this
        forecast to veto a visible offer or assume an unverified forced slot.
        """
        from tft_sim_trainer import _owned_counter
        owned = _owned_counter(state.board,state.bench)
        tracker = self.shop_tracker
        possible = set(owned) | set(state.shop)
        weights = {}
        for cost, chance in enumerate(self.catalog.odds_for(state.level),1):
            if chance <= 0:
                continue
            size = self.catalog.pool_sizes[cost]
            pool = {}
            for c in self.catalog.by_cost.get(cost,()):
                if (tracker is not None and c.name not in possible and not tracker.allowed(c.name)
                        and tracker.lookup.get(c.name) not in tracker.observed):
                    continue
                left = size-owned[c.name]
                if left>0:
                    pool[c.name] = left
            total = sum(pool.values())
            for name,count in pool.items():
                weights[name] = chance*count/total
        return weights

    def _off_route_pair(self, name, state, board, bench, base_power, deployment_cap=None):
        """Test the actual third copy. Unknown identities are not evidence of a dead pair."""
        if (not self.five or self.five.reserve_role(name, state.level)
                or not board or any(not u.name or u.name == name for u in board)):
            return False
        pair = [u for u in bench if u.name == name]
        if len(pair) != 2 or any(u.items or u.item_names or u.component or u.star != 1
                                 or u.star_source == "unknown" for u in pair):
            return False
        merged = simulate_add_unit(board, bench, UnitState(name=name), state.max_bench)
        if not merged or not merged[2]:
            return False
        field, _ = self._simulate_best_board_fill(*merged[:2], deployment_cap or state.level, allow_swap=True)
        return objective_combat_power(field, self.catalog) <= base_power

    def _stalled_pair(self, state, values, legal_mask, base_power, deployment_cap=None):
        """Only break an off-board pair if even its next star cannot improve the field."""
        for v in sorted(values, key=lambda x: x.score):
            if (not v.name or v.items or v.star != 1 or not v.is_pair or v.is_route_core
                    or v.route_weight >= .26 or not legal_mask[A_SELL_BENCH + v.index]
                    or any(u.name == v.name for u in state.board)
                    or (self.five and self.five.need(v.name))):
                continue
            if self.five:
                if self._off_route_pair(v.name, state, state.board, state.bench, base_power, deployment_cap):
                    return v
                continue
            pair = [u for u in state.bench if u.name == v.name]
            if len(pair) != 2 or any(u.items or u.star != 1 for u in pair):
                continue
            merged = simulate_add_unit(state.board, state.bench, UnitState(name=v.name), state.max_bench)
            if merged and merged[2]:
                field, _ = self._simulate_best_board_fill(*merged[:2], deployment_cap or state.level, allow_swap=True)
                if objective_combat_power(field, self.catalog) <= base_power:
                    return v
        return None

    def _upgrade_options(self, state, odds, spare):
        """Expected field improvement from the second and third copy, with a bounded search."""
        if len(state.bench) >= state.max_bench:
            return {}
        options = {}
        base = objective_combat_power(state.board, self.catalog)
        owned = [u.name for u in state.board + state.bench if u.star == 1]
        for i, u in enumerate(state.board):
            p = odds.get(u.name, 0.)
            if not p or u.star != 1 or owned.count(u.name) != 1:
                continue
            left = spare - 2 * self.shop_price(self.catalog.get(u.name))
            draws = min(3, int(left // 2)) * 5
            if draws <= 0:
                continue
            upgraded = state.board[:i] + (replace(u, star=2),) + state.board[i+1:]
            gain = objective_combat_power(upgraded, self.catalog) - base
            if gain > 0:
                options[u.name] = gain * (1 - (1 - p)**draws)
        return options

    def _roll_power_gain(self, state, board, bench, gold_after_roll, urgency, *, allow_swap=True, odds=None,
                         deployment_cap=None):
        """Expected best *affordable* board improvement in five independent shop slots.

        Use the same combat and economic utility as BUY. Zero is the option
        to pass. The roll itself is already charged by the parent branch.
        """
        cat = self.catalog
        initial = objective_combat_power(board, cat)
        def score(b, bn, g):
            return self._score_lookahead_state(b, bn, g, state.level, state.xp, state.stage, urgency)
        base = score(board, bench, gold_after_roll)
        outcomes = []
        if odds is None:
            odds = self.shop_odds(state)
        for name, probability in odds.items():
            champ = cat.get(name)
            cost = self.shop_price(champ)
            if cost <= gold_after_roll:
                # Start on the same observed board as the visible BUY branch.
                # Starting after the baseline's simulated swap would grant a second free swap.
                merged = simulate_add_unit(state.board, state.bench, UnitState(name=champ.name), state.max_bench)
                if merged is None:
                    continue
                b, bn, _ = merged
                b, bn = self._simulate_best_board_fill(b, bn, deployment_cap or state.level, allow_swap=allow_swap)
                if objective_combat_power(b, cat) <= initial:
                    continue
                gain = score(b, bn, gold_after_roll - cost) - base
                if gain > 0:
                    outcomes.append((gain, probability))
        # Probability that no higher-valued slot occurs, minus probability
        # that neither a higher nor this outcome occurs.
        remaining, ev = 1., 0.
        for gain, probability in sorted(outcomes, reverse=True):
            after = max(0., remaining - probability)
            ev += gain * (remaining**5 - after**5)
            remaining = after
        self.last_roll_chance = 1.-remaining**5
        return ev

    @staticmethod
    def _roll_risk(log_probs, prior_weight, chance):
        """Price a miss when PPO prefers waiting. Recover the relative gap
        hidden by independently clipped priors, bounded by the same cap.
        This only applies to discretionary rolls without a committed route.
        """
        gap = float(log_probs[A_END]-log_probs[A_REROLL])
        return prior_weight * (1.-chance) * min(4.,max(0.,gap))

    def _roll_ev_lookahead(self, state: GameState, gold_after_roll: int, urgency: float) -> float:
        """推演按一次 D_REROLL (-2金) 後下一步買到對子升 2★ 或主線核心的期望盤面增益。"""
        if gold_after_roll < 1:
            return -5.0
        cat = self.catalog
        odds = cat.odds_for(state.level)
        s1_cnt: Counter[str] = Counter()
        owned_names: set[str] = set()
        for u in state.board + state.bench:
            if u.name:
                rn = cat.resolve(u.name) or u.name
                owned_names.add(rn)
                if u.star == 1:
                    s1_cnt[rn] += 1

        c_targets, f_targets = self.dynamic_target_sets()
        wanted = set(c_targets) | set(f_targets) | {n for n, c in s1_cnt.items() if c >= 1}
        if not wanted and not self.autonomous:
            return 0.5 * urgency

        ev_hit = 0.0
        for cost in range(1, 6):
            p_tier = odds[cost - 1]
            if p_tier <= 0.0 or gold_after_roll < cost:
                continue
            tier_pool = cat.by_cost.get(cost, ())
            if not tier_pool:
                continue
            tier_hits = 0.0
            for ch in tier_pool:
                is_merge = s1_cnt[ch.name] >= 2
                is_pair = s1_cnt[ch.name] == 1
                rw, is_core = self.unit_route_weight(ch.name)
                if is_merge:
                    tier_hits += (7.5 + 2.2 * cost) * (1.0 + 0.8 * urgency)
                elif is_core and ch.name not in owned_names:
                    tier_hits += (4.2 + 1.1 * cost) * (1.0 + 0.5 * urgency)
                elif is_pair and (rw >= 0.2 or self.autonomous or state.level <= 6):
                    tier_hits += 2.6 + 0.6 * cost
                elif rw >= 0.35 and len(state.bench) < MAX_BENCH - 1:
                    tier_hits += 1.4
            p_single = p_tier / float(len(tier_pool))
            # 5 格商店期望命中增益
            ev_hit += min(18.0, 4.4 * p_single * tier_hits)

        # 未二星主力比例越高、urgency 越高，D 牌搜二星鎖血價值越大
        unupgraded_board = sum(1 for u in state.board if u.star <= 1)
        stabilize_drive = (0.85 * unupgraded_board + 2.8) * urgency if state.level >= 6 else 0.6 * urgency
        return ev_hit + stabilize_drive

    def deliberate_economy(
        self,
        state: GameState,
        used: Sequence[str],
        legal_mask: np.ndarray,
        *,
        component_ids: Sequence[int] = (),
        blocked_orb: bool = False,
        shop_after_sale: Optional[set[int]] = None,
        deployment_cap: Optional[int] = None,
    ) -> tuple[PlanRecommendation, list[float]]:
        """執行 2~3 步前瞻 Beam Search + 神經元直覺，回傳最佳經濟動作與 神經活性。"""
        self.update_comp_routes(state, component_ids=component_ids)
        reserve_floor, budget_tag = self.compute_budget_reserve(state)
        urgency = self.memory.urgency
        log_probs, v_ppo, activity_vec = self._ppo_priors(state, used, legal_mask)

        gold = max(0, int(state.gold or 0))
        cat = self.catalog
        allow_swap = not self.power_search or used.count("SWAP") < 2
        # Solo Leveling limits deployment, not shop odds, XP or the observed level.
        field_limit = deployment_cap or state.level
        def fill(board, bench, level):
            return self._simulate_best_board_fill(
                board, bench, deployment_cap or level, allow_swap=allow_swap,
                plan_pair=self._joint_search_ready(state))

        if self.power_search:
            # Apply execution exclusions BEFORE shortlisting. Otherwise a few
            # protected cards can hide the only legal low-value reserve.
            _, values = self.valuate_units(state)
            clearance = [v for v in values if v.replaceable_junk and legal_mask[A_SELL_BENCH + v.index]]
            if (self.five and self.five.early_holds and self.route_purchases
                    and not blocked_orb and len(state.bench)<state.max_bench):
                clearance = [v for v in clearance if v.name not in self.five.early_holds]
            if self.five and self.five.mid_holds and self.route_purchases:
                # Preserve the last copy, but never strand a blocked orb or
                # make a full bench impossible to clear.
                disposable = [v for v in clearance if v.name not in self.five.mid_holds
                              or any(u.name==v.name for u in state.board)]
                if disposable or (not blocked_orb and len(state.bench)<state.max_bench):
                    clearance = disposable
            # A duplicate of an unlock helper adds no distinct trait. Keep
            # one copy and only compare the spare when the route is unproven.
            if (self.five and self.five.primary and not self.five.committed
                    and state.level >= 9 and parse_stage(state.stage)[0] >= 5
                    and len(state.bench) >= state.max_bench):
                spare = self.five.spare_helper(state)
                if spare:
                    candidate = next((v for v in values if v.name==spare
                                      and legal_mask[A_SELL_BENCH + v.index]),None)
                    if candidate:
                        clearance.append(replace(candidate,replaceable_junk=True))
        else:
            clearance = self.get_clearance_queue(state)
        clearance_map = {v.index: v for v in clearance}
        # Record only branches already evaluated. Never replay inference for diagnostics.
        self.economy_trace = f"保留金={reserve_floor} 急迫度={urgency:.2f} 清倉名單={len(clearance)}"
        for v in clearance:
            if v.is_pair and self.power_search:
                self.economy_trace += f" 主力尚未解鎖，{v.name}只需一張，重複候補格{v.index}可評估騰位"
        if self.five:
            self.economy_trace += f" 五選一=[{self.five.summary}] {self.format_routes_brief()}"
            if state.bench:
                reasons = []
                for v in values:
                    role = self.five.reserve_role(v.name, state.level)
                    reason = ("待辨識" if not v.name else "持裝" if v.items else "高星" if v.star >= 2
                              else role or ("對子" if v.is_pair else "可評估出售" if v.replaceable_junk else "過渡"))
                    reasons.append(f"{v.index}.{v.name or '?'}={reason}")
                self.economy_trace += " 留牌初判=[" + ",".join(reasons) + "]"
        roll_trace = "未開放"
        sell_skips = []

        # 特殊情況：晶球滿席受阻，立刻由統一價值佇列賣出最低分牌騰位
        if not self.power_search and blocked_orb and len(state.bench) >= state.max_bench:
            _, all_bench_vals = self.valuate_units(state)
            legal_sells = [v for v in all_bench_vals if legal_mask[A_SELL_BENCH + v.index]]
            if legal_sells:
                worst = min(legal_sells, key=lambda v: v.score)
                reason = f"晶球滿席騰位: 賣最低價值 {worst.name}(val={worst.score:.1f})"
                self.economy_trace += " 滿席晶球優先"
                self.memory.last_reason = reason
                return (
                    PlanRecommendation(
                        act_code="SELL",
                        ppo_action=A_SELL_BENCH + worst.index,
                        beam_score=0.0,
                        expected_power=objective_combat_power(state.board, cat),
                        expected_gold=gold + sell_value(worst.cost, worst.star),
                        sell_bench_idx=worst.index,
                        reason=reason,
                    ),
                    activity_vec,
                )

        # 基準分支 0：WAIT（結束本拍保留利息，模擬場上最佳整隊後戰力；高急迫度時降低保守先驗權重）
        sim_b0, sim_bn0 = fill(state.board, state.bench, state.level)
        base_score = self._score_lookahead_state(
            sim_b0, sim_bn0, gold, state.level, state.xp, state.stage, urgency
        )
        base_power = objective_combat_power(sim_b0, cat)
        ppo_prior_w = (0.20 if self.power_search else 0.42) * (1.0 - 0.50 * urgency)
        def slots(units):
            return sum(unit_slots(u, cat) for u in units)

        filled_slots = slots(sim_b0)
        # Late shops can improve a field before level ten. Only price reachable
        # upgrades, with room to pay for copies above the interest/route reserve.
        late = self.power_search and state.level >= 8 and parse_stage(state.stage)[0] >= 5
        bank = max(50, reserve_floor)
        surplus = (min(1., max(0., (gold - bank) / 50.))
                   if self.power_search and (state.level == MAX_LEVEL or late) and filled_slots >= state.level else 0.)
        stalled = None
        options = (self._upgrade_options(state, self.shop_odds(state), gold - bank - 2)
                   if surplus and legal_mask[A_REROLL] else {})
        # After both swaps the last missing core still has value next round.
        # Only break a pair when even its completed upgrade cannot play.
        third = None
        if (late and self.five and self.five.learning and self.route_purchases
                and not blocked_orb and not self.five.panic and len(state.bench)>=state.max_bench-1):
            third=next((n for i,n in enumerate(state.shop) if n and not self.five.copies[n]
                        and self.five.last_core(state.board,n) and gold-self.shop_price(cat.get(n))>=bank
                        and (legal_mask[A_BUY+i] or (len(state.bench)==state.max_bench
                             and (shop_after_sale is None or i in shop_after_sale)))),None)
        spare = next((v for v in sorted(clearance,key=lambda v:v.score)
                      if v.name not in state.shop and not self.five.reserve_role(v.name,state.level)
                      and not state.bench[v.index].component and not state.bench[v.index].item_names
                      and state.bench[v.index].star_source!="unknown"),None) if third else None
        if ((surplus or self.five) and (allow_swap or third) and not blocked_orb
                and len(state.bench) >= state.max_bench-int(bool(third))
                and (not third or not spare)
                and (not clearance_map or self.five)
                and any(legal_mask[A_SELL_BENCH:A_SELL_BENCH + len(state.bench)])):
            stalled = self._stalled_pair(state, values, legal_mask, base_power, deployment_cap)
            if stalled:
                clearance_map[stalled.index] = stalled
                self.economy_trace += f" 候補對子合星仍無提升={stalled.name}"
        open_slot = self.power_search and filled_slots < field_limit
        last_slot_pairs = set()
        fills = []
        distinct_fills = []
        upgrades = set()
        instant_merges = set()
        immediate_buys = set()
        formation_buys = set()
        final_core_buys = set()
        anchor_buys = set()
        disposable = spare or stalled
        make_room_for = (disposable.index,third) if third and disposable and disposable.name not in state.shop else None
        if (self.power_search and self.five and self.route_purchases and self.five.committed
                and not self.five.panic and not blocked_orb and len(self.five.lineup_gaps)==1
                and len(state.bench)==state.max_bench-1 and state.level>=8):
            # Keep the last slot free. An isolated fourth copy of a fielded
            # two-star flex unit is not a pair and cannot improve the field.
            missing, = self.five.lineup_gaps
            if (any(n==missing and legal_mask[A_BUY+i] for i,n in enumerate(state.shop))
                    and gold-self.shop_price(cat.get(missing))>=bank):
                for v in values:
                    u = state.bench[v.index]
                    if (v.star!=1 or v.is_pair or v.items or u.component or u.item_names
                            or u.star_source=="unknown" or not legal_mask[A_SELL_BENCH+v.index]
                            or v.name in self.five.primary["core"] or v.name in state.shop
                            or self.five.copies[v.name]!=4):
                        continue
                    if any(f.name==v.name and f.star==2 and f.star_source!="unknown" for f in state.board):
                        clearance_map[v.index] = v
                        make_room_for = (v.index,missing)
                        break
        visible_gain = 0.

        ideal_lv_now = target_tempo_level(state.stage)
        hoard_pen = 0.0
        if gold >= 56:
            hoard_pen += min(24.0, 0.42 * (gold - 50))
        if state.level < ideal_lv_now and gold >= max(reserve_floor + 8, 52):
            hoard_pen += 4.2
        if urgency >= 0.65 and gold >= 20:
            hoard_pen += 3.5 * urgency
        if self.power_search:
            # The new branches already price the resulting board and cash.
            # Don't count a generic spending bonus as a guaranteed combat gain.
            hoard_pen = 0.

        candidates: list[PlanRecommendation] = [
            PlanRecommendation(
                act_code="WAIT",
                ppo_action=A_END,
                beam_score=base_score - hoard_pen + ppo_prior_w * max(-4.0, float(log_probs[A_END])),
                expected_power=objective_combat_power(sim_b0, cat),
                expected_gold=gold,
                reason=f"{budget_tag} -> 存錢保息等待",
            )
        ]

        # 分支族 1：SHOP_1..5 買牌 -> 第 2 步模擬同商店連買對子/三合一 -> 第 3 步模擬最佳上陣
        for si in range(min(5, len(state.shop))):
            a_idx = A_BUY + si
            if not legal_mask[a_idx]:
                continue
            cname = state.shop[si]
            info = cat.get(cname) if cname else None
            if not info or gold < self.shop_price(info):
                continue
            merged = simulate_add_unit(state.board, state.bench, UnitState(name=info.name, star=1), state.max_bench)
            if merged is None:
                continue
            nb1, nbn1, merges1 = merged
            g1 = gold - self.shop_price(info)

            # 若非升星、非核心/對子、且買完跌破保底利息又塞滿備戰席，跳過垃圾牌
            rw, is_core = self.unit_route_weight(info.name)
            owns_copy = any((cat.resolve(u.name) or u.name) == info.name for u in state.board + state.bench if u.name)
            t_gain_raw = total_trait_score([u.name for u in state.board] + [info.name], cat) - total_trait_score(
                [u.name for u in state.board], cat
            )
            meaningful_card = (
                merges1 > 0
                or is_core
                or rw >= 0.22
                or owns_copy
                or t_gain_raw >= 0.8
                or len(state.board) < field_limit
                or self.autonomous
            )
            if not meaningful_card and g1 < reserve_floor:
                continue

            # 第 2 步前瞻：檢查商店其餘格是否還有同名牌可連買湊對／直升 2★
            nb2, nbn2, g2, merges2 = nb1, nbn1, g1, merges1
            for sj in range(min(5, len(state.shop))):
                if sj == si or not legal_mask[A_BUY + sj]:
                    continue
                other = cat.get(state.shop[sj]) if state.shop[sj] else None
                if self.five and is_core and not self.five.need(info.name, 1 + (g1-g2)//self.shop_price(info)):
                    break
                if other and other.name == info.name and g2 >= self.shop_price(other):
                    m2 = simulate_add_unit(nb2, nbn2, UnitState(name=other.name, star=1), state.max_bench)
                    if m2 is not None:
                        nb2, nbn2, dm = m2
                        g2 -= self.shop_price(other)
                        merges2 += dm

            # 第 3 步前瞻：最佳上陣與換棋
            nb3, nbn3 = fill(nb2, nbn2, state.level)
            sc = self._score_lookahead_state(nb3, nbn3, g2, state.level, state.xp, state.stage, urgency)
            power_after = objective_combat_power(nb3, cat)
            if self.power_search:
                # A bench-only purchase must provide a real pair or upgrade.
                # Don't fill the last slot with a speculative pair.
                planned = bool(self.five and self.route_purchases
                               and (self.five.committed or not self.require_route_evidence)
                               and self.five.need(info.name))
                if self.five and self.five.learning and not owns_copy and self.five.bonus.get(info.name,0.)>=2.:
                    planned=True
                safe_sale = bool(self.five and self.five.graves_progress
                                 and any(v.name not in self.five.mid_holds for v in clearance))
                if (self.five and self.route_purchases and not owns_copy and not blocked_orb
                        and g1==g2 and g1>=reserve_floor and len(nbn1)<state.max_bench):
                    if (info.name in self.five.early_holds and len(nbn1)<=state.max_bench-2
                            and min(50,g1)//10==min(50,gold)//10 and g1>=30
                            and (not self.five.lineup_goals or len(self.five.lineup_gaps)>2)):
                        planned=True
                        sc+=1.5
                        self.economy_trace+=f" 提早留羈絆={info.name}"
                    if (self.five.smeech_finish(sim_b0,nb3) and any(u.name==info.name for u in nb3)
                            and power_after>=base_power-min(5.,.035*base_power)):
                        planned=True
                        formation_buys.add(a_idx)
                        sc=max(sc,base_score+1.)
                        self.economy_trace+=f" {info.name}可補斯米奇第九種羈絆"
                if (self.five and self.route_purchases and not blocked_orb and not self.five.panic
                        and info.name in self.five.lineup_gaps and len(self.five.lineup_gaps)<=2
                        and not owns_copy and g1==g2 and g1>=reserve_floor
                        and min(50,g1)//10==min(50,gold)//10 and len(nbn1)<state.max_bench):
                    # A missing distinct member can otherwise lose to a fourth
                    # copy of an existing unit. Never assume a locked partner.
                    remaining = self.five.lineup_gaps - {info.name}
                    if not remaining or (state.level>=8 and self.five.committed and g1>=50
                            and all(n in state.shop or self.shop_tracker.allowed(n) for n in remaining)):
                        planned = True
                        sc += 3. if not remaining else 2.
                        self.economy_trace += f" 補本級缺牌={info.name}"
                        if not remaining:
                            formation_buys.add(a_idx)
                            sc = max(sc,base_score+1.)
                if (self.five and self.five.learning and self.route_purchases
                        and self.five.unlock_margin and info.name in self.five.star_helpers
                        and not owns_copy and g1 >= reserve_floor
                        and (len(nbn1) < state.max_bench or (safe_sale and not blocked_orb
                             and self.five.graves_progress==(4,5) and self.five.primary["name"]=="葛汎"))
                        and min(g1,50)//10 == min(gold,50)//10):
                    planned = True
                    sc += 3.
                    if len(nbn1)==state.max_bench:
                        sc = max(sc,base_score+1.)
                        formation_buys.add(a_idx)
                    self.economy_trace += f" 汎解鎖補異名星數={info.name}"
                    # A helper may be the final star, yet replacing the
                    # temporary holder costs power for one combat. Keep the
                    # purchase only if the exact projected board qualifies.
                    if (self.five.finish_margin > 3. and g1==g2 and any(u.name==info.name for u in nb3)
                            and any(spec[2] and self.five.measure(sim_b0,spec)<spec[1]
                                    <=self.five.measure(nb3,spec) for spec in self.five.unlock_goals)
                            and base_power-self.five.finish_margin <= power_after < base_power):
                        formation_buys.add(a_idx)
                        sc = max(sc,base_score+1.)
                if (self.five and self.route_purchases and info.name in self.five.entry_options
                        and not self.require_route_evidence and not owns_copy
                        and g2>=reserve_floor and min(g2,50)//10==min(gold,50)//10):
                    planned=True
                    sc += 1.5
                    self.economy_trace += f" {self.five.entry_options[info.name]}已有搭檔，首核{info.name}不破息"
                if (self.five and self.route_purchases and info.name in self.five.mid_entries
                        and not self.require_route_evidence and not owns_copy and not blocked_orb
                        and g1==g2 and g1>=reserve_floor
                        and min(g1,50)//10==min(gold,50)//10
                        and (len(nbn1)<state.max_bench or len(nbn3)<state.max_bench
                             or (info.name=="葛雷夫" and self.five.graves_progress
                                 and min(self.five.graves_progress)>=4
                                 and safe_sale))):
                    planned = True
                    sc += 3. + (3.1 if len(nbn1)==state.max_bench else 0.)
                    if (info.name in ("汎","札克") and self.five.primary["name"]=="葛汎"
                            and self.five.copies["葛雷夫"] and len(nbn1)<state.max_bench
                            and ((state.hp or 0)>=45 or any(u.name==info.name for u in nb3)
                                 or (not self.five.panic and self.five.last_core(state.board,info.name)))):
                        # Keep the first real offer after unlocking. Rerolling
                        # discards it even when the carry would fit on reserve.
                        formation_buys.add(a_idx)
                        sc = max(sc,base_score+1.)
                        if state.level>=8 and self.five.last_core(state.board,info.name):
                            final_core_buys.add(a_idx)
                    self.economy_trace += f" 轉陣補核={info.name}→{self.five.mid_entries[info.name]}"
                elif (self.five and self.route_purchases and info.name in self.five.mid_entries):
                    self.economy_trace += (
                        f" 未加轉陣分={info.name} 金{g1}/{g2}底{reserve_floor} "
                        f"席{len(nbn1)}/{state.max_bench} 檔位="
                        f"{min(g1,50)//10==min(gold,50)//10} 阻擋={blocked_orb}")
                if (self.five and self.five.learning and not owns_copy and g1>=reserve_floor
                        and any(u.name==info.name for u in nb3)
                        and (self.five.completes(sim_b0,nb3) or self.five.last_core(sim_b0,info.name))
                        and power_after >= base_power-(0 if self.five.panic else 1.5)):
                    planned=True
                    formation_buys.add(a_idx)
                    sc += 3.
                    self.economy_trace += f" {info.name}可補解鎖或第三核心"
                elif (self.five and self.five.learning and self.route_purchases
                      and state.level >= self.five.primary["target"] and g1 == g2
                      and g1 >= reserve_floor and power_after > base_power
                      and info.name in self.five.primary["core"] and any(u.name==info.name for u in nb3)):
                    cores = set(self.five.primary["core"])
                    if (len(cores.intersection(u.name for u in nb3)) >= 2
                            and (merges1 or not any(u.name==info.name for u in sim_b0))):
                        formation_buys.add(a_idx)
                        sc += 2.
                        self.economy_trace += f" {info.name}雙核上場或合星 戰力+{power_after-base_power:.2f}"
                if (self.five and self.route_purchases and self.five.learning
                        and not self.require_route_evidence and not owns_copy
                        and self.five.missing_anchor(state, info.name)
                        and g1 == g2 and g1 >= reserve_floor and power_after >= base_power
                        and ((allow_swap and any(u.name == info.name for u in nb3))
                             or (not blocked_orb and (state.hp or 0) > 30
                                 and len(nbn1) < state.max_bench
                                 and (min(g1,50)//10 == min(gold,50)//10
                                      or self.five.last_core(state.board,info.name))))):
                    planned = True
                    anchor_buys.add(a_idx)
                    formation_buys.add(a_idx)
                    self.economy_trace += f" 場上有搭檔，補缺核={info.name}"
                chase = options.get(info.name, 0.) if not merges2 else 0.
                if self.five and is_core and not planned and not chase and power_after <= base_power:
                    continue
                if power_after <= base_power and not merges2 and (
                        (len(nbn2) >= state.max_bench and not planned and not chase)
                        or not (planned or owns_copy or g2 < g1)):
                    continue
                if (not planned and not merges2 and power_after <= base_power and allow_swap
                        and self._off_route_pair(info.name, state, nb2, nbn2, base_power, deployment_cap)):
                    self.economy_trace += f" 略過{info.name}(非主陣，合星仍無提升)"
                    continue
                # Preserve established route scoring unless testing the evidence-only variant.
                if planned and not self.require_route_evidence and (not self.five.learning or not any(self.five.bonus.values())):
                    if self.five.committed:
                        sc += 1.25 if self.five.copies[info.name] % 3 != 2 else 2.5
                    elif len(nbn2) < state.max_bench - 1 and g2 >= 10:
                        sc += .55
                if open_slot and slots(nb3) > filled_slots and power_after > base_power:
                    fills.append(a_idx)
                    if not any(u.name and (cat.resolve(u.name) or u.name) == info.name for u in sim_b0):
                        distinct_fills.append(a_idx)
                visible_gain = max(visible_gain, power_after - base_power)
                if (g1 == g2 and power_after > base_power
                        and any(u.name == info.name for u in nb3)):
                    immediate_buys.add(a_idx)
                if (late and not open_slot and not blocked_orb and 0 < (state.hp or 0) <= 20
                        and len(nbn1) == state.max_bench and owns_copy and not merges2
                        and not is_core and power_after <= base_power and g1 == g2):
                    last_slot_pairs.add(a_idx)
                sc += surplus * chase
                if merges2:
                    sc += 1.5 * merges2
                    if (merges1 and self.five and self.route_purchases and self.five.primary
                            and len(state.bench)>=state.max_bench-2 and len(nbn1)<len(state.bench)
                            and g1>=max(50,reserve_floor) and power_after>=base_power
                            and info.name in self.five.primary["lineups"].get(str(state.level),())
                            and sum(u.name==info.name and u.star==1 for u in state.bench)>=2):
                        # The pair potential disappears when the third copy
                        # actually arrives. Credit it once on completion too.
                        sc += .45 * (2.4 + .9*info.cost) * (1.+.6*rw)
                        formation_buys.add(a_idx)
                        self.economy_trace += f" {info.name}合星騰位且保留利息"
                    if power_after > base_power:
                        upgrades.add(a_idx)
                        if merges1:
                            instant_merges.add(a_idx)
            elif merges2 > 0:
                sc += 5.5 * merges2
            elif not meaningful_card:
                sc -= 1.8
            sc += ppo_prior_w * max(-4.0, float(log_probs[a_idx]))
            tag = "三合一升星" if merges2 > 0 else ("主線核心" if is_core or a_idx in anchor_buys else ("湊對聽牌" if owns_copy else "羈絆過渡"))
            if self.power_search:
                tag += f" 戰力{power_after-base_power:+.2f}"
                activated = self.active_tiers(nb3) - self.active_tiers(sim_b0)
                if activated:
                    tag += " 補羈絆=" + ",".join(f"{n}×{k}" for n,k in sorted(activated))
            candidates.append(
                PlanRecommendation(
                    act_code=f"SHOP_{si + 1}",
                    ppo_action=a_idx,
                    beam_score=sc,
                    expected_power=objective_combat_power(nb3, cat),
                    expected_gold=g2,
                    shop_slot=si,
                    review_board=self.power_search and (a_idx in formation_buys or merges1 > 0 or (g1 == g2 and power_after > base_power)),
                    reason=f"2步推演買 {info.name}({tag}, 餘{g2}金)",
                )
            )

        # 分支族 2：SELL 清倉備戰席低分爛牌 -> 第 2 步湊整十利息 或 滿席騰位買商店好牌
        for bi, val_info in clearance_map.items():
            a_sell = A_SELL_BENCH + bi
            if not legal_mask[a_sell]:
                continue
            refund = sell_value(val_info.cost, val_info.star)
            g_after_sell = gold + refund
            trimmed_bench = state.bench[:bi] + state.bench[bi + 1:]

            bumps_interest = (gold < 50) and ((g_after_sell // 10) > (gold // 10))
            bench_crowded = len(state.bench) >= state.max_bench - 1

            # 第 2 步前瞻：滿席賣掉爛牌後能否立刻買進商店核心／對子
            sale_board, sale_bench = (fill(state.board, trimmed_bench, state.level)
                                      if self.power_search else (sim_b0, trimmed_bench))
            sale_power = objective_combat_power(sale_board, cat)
            if self.power_search and bench_crowded and sale_power < base_power:
                self.economy_trace += f" 保留{val_info.name}(賣後可上陣戰力{sale_power-base_power:+.2f})"
                continue
            best_after_sell_sc = self._score_lookahead_state(
                sale_board, sale_bench, g_after_sell, state.level, state.xp, state.stage, urgency
            )
            sell_reason = f"清倉低分牌 {val_info.name}({'湊整十利息' if bumps_interest else '騰出備戰空間'})"
            review_shop_for = None
            if len(state.bench) >= state.max_bench:
                for si in range(min(5, len(state.shop))):
                    info = cat.get(state.shop[si]) if state.shop[si] else None
                    if not info or g_after_sell < self.shop_price(info):
                        continue
                    rw, is_core = self.unit_route_weight(info.name)
                    owns_copy = any((cat.resolve(u.name) or u.name) == info.name for u in state.board + trimmed_bench if u.name)
                    if self.power_search:
                        if shop_after_sale is not None and si not in shop_after_sale:
                            continue
                        if info.name == val_info.name:
                            continue
                    elif not (is_core or rw >= 0.30 or owns_copy):
                        continue
                    m_sb = simulate_add_unit(state.board, trimmed_bench, UnitState(name=info.name, star=1), state.max_bench)
                    if m_sb is not None:
                        nb_s, nbn_s = fill(m_sb[0], m_sb[1], state.level)
                        if (self.power_search and objective_combat_power(nb_s, cat) <= base_power and
                                not (self.five and self.five.learning and self.five.need(info.name))):
                            continue
                        sc_sb = self._score_lookahead_state(
                            nb_s, nbn_s, g_after_sell - self.shop_price(info), state.level, state.xp, state.stage, urgency
                        ) + (0. if self.power_search else 2.2)
                        if sc_sb > best_after_sell_sc:
                            best_after_sell_sc = sc_sb
                            sell_reason = f"2步推演騰位: 賣雜牌 {val_info.name} -> 換買 {info.name}"
                            review_shop_for = info.name

            if bumps_interest or bench_crowded:
                clear_bonus = 5.2 if len(state.bench) >= state.max_bench else (2.0 if bench_crowded else 1.25)
                if self.power_search:
                    clear_bonus = 0.
                    # Prefer the least useful reserve, even when several sales
                    # give the same immediate board and interest.
                    best_after_sell_sc -= 0.18 * val_info.score
                    if make_room_for and bi==make_room_for[0]:
                        best_after_sell_sc = max(best_after_sell_sc,base_score+2.)
                        sell_reason = f"保留空席，賣冗餘{val_info.name}，重看商店補{make_room_for[1]}"
                        review_shop_for = make_room_for[1] if make_room_for[1] in state.shop else None
                    if val_info is stalled:
                        # Discount the speculative pair premium only for a proved dead end.
                        clear_bonus = surplus * (.45 * (2.4 + .9 * val_info.cost) + .18 * (5.2 + .7 * val_info.cost))
                        sell_reason += "，候補合星仍無提升"
                candidates.append(
                    PlanRecommendation(
                        act_code="SELL",
                        ppo_action=a_sell,
                        beam_score=best_after_sell_sc + clear_bonus + 0.25 * max(-4.0, float(log_probs[a_sell])),
                        expected_power=sale_power,
                        expected_gold=g_after_sell,
                        sell_bench_idx=bi,
                        reason=sell_reason,
                        review_shop_for=review_shop_for,
                    )
                )
            else:
                sell_skips.append(bi)

        # 分支族 3：F_LEVEL 多步升等推演（直接推演連按 k 次升上 level+1 並補上備戰席最強單位！）
        if deployment_cap is None and legal_mask[A_LEVEL] and state.level < MAX_LEVEL and gold >= 4:
            xp_need = cat.xp_needed(state.level)
            xp_rem = max(4, xp_need - state.xp)
            clicks_to_lv = (xp_rem + 3) // 4
            cost_to_lv = clicks_to_lv * 4
            ideal_lv = target_tempo_level(state.stage)

            # 情況 3A：金幣足夠在保留動態底金下直接完成升等（或高 urgency 破息拉等補人口）
            preference = level_preference(state, cat, cost_to_lv)
            # Guide prior affects XP proposals only. Shopping, rerolls and survival
            # continue to compete in the same search, with the same legal mask.
            xp_floor = reserve_floor
            xp_bias = 0.0
            prior_text = ""
            if preference is not None:
                prior_text = f" 升等偏好{preference:.0%}"
                # Log odds keep a weak preference close to neutral. A very unlikely
                # upgrade must overcome the search's existing pressure to spend.
                p = min(.98, max(.02, preference))
                xp_bias = 4.0 * math.log(p / (1.0 - p))
                if preference > .5:
                    xp_floor = round(reserve_floor * (2.0 - 2.0 * preference) ** 2)
                else:
                    xp_bias -= hoard_pen * (1.0 - 2.0 * preference)
            if gold >= cost_to_lv and (self.power_search or (gold - cost_to_lv) >= xp_floor):
                g_lv = gold - cost_to_lv
                new_xp = max(0, state.xp + cost_to_lv - xp_need)
                nb_lv, nbn_lv = fill(state.board, state.bench, state.level + 1)
                sc_lv = self._score_lookahead_state(
                    nb_lv, nbn_lv, g_lv, state.level + 1, new_xp, state.stage, urgency
                )
                gain = objective_combat_power(nb_lv, cat) - base_power
                if self.power_search:
                    # Price the actual filled board. An empty level must not win
                    # on guide preference, tempo bonuses or spare gold alone.
                    followup = ""
                    if sum(unit_slots(u, cat) for u in nb_lv) < state.level + 1:
                        # Simulate the visible shop only. A projected purchase must
                        # never be charged to the number of XP clicks.
                        for i, name in enumerate(state.shop[:5]):
                            info = cat.get(name) if name and legal_mask[A_BUY+i] else None
                            if not info or self.shop_price(info) > g_lv:
                                continue
                            bought = simulate_add_unit(state.board, state.bench, UnitState(name=info.name), state.max_bench)
                            if bought is None:
                                continue
                            filled, reserve = fill(*bought[:2], state.level+1)
                            delta = objective_combat_power(filled, cat) - base_power
                            score = self._score_lookahead_state(
                                filled, reserve, g_lv-self.shop_price(info), state.level+1, new_xp, state.stage, urgency)
                            if delta > 0 and score > sc_lv:
                                sc_lv, gain = score, delta
                                followup = " 含可負擔商店補位"
                    prior_text = f" 補位後戰力變化={gain:+.2f}{followup}"
                    xp_bias = 0.
                elif state.level < ideal_lv:
                    sc_lv += 2.8 + 2.0 * urgency
                elif gold > 54:
                    sc_lv += 1.6
                sc_lv += xp_bias + ppo_prior_w * max(-4.0, float(log_probs[A_LEVEL]))
                if self.five and not self.five.xp_allowed(state, g_lv):
                    self.economy_trace += f" {self.five.plan} 升後餘{g_lv}金，暫緩升等"
                elif not self.power_search or (gain > 0 and not open_slot):
                    candidates.append(
                        PlanRecommendation(
                            act_code="F_LEVEL",
                            ppo_action=A_LEVEL,
                            beam_score=sc_lv,
                            expected_power=base_power + gain,
                            expected_gold=g_lv,
                            reason=f"多步推演升 Lv{state.level + 1}(需{cost_to_lv}金, 餘{g_lv}金, Urg={urgency:.2f})" + prior_text,
                        )
                    )
                else:
                    self.economy_trace += (" 尚有空位，暫緩再升等" if open_slot and gain > 0
                                           else " 升等未增加可上陣戰力")
            elif (not self.five or self.five.xp_allowed(state, gold-4)) and (
                (gold - 4) >= max(reserve_floor, 50)
                or (state.level < ideal_lv and (gold - 4) >= reserve_floor and gold >= 20)
                or (urgency >= 0.65 and state.level < ideal_lv and gold >= 8)
            ):
                g_step = gold - 4
                excess_boost = 0.22 * max(0, gold - 50)
                # A partial purchase never grants the imminent additional unit.
                if preference is not None:
                    xp_bias = min(0.0, xp_bias)
                tempo_boost = 3.6 if state.level < ideal_lv else 0.0
                sc_step = (
                    base_score + 2.8 + excess_boost + tempo_boost + 2.4 * urgency + xp_bias
                    + ppo_prior_w * max(-4.0, float(log_probs[A_LEVEL]))
                )
                if self.power_search:
                    sc_step = self._score_lookahead_state(
                        sim_b0, sim_bn0, g_step, state.level, state.xp+4, state.stage, urgency
                    ) - hoard_pen + ppo_prior_w * max(-4., float(log_probs[A_LEVEL]))
                    prior_text = " 未增加人口"
                candidates.append(
                    PlanRecommendation(
                        act_code="F_LEVEL",
                        ppo_action=A_LEVEL,
                        beam_score=sc_step,
                        expected_power=objective_combat_power(sim_b0, cat),
                        expected_gold=g_step,
                        reason=f"超額經濟/節奏推進 Lv{state.level}->Lv{state.level + 1}(餘{g_step}金)" + prior_text,
                    )
                )

        if legal_mask[A_REROLL] and gold >= 2:
            g_roll = gold - 2
            ideal_lv = target_tempo_level(state.stage)
            can_tempo_roll = (
                (state.level >= 6 and g_roll >= reserve_floor and (gold >= 52 or urgency >= 0.45))
                or (urgency >= 0.62 and state.level >= min(6, ideal_lv) and g_roll >= reserve_floor)
            )
            roll_trace = ("滿席條件未過" if can_tempo_roll else
                          "低於保留金" if g_roll < reserve_floor else "等級或急迫度條件未過")
            roll_risk = 0.
            if self.power_search:
                self.last_roll_chance = 0.
                can_search = not self.five or self.five.can_roll(state,reserve_floor,used)
                odds = self.shop_odds(state) if can_search else {}
                roll_gain = (self._roll_power_gain(state, sim_b0, sim_bn0, g_roll, urgency,
                                                   allow_swap=allow_swap, odds=odds,
                                                   deployment_cap=deployment_cap) if can_search else 0.)
                if odds and options and not visible_gain:
                    # Only count one candidate per shop. Keep this separate from immediate upgrade odds.
                    prob = sum(odds[n] for n in options)
                    pair_gain = surplus * (1 - (1 - prob)**5) * sum(odds[n]*v for n,v in options.items()) / prob
                    roll_gain = max(roll_gain, pair_gain)
                    self.economy_trace += f" 場上一星追對預期={pair_gain:.2f}"
                # A roll still needs another recognition and purchase. Favor
                # a known upgrade over uncertain draws when they are close.
                roll_gain *= 0.65 if visible_gain > 0 else 0.85
                if self.five and can_search:
                    roll_gain = self.five.roll_value(state,roll_gain,visible_gain > 0,odds,self.shop_price)
                if self.five and can_search and not self.five.panic and not self.five.committed:
                    roll_risk = self._roll_risk(log_probs,ppo_prior_w,self.last_roll_chance)
                roll_trace = f"即時補強機率={self.last_roll_chance:.1%} 風險扣分={roll_risk:.2f} 五格預期淨改善={roll_gain:.2f} 可抽={len(odds)} 刷後可買={sum(self.shop_price(cat.get(n))<=g_roll for n in odds)}"
            if ((self.power_search and roll_gain > 0) or
                    (not self.power_search and can_tempo_roll and
                     (len(state.bench) < state.max_bench or gold >= 58 or urgency >= 0.65))):
                at_target_bonus = 0.
                if not self.power_search:
                    roll_trace = "已評分"
                    roll_gain = self._roll_ev_lookahead(state, g_roll, urgency)
                    at_target_bonus = 3.2 if (state.level >= ideal_lv and state.level >= 7) else 0.0
                sc_after_cost = self._score_lookahead_state(
                    sim_b0, sim_bn0, g_roll, state.level, state.xp, state.stage, urgency
                )
                sc_roll = sc_after_cost + roll_gain - roll_risk + at_target_bonus + ppo_prior_w * max(-4.0, float(log_probs[A_REROLL]))
                if surplus and (self.last_roll_chance > 0 or options and roll_gain > 0) and visible_gain <= 0:
                    # Fade the wait-vs-roll prior only on reachable improvements.
                    wait_bias = candidates[0].beam_score - base_score
                    roll_bias = ppo_prior_w * max(-4.0, float(log_probs[A_REROLL]))
                    sc_roll += surplus * (roll_risk + max(0., wait_bias - roll_bias))
                    roll_trace += f" 高等餘裕={surplus:.0%}"
                candidates.append(
                    PlanRecommendation(
                        act_code="D_REROLL",
                        ppo_action=A_REROLL,
                        beam_score=sc_roll,
                        expected_power=base_power if self.power_search else base_power + 0.5 * roll_gain,
                        expected_gold=g_roll,
                        reason=(f"刷新後可負擔補強(EV={roll_gain:+.1f}, 餘{g_roll}金)" if self.power_search else
                                f"2步推演 D牌搜二星鎖血(EV={roll_gain:+.1f}, Urg={urgency:.2f}, 餘{g_roll}金)"),
                    )
                )

        eligible = candidates
        # With only one vacancy a speculative pair can strand all remaining
        # gold. Preserve a profitable, legal roll for an immediate upgrade.
        if last_slot_pairs and self.last_roll_chance > 0 and any(
                c.act_code == "D_REROLL" and c.beam_score > candidates[0].beam_score
                for c in candidates):
            eligible = [c for c in candidates if c.ppo_action not in last_slot_pairs
                        or c.ppo_action in formation_buys or c.ppo_action in anchor_buys]
            if len(eligible) < len(candidates):
                self.economy_trace += " 低血保留最後空位，優先可負擔的即時補強"
        if (self.five and self.five.close_to_unlock(state) and not blocked_orb
                and len(state.bench)<state.max_bench and not open_slot):
            # A fourth copy or a speculative pair can consume the balance just
            # before combat. Preserve visible merges and real improvements.
            eligible = [c for c in candidates if c.shop_slot is None or c.expected_gold>=reserve_floor
                        or c.ppo_action in formation_buys or c.ppo_action in upgrades or c.expected_power>base_power]
            self.economy_trace += " 存派克，保留本輪補強"
        emergency = (self.power_search and not blocked_orb and parse_stage(state.stage)[0] >= 4
                     and 0 < (state.hp or 0) <= 30)
        if self.power_search and len(state.bench) >= state.max_bench and not fills:
            # If the board cannot accept an ordinary purchase, free a verified
            # disposable slot before another speculative refresh. A visible
            # merge or a real level-up can still win without a sale.
            # Only protect speculative flex slots while healthy. At lower
            # health sell the weak singleton first, leaving the proven dead
            # pair as two possible openings for the core and later upgrades.
            protect_flex = third and make_room_for and (state.hp or 0)>=45
            room = [c for c in candidates if c.act_code == "SELL" and c.expected_power >= base_power
                    and (clearance_map[c.sell_bench_idx].replaceable_junk
                         or (protect_flex and c.sell_bench_idx==make_room_for[0]))]
            if room and self.five:
                # A provisional route has a weak numeric prior. When two
                # disposals are both safe, retain its current transition pieces.
                outside = [c for c in room if not self.five.reserve_role(
                    clearance_map[c.sell_bench_idx].name, state.level)]
                if outside and len(outside) < len(room):
                    room = outside
                    self.economy_trace += " 同樣不降戰力，優先出售陣外牌"
            if not room and self.five and stalled:
                room = [c for c in candidates if c.act_code == "SELL" and c.sell_bench_idx == stalled.index]
            if room:
                # A full bench should not veto a funded late level every round.
                # An actual blocked orb still needs a sale or visible merge now.
                def can_deploy(c):
                    if blocked_orb or c.act_code != "F_LEVEL" or c.expected_power <= base_power:
                        return False
                    if gold - c.expected_gold <= 4 * MAX_LEVEL_KEYS_PER_BURST:
                        return True
                    return emergency or c.expected_gold >= bank

                eligible = room + [c for c in candidates if c.act_code.startswith("SHOP_") or can_deploy(c)]
                self.economy_trace += (" 晶球滿席騰位或合星" if blocked_orb else
                                       " 滿席比較騰位、合星與升等補人")
            elif blocked_orb:
                self.economy_trace += " 晶球受阻但無安全清倉牌"
        if fills:
            # Resolve an empty slot from the current shop before levelling
            # again or throwing the visible unit away on a speculative roll.
            preferred = distinct_fills or fills
            eligible = [c for c in candidates if c.ppo_action in preferred]
            self.economy_trace += " 優先補足空位"
        elif upgrades:
            # A refresh loses a visible upgrade. Compare the known upgrade
            # against actual board gains (including XP), keeping savings legal.
            eligible = [c for c in eligible if c.act_code != "D_REROLL"
                        and not (instant_merges and len(state.bench)>=state.max_bench and c.act_code=="SELL") and (
                c.act_code != "F_LEVEL" or c.expected_power > base_power)]
            self.economy_trace += " 先比較可見合星與升等補位"
        if formation_buys:
            eligible = [c for c in eligible if c.act_code!="D_REROLL"]
        # At low health compare real deployable power before spending a
        # preparation window on sale -> purchase -> multiple XP chunks.
        if emergency and not fills:
            immediate = [c for c in eligible if c.act_code == "F_LEVEL" or c.ppo_action in immediate_buys]
            gains = [c for c in immediate if c.expected_power > base_power]
            if gains:
                best_gain = max(c.expected_power for c in gains)
                eligible = [c for c in gains if c.expected_power >= best_gain]
                self.economy_trace += " 低血先比較本輪可上場戰力"
        if self.power_search:
            # Bank a visible gain before funding XP in multiple bursts when
            # both fit the same budget. Re-price XP after the actual purchase.
            xp = next((c for c in eligible if c.act_code == "F_LEVEL"), None)
            if xp and gold - xp.expected_gold > 4 * MAX_LEVEL_KEYS_PER_BURST:
                # Do not commit several rounds of XP below the dynamic shop
                # budget while a verified improvement is affordable right now.
                # An emergency reserve of zero still allows an all-in level.
                if late and xp.expected_gold < reserve_floor:
                    gains = [c for c in eligible if c.shop_slot is not None
                             and c.expected_power > base_power and c.beam_score > candidates[0].beam_score
                             and c.expected_gold >= reserve_floor]
                    if gains:
                        eligible = [c for c in eligible if c is not xp]
                        self.economy_trace += f" 分批升後餘{xp.expected_gold}金低於保留金，先比較即時補強"
                playable = [c for c in eligible if c.shop_slot is not None
                            and (not late or c.ppo_action in instant_merges)
                            and c.expected_power > base_power and c.beam_score > candidates[0].beam_score
                            and xp.expected_gold - (gold - c.expected_gold) >= (bank if late else reserve_floor)]
                if playable:
                    eligible = playable
                    self.economy_trace += " 可兼顧升等與保留金，先買即戰力"
        best_plan = max(eligible, key=lambda c: c.beam_score)
        if anchor_buys and not fills and not upgrades and best_plan.act_code in ("WAIT","D_REROLL","F_LEVEL"):
            anchors = [c for c in eligible if c.ppo_action in anchor_buys and
                       (best_plan.act_code != "F_LEVEL" or c.expected_power >= best_plan.expected_power)]
            if anchors:
                best_plan = max(anchors, key=lambda c: (c.expected_power, c.beam_score))
                self.economy_trace += " 優先取得缺核再重算"
        if (self.five and self.route_purchases and best_plan.act_code=="F_LEVEL" and not blocked_orb
                and not emergency and allow_swap and len(state.bench)<state.max_bench
                and self.five.lineup_goals and not upgrades):
            # Re-evaluate XP after taking a real, playable unlock. One burst can
            # otherwise spend the last copy's gold before the shop is re-read.
            for buy in eligible:
                if buy.shop_slot is None or buy.expected_power<=base_power:
                    continue
                name=state.shop[buy.shop_slot]
                if (name in ("派克","斯米奇") and name in self.five.lineup_gaps
                        and best_plan.expected_gold-(gold-buy.expected_gold)>=reserve_floor
                        and buy.expected_power-base_power >= .4*(best_plan.expected_power-base_power)):
                    best_plan=buy
                    self.economy_trace+=f" {name}即時補強且可兼顧升等，先買再評估"
                    break
        if final_core_buys and best_plan.act_code=="F_LEVEL" and not upgrades:
            # After a burst of XP the same shop remains, but the reserve can
            # rule out the missing core. Buy once and reprice XP next tick.
            for buy in eligible:
                if buy.ppo_action not in final_core_buys:
                    continue
                remaining = best_plan.expected_gold - (gold-buy.expected_gold)
                if 0<=remaining<reserve_floor and buy.expected_power>=base_power:
                    best_plan = buy
                    self.economy_trace += f" 升等與第三核心可兼得，先買後重算，預計餘{remaining}金"
                    break
        if ((late or emergency) and allow_swap and not blocked_orb
                and best_plan.act_code in ("D_REROLL", "WAIT") and sim_b0 != state.board):
            delta = base_power - objective_combat_power(state.board, cat)
            if delta > 0:
                incoming = [u.name for u in sim_b0 if u.name and u not in state.board]
                best_plan = replace(best_plan, review_board=True)
                self.economy_trace += f" 先覆核候補上場={incoming} 預估戰力+{delta:.2f}"
        scores = ",".join(f"{c.act_code}{c.sell_bench_idx if c.act_code == 'SELL' else ''}={c.beam_score:.2f}"
                          for c in candidates)
        self.economy_trace += (f" 未擁擠且不增息略過賣出={sell_skips} 刷新推演={roll_trace} 候選分數=[{scores}] "
                               f"最高={best_plan.act_code} 依據={best_plan.reason}")
        self.memory.last_reason = best_plan.reason
        return best_plan, activity_vec

    # ------------------------------------------------------------------
    # 5. 戰鬥與待機全程 神經元背景推演 (2~3 Hz Counterfactual Deliberation)
    # ------------------------------------------------------------------
    def background_deliberate(
        self,
        state: Optional[GameState] = None,
        *,
        gold: Optional[int] = None,
        hp: Optional[int] = None,
        stage: str = "",
        force: bool = False,
    ) -> tuple[list[float], dict]:
        """於戰鬥／等待期間模擬下一回合 3 種假設分支並真實推論 PPOBrain，維持 神經元 2~3 Hz 動態思考。"""
        now = time.monotonic()
        base_st = state or self._last_state
        eff_stage = stage or (base_st.stage if base_st else (self.memory.last_stage or "2-1"))
        eff_hp = hp if hp is not None else (base_st.hp if (base_st and base_st.hp is not None) else (self.memory.last_hp or 100))
        eff_gold = gold if gold is not None else (base_st.gold if base_st else 10)
        eff_lv = base_st.level if base_st else max(3, target_tempo_level(eff_stage))

        if base_st is None:
            base_st = GameState(level=eff_lv, gold=max(0, int(eff_gold)), stage=eff_stage, hp=eff_hp)

        if not self.top_routes and not self.autonomous:
            self.update_comp_routes(base_st, component_ids=self._last_components)

        # 節流至 ~2.8 Hz（0.35s 一次真實前向推演），避免占滿單核同時保持連續腦波脈衝
        if not force and (now - self._last_bg_ts) < 0.34 and any(v > 0.06 for v in self._last_bg_neural[:64]):
            return self._last_bg_neural, self.build_ui_summary(deliberating=True)

        self._last_bg_ts = now
        self.memory.bg_tick += 1
        branch = self.memory.bg_tick % 3

        c_targets, f_targets = self.dynamic_target_sets()
        pool_names = list(c_targets | f_targets) or list(self.catalog.champs.keys())[:10]
        pick_a = pool_names[self.memory.bg_tick % len(pool_names)] if pool_names else None
        pick_b = pool_names[(self.memory.bg_tick + 2) % len(pool_names)] if pool_names else None

        if branch == 0:
            # 分支 0：假設下回合自然進核心牌與對子
            cf_state = replace(
                base_st,
                gold=max(0, int(eff_gold)) + 5 + min(5, max(0, int(eff_gold)) // 10),
                hp=eff_hp,
                stage=eff_stage,
                shop=(pick_a, pick_b, None, None, None),
            )
            branch_note = f"背景推演[進牌分支]: 預演下回合進 {pick_a or '核心'} 買牌與換陣空間"
        elif branch == 1:
            # 分支 1：假設本回合戰敗掉 10 血之緊急鎖血對策
            sim_hp = max(1, int(eff_hp) - 10)
            cf_state = replace(
                base_st,
                gold=max(0, int(eff_gold)) + 5,
                hp=sim_hp,
                streak=min(-1, base_st.streak - 1),
                stage=eff_stage,
                shop=(pick_b, pick_a, None, None, None),
            )
            sim_urg = compute_survival_urgency(eff_stage, sim_hp, (*self.memory.recent_hp_drops, 10))
            branch_note = f"背景推演[抗壓分支]: 預演若失血至 HP={sim_hp}(Urg={sim_urg:.2f}) 破息D牌鎖血線"
        else:
            # 分支 2：假設連勝領息後拉人口節奏
            cf_state = replace(
                base_st,
                gold=max(0, int(eff_gold)) + 6 + min(5, max(0, int(eff_gold)) // 10),
                hp=eff_hp,
                streak=max(1, base_st.streak + 1),
                stage=eff_stage,
                shop=(pick_a, None, pick_b, None, None),
            )
            ideal_lv = target_tempo_level(eff_stage)
            branch_note = f"背景推演[擴優分支]: 預演連勝經濟拉 Lv{max(eff_lv, ideal_lv)} 人口壓制"

        dummy_mask = np.zeros(N_ACTIONS, dtype=bool)
        dummy_mask[A_END] = True
        dummy_mask[A_LEVEL] = cf_state.gold >= 4 and cf_state.level < MAX_LEVEL
        dummy_mask[A_REROLL] = cf_state.gold >= 2
        if pick_a:
            dummy_mask[A_BUY] = True
        _, _, activity_vec = self._ppo_priors(cf_state, (), dummy_mask)
        return activity_vec, self.build_ui_summary(deliberating=True, override_note=branch_note)

    def build_ui_summary(self, *, deliberating: bool = False, override_note: str = "") -> dict:
        """匯出結構化思考摘要供終端日誌與 FLYLOCK 3D 儀表板即時顯示。"""
        routes_payload = [
            {
                "name": r.name,
                "tier": r.tier,
                "pct": round(r.weight * 100.0, 1),
                "core_2star": r.core_2star,
            }
            for r in self.top_routes[:3]
        ]
        return {
            "autonomous": self.autonomous and self.five is None,
            "top_routes": routes_payload,
            "urgency": round(float(self.memory.urgency), 3),
            "reserve_gold": int(self.memory.reserve_gold),
            "pivots": int(self.memory.pivot_count),
            "reason": ((self.five.summary + " ｜ ") if self.five and self.five.summary else "")
                      + (override_note or self.memory.last_reason),
            "deliberating": bool(deliberating),
        }

    def format_routes_brief(self) -> str:
        if self.autonomous and not self.five:
            return "零攻略純自主組陣"
        if not self.top_routes:
            return "多線動態觀察中"
        return " / ".join(f"[{r.tier}]{r.name} {r.weight * 100:.0f}%" for r in self.top_routes[:3])
