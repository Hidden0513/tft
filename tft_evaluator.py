"""TFT 統一狀態評分與動作搜尋引擎（步驟 1）。

設計重點：
1. 單一價值函數 V(s; theta) 同時評分 WAIT / BUY / SELL_BUY / SELL / DEPLOY / SWAP / F_LEVEL / D_REROLL。
2. 直接對齊 tft_strategy.Guide、tft_board.BoardPlan 與 choko_s19_source.json 欄位。
3. 零外部重套件依賴（僅標準函式庫），適合同時用於實戰與步驟 2 的高速離線演化模擬。
4. 不再使用 blocked / off_target / force_free 等硬編碼布林開關；由收益差自然消滅死結。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import tft_combat as combat
import json
import math
from pathlib import Path
import re
from typing import Iterable, Mapping, Optional, Sequence

MAX_LEVEL = 10
MAX_BENCH = 9
MAX_INTEREST_GOLD = 50

# 標準戰棋近似表（若 choko_s19_source.json 日後附帶精確表，可透過建構參數覆寫）
DEFAULT_XP_TO_NEXT: dict[int, int] = {
    1: 2,
    2: 2,
    3: 6,
    4: 10,
    5: 20,
    6: 36,
    7: 48,
    8: 76,
    9: 84,
}

# 各等級 1..5 費卡商店出現機率（每列加總為 1.0）
DEFAULT_SHOP_ODDS: dict[int, tuple[float, float, float, float, float]] = {
    1: (1.00, 0.00, 0.00, 0.00, 0.00),
    2: (1.00, 0.00, 0.00, 0.00, 0.00),
    3: (0.75, 0.25, 0.00, 0.00, 0.00),
    4: (0.55, 0.30, 0.15, 0.00, 0.00),
    5: (0.45, 0.33, 0.20, 0.02, 0.00),
    6: (0.30, 0.40, 0.25, 0.05, 0.00),
    7: (0.19, 0.30, 0.40, 0.10, 0.01),
    8: (0.18, 0.25, 0.32, 0.22, 0.03),
    9: (0.10, 0.20, 0.25, 0.35, 0.10),
    10: (0.05, 0.10, 0.20, 0.40, 0.25),
}

# 各費卡單張英雄卡池近似張數
DEFAULT_POOL_SIZES: dict[int, int] = {
    1: 30,
    2: 25,
    3: 18,
    4: 10,
    5: 9,
}

COST_BASE_POWER: dict[int, float] = {
    1: 3.0,
    2: 4.5,
    3: 6.2,
    4: 8.2,
    5: 10.5,
}
STAR_POWER_MULT: dict[int, float] = {
    1: 1.0,
    2: 1.85,
    3: 3.30,
}
COPY_EQUIV: dict[int, int] = {1: 1, 2: 3, 3: 9}

DUPLICATE_POWER_FACTOR = 0.78
DUPLICATE_FLAT_PENALTY = 1.60
MIN_DUPLICATE_POWER = 0.25


def clean_name(name: str) -> str:
    return re.sub(r"[\s·．.]", "", name or "").casefold()


def parse_stage(stage: Optional[str]) -> tuple[int, int]:
    if not stage:
        return 0, 0
    m = re.fullmatch(r"\s*(\d+)\s*[-－]\s*(\d+)\s*", str(stage))
    if not m:
        return 0, 0
    return int(m.group(1)), int(m.group(2))


def sell_value(cost: int, star: int = 1) -> int:
    """標準戰棋出售折算。"""
    c = max(1, int(cost))
    s = max(1, min(3, int(star)))
    if s == 1:
        return c
    if s == 2:
        return 3 if c == 1 else max(1, c * 3 - 1)
    return 9 if c == 1 else max(1, c * 9 - 1)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else hi if val > hi else val


def _sigmoid(x: float) -> float:
    x = _clamp(x, -20.0, 20.0)
    return 1.0 / (1.0 + math.exp(-x))


# =========================================================
# 1. 資料目錄（英雄、費率、真實羈絆 breakpoints）
# =========================================================
@dataclass(frozen=True)
class ChampInfo:
    name: str
    key: str
    cost: int
    traits: tuple[str, ...] = ()
    slots: int = 1
    attack_range: int = 1


class Catalog:
    def __init__(
        self,
        champs: Mapping[str, ChampInfo],
        trait_breakpoints: Mapping[str, tuple[int, ...]] | None = None,
        xp_to_next: Mapping[int, int] | None = None,
        shop_odds: Mapping[int, tuple[float, float, float, float, float]] | None = None,
        pool_sizes: Mapping[int, int] | None = None,
    ):
        self.combat_v2 = False
        self.combat_context = None
        self.champs: dict[str, ChampInfo] = dict(champs)
        self._clean_lookup: dict[str, str] = {clean_name(k): k for k in self.champs}
        self.trait_breakpoints: dict[str, tuple[int, ...]] = {
            str(k): tuple(sorted(int(b) for b in v if int(b) > 0))
            for k, v in (trait_breakpoints or {}).items()
            if v
        }
        self.by_cost: dict[int, tuple[ChampInfo, ...]] = {}
        buckets: dict[int, list[ChampInfo]] = {c: [] for c in range(1, 6)}
        for info in self.champs.values():
            c = max(1, min(5, int(info.cost)))
            buckets[c].append(info)
        for c, items in buckets.items():
            self.by_cost[c] = tuple(items)
        self.xp_to_next: dict[int, int] = dict(xp_to_next or DEFAULT_XP_TO_NEXT)
        self.shop_odds: dict[int, tuple[float, float, float, float, float]] = dict(
            shop_odds or DEFAULT_SHOP_ODDS
        )
        self.pool_sizes: dict[int, int] = dict(pool_sizes or DEFAULT_POOL_SIZES)

    def resolve(self, raw_name: Optional[str]) -> Optional[str]:
        if not raw_name:
            return None
        if raw_name in self.champs:
            return raw_name
        return self._clean_lookup.get(clean_name(raw_name))

    def get(self, name: Optional[str]) -> Optional[ChampInfo]:
        resolved = self.resolve(name)
        return self.champs.get(resolved) if resolved else None

    def profile(self, name):
        info = self.get(name)
        return combat.PROFILES.get(info.key) if info else None

    def odds_for(self, level: int) -> tuple[float, float, float, float, float]:
        lv = max(1, min(MAX_LEVEL, int(level)))
        return self.shop_odds.get(lv, DEFAULT_SHOP_ODDS[MAX_LEVEL])

    def xp_needed(self, level: int) -> int:
        lv = max(1, int(level))
        if lv >= MAX_LEVEL:
            return 0
        return max(4, int(self.xp_to_next.get(lv, 84)))

    @classmethod
    def from_source_dict(cls, data: Mapping) -> "Catalog":
        game = data.get("gamedata") or {}
        champs: dict[str, ChampInfo] = {}
        for row in game.get("champions") or []:
            zh = row.get("zh")
            if not zh:
                continue
            traits_raw = row.get("traits") or row.get("traitKeys") or []
            champs[zh] = ChampInfo(
                name=zh,
                key=str(row.get("key") or zh),
                cost=max(1, min(5, int(row.get("cost") or 1))),
                traits=tuple(str(t) for t in traits_raw if t),
                slots=max(1, int(row.get("slots") or 1)),
                attack_range=max(1, int(row.get("range") or 1)),
            )
        trait_bps: dict[str, tuple[int, ...]] = {}
        raw_traits = game.get("traits") or []
        if isinstance(raw_traits, list):
            for t in raw_traits:
                if not isinstance(t, Mapping):
                    continue
                tkey = t.get("key")
                bps = t.get("breakpoints") or []
                clean_bps = tuple(
                    sorted(int(b) for b in bps if isinstance(b, (int, float)) and int(b) > 0)
                )
                if tkey and clean_bps:
                    trait_bps[str(tkey)] = clean_bps
        elif isinstance(raw_traits, Mapping):
            for tkey, t in raw_traits.items():
                bps = t.get("breakpoints", []) if isinstance(t, Mapping) else t
                clean_bps = tuple(
                    sorted(int(b) for b in (bps or []) if isinstance(b, (int, float)) and int(b) > 0)
                )
                if clean_bps:
                    trait_bps[str(tkey)] = clean_bps
        return cls(champs=champs, trait_breakpoints=trait_bps)

    @classmethod
    def from_source_file(cls, path: Path | str | None = None) -> "Catalog":
        target = Path(path) if path else Path(__file__).with_name("choko_s19_source.json")
        if not target.exists():
            return cls(champs={}, trait_breakpoints={})
        return cls.from_source_dict(json.loads(target.read_text(encoding="utf-8")))

    @classmethod
    def from_guide(cls, guide, source_data: Mapping | None = None) -> "Catalog":
        if source_data is None:
            try:
                from tft_strategy import source as load_source
                source_data = load_source()
            except Exception:
                source_data = {}
        if source_data and source_data.get("gamedata"):
            return cls.from_source_dict(source_data)
        champs: dict[str, ChampInfo] = {}
        for zh, row in getattr(guide, "champs", {}).items():
            traits_raw = row.get("traits") or row.get("traitKeys") or []
            champs[zh] = ChampInfo(
                name=zh,
                key=str(row.get("key") or zh),
                cost=max(1, min(5, int(row.get("cost") or 1))),
                traits=tuple(str(t) for t in traits_raw if t),
                slots=max(1, int(row.get("slots") or 1)),
                attack_range=max(1, int(row.get("range") or 1)),
            )
        return cls(champs=champs, trait_breakpoints={})


# =========================================================
# 2. 策略權重（可由果蠅神經網路動態輸出）
# =========================================================
@dataclass(frozen=True)
class StrategyWeights:
    w_power: float = 1.00     # 場上即時戰力
    w_trait: float = 1.25     # 真實羈絆門檻與逼近度
    w_comp: float = 1.40      # 攻略目標契合度（core > flex）
    w_pair: float = 0.90      # 對子／聽牌合星期望
    w_econ: float = 1.45      # 每 10 金利息價值（50 金封頂後邊際為 0）
    w_gold: float = 0.24      # 50 金內每 1 金流動性價值（抑制低金亂 D）
    w_roll: float = 1.00      # D 牌期望收益倍率
    w_level: float = 1.00     # 升等／4 XP 進度倍率
    w_tempo: float = 0.50     # 節奏／危機敏感度（0~1，高值更偏壓戰力）
    excess_gold_ratio: float = 0.20  # 超過 50 金後，每 1 超額金的保留價值折扣

    def to_vector(self) -> list[float]:
        return [
            self.w_power,
            self.w_trait,
            self.w_comp,
            self.w_pair,
            self.w_econ,
            self.w_gold,
            self.w_roll,
            self.w_level,
            self.w_tempo,
        ]

    @classmethod
    def from_raw_outputs(cls, raw: Sequence[float]) -> "StrategyWeights":
        """將神經網路任意實數輸出安全映射為合法正權重（長度 >= 9）。"""
        vals = [float(x) for x in raw]
        while len(vals) < 9:
            vals.append(0.0)
        return cls(
            w_power=0.45 + 1.55 * _sigmoid(vals[0]),
            w_trait=0.35 + 2.15 * _sigmoid(vals[1]),
            w_comp=0.30 + 2.30 * _sigmoid(vals[2]),
            w_pair=0.25 + 1.65 * _sigmoid(vals[3]),
            w_econ=0.30 + 2.70 * _sigmoid(vals[4]),
            w_gold=0.05 + 0.25 * _sigmoid(vals[5]),
            w_roll=0.40 + 1.60 * _sigmoid(vals[6]),
            w_level=0.40 + 1.60 * _sigmoid(vals[7]),
            w_tempo=_sigmoid(vals[8]),
        )

    def effective(self, stage: str = "", hp: Optional[int] = None, streak: int = 0) -> "StrategyWeights":
        """依血量與連勝敗做平滑節奏縮放（不使用硬跳變閾值）。"""
        major, _ = parse_stage(stage)
        # 殘血壓力：HP 45 -> 0.0, HP 15 -> 1.0
        hp_urgency = 0.0 if hp is None else _clamp((45.0 - float(hp)) / 30.0, 0.0, 1.0)
        # 第 5 階段起天然提高即時戰力權重
        late_urgency = _clamp((major - 4) * 0.22, 0.0, 0.44) if major > 0 else 0.0
        urgency = _clamp(hp_urgency * (0.70 + 0.60 * self.w_tempo) + late_urgency * 0.5, 0.0, 1.0)

        econ_mult = 1.0 - 0.72 * urgency
        gold_mult = 1.0 - 0.65 * urgency
        combat_mult = 1.0 + 0.45 * urgency
        if streak >= 3:
            combat_mult *= 1.10
            econ_mult *= 0.92
        elif streak <= -3 and hp_urgency < 0.5:
            econ_mult *= 1.12
        return StrategyWeights(
            w_power=self.w_power * combat_mult,
            w_trait=self.w_trait * combat_mult,
            w_comp=self.w_comp,
            w_pair=self.w_pair,
            w_econ=self.w_econ * econ_mult,
            w_gold=self.w_gold * gold_mult,
            w_roll=self.w_roll * (1.0 + 0.40 * urgency),
            w_level=self.w_level * (1.0 + 0.25 * urgency - 0.20 * (hp_urgency > 0.6)),
            w_tempo=self.w_tempo,
            excess_gold_ratio=self.excess_gold_ratio * (1.0 - 0.4 * urgency),
        )


# =========================================================
# 3. 對局狀態與與 BoardPlan 的轉接介面
# =========================================================
@dataclass(frozen=True)
class UnitState:
    name: Optional[str]          # None 表示實戰中尚未右鍵辨識的未知棋
    star: int = 1                # 1 / 2 / 3（實戰未讀星等時預設 1）
    items: int = 0               # 已穿裝備數（實戰可用 itemized 旗標設為 1）
    slot_key: object = None      # 實戰座標（bench 的 x 或 board 的 (x, y)）

    item_names: tuple[str, ...] = ()
    star_source: str = field(default="provided", compare=False)
    star_time: float = field(default=0, compare=False)
    gear_source: str = field(default="", compare=False)
    gear_time: float = field(default=0, compare=False)
    component: str | None = None

    @property
    def verified_live_star(self) -> bool:
        return self.star_source in ("merge","badge","purchase","panel") and self.star in (1,2,3)

    @property
    def verified_completed_slots(self) -> int:
        if self.gear_source not in ("verified","merge","component"):
            return 0
        return 3 if "竊賊手套" in self.item_names else min(3,len(self.item_names))

    @property
    def known(self) -> bool:
        return bool(self.name)


@dataclass(frozen=True)
class GameState:
    level: int
    gold: int
    board: tuple[UnitState, ...] = ()
    bench: tuple[UnitState, ...] = ()
    shop: tuple[Optional[str], ...] = ()
    stage: str = ""
    hp: Optional[int] = None
    streak: int = 0
    xp: int = 0
    core_targets: frozenset[str] = field(default_factory=frozenset)
    flex_targets: frozenset[str] = field(default_factory=frozenset)
    max_bench: int = MAX_BENCH

    def all_targets(self) -> frozenset[str]:
        return self.core_targets | self.flex_targets

    @classmethod
    def from_board_plan(
        cls,
        board_plan,
        *,
        board_positions: Sequence[tuple[int, int]],
        bench_positions: Sequence[tuple[int, int]],
        shop_names: Sequence[Optional[str]],
        gold: Optional[int],
        level: Optional[int],
        stage: str = "",
        hp: Optional[int] = None,
        streak: int = 0,
        xp: int = 0,
        core_names: Iterable[str] = (),
        catalog: Catalog | None = None,
    ) -> "GameState":
        """直接由現行 tft_board.BoardPlan 與 roster(frame) 建立統一決策狀態。"""
        roles: Mapping = getattr(board_plan, "roles", {}) or {}
        known: Mapping = getattr(board_plan, "known", {}) or {}
        itemized: set = getattr(board_plan, "itemized", set()) or set()
        raw_targets: set = getattr(board_plan, "targets", set()) or set()

        def live_unit(name, pos, on_field, used=0):
            memory = getattr(board_plan, "memory", None)
            if memory is None:
                return UnitState(name, 1, used, pos)
            record = memory.lookup(pos, on_field, name)
            return UnitState(name, record.star or 1, max(record.slots, used), pos,
                             record.gear, record.source, record.observed,
                             record.gear_source, record.equipped, record.part)

        board_units: list[UnitState] = []
        for pos in board_positions:
            bx, by = pos
            matches = [p for p in roles if abs(p[0]-bx) < 30 and abs(p[1]-by) < 32]
            matched_pos = matches[0] if len(matches) == 1 else None
            name = roles.get(matched_pos) if matched_pos is not None else None
            has_item = any(abs(p[0] - bx) < 30 and abs(p[1] - by) < 32 for p in itemized)
            slots = [n for (x,y),n in getattr(board_plan, "equipment_slots", {}).items()
                     if abs(x-bx)<30 and abs(y-by)<32]
            used = slots[0] if len(slots)==1 else 0
            board_units.append(live_unit(name, pos, True, max(used, int(has_item))))

        bench_units: list[UnitState] = []
        for pos in bench_positions:
            kx = pos[0]
            matches = [x for x in known if abs(x - kx) < 22]
            matched_x = matches[0] if len(matches) == 1 else None
            name = known.get(matched_x) if matched_x is not None else None
            bench_units.append(live_unit(name, pos, False))

        def _norm_set(names: Iterable[str]) -> frozenset[str]:
            if not names:
                return frozenset()
            out = set()
            for n in names:
                if not n:
                    continue
                resolved = catalog.resolve(n) if catalog else n
                out.add(resolved or n)
            return frozenset(out)

        targets = _norm_set(raw_targets)
        core = _norm_set(core_names) & targets if core_names else frozenset()
        flex = targets - core
        if not core and targets:
            # 只有 targets 總表、尚未區分 core/flex 時，先全部歸入 core 權重
            core = targets
            flex = frozenset()

        clean_shop = tuple(
            (catalog.resolve(n) if (catalog and n) else (n or None))
            for n in shop_names
        )
        safe_level = max(1, min(MAX_LEVEL, int(level or max(1, len(board_units)))))
        safe_gold = max(0, int(gold or 0))
        return cls(
            level=safe_level,
            gold=safe_gold,
            board=tuple(board_units),
            bench=tuple(bench_units),
            shop=clean_shop,
            stage=stage,
            hp=hp,
            streak=streak,
            xp=max(0, int(xp)),
            core_targets=core,
            flex_targets=flex,
        )


# =========================================================
# 4. 動作候選結構
# =========================================================
@dataclass(frozen=True)
class ActionCandidate:
    kind: str                       # WAIT / BUY / SELL_BUY / SELL / DEPLOY / SWAP / F_LEVEL / D_REROLL
    score: float                    # 執行後狀態總分（或期望總分）
    delta: float                    # 相對於當下 WAIT 基準的邊際淨收益
    shop_slot: Optional[int] = None
    bench_idx: Optional[int] = None
    board_idx: Optional[int] = None
    unit_name: Optional[str] = None
    target_name: Optional[str] = None
    bench_key: object = None
    board_key: object = None
    note: str = ""

    def to_fly_action(self) -> str:
        """映射到 pc_tft_fly_v3_yolo.py 的 15 動作代號。"""
        if self.kind == "BUY" and self.shop_slot is not None:
            return f"SHOP_{self.shop_slot + 1}"
        if self.kind in ("SELL", "SELL_BUY"):
            return "SELL"
        if self.kind == "DEPLOY":
            return "BENCH"
        if self.kind == "SWAP":
            return "POSITION"
        if self.kind in ("D_REROLL", "F_LEVEL", "WAIT"):
            return self.kind
        return "WAIT"


# =========================================================
# 5. 核心狀態工具：羈絆、戰力、合成、經濟
# =========================================================
def unit_slots(unit: UnitState, catalog: Catalog) -> int:
    info = catalog.get(unit.name) if unit.name else None
    slots = info.slots if info else 1
    if "權貴之甲" in unit.item_names and "DA_TheGoldenDragon" in getattr(
            getattr(catalog, "combat_context", None), "cards", ()):
        slots += 1
    return slots


def unit_cost(unit: UnitState, catalog: Catalog) -> int:
    info = catalog.get(unit.name) if unit.name else None
    return info.cost if info else 1


def unit_base_power(unit: UnitState, catalog: Catalog) -> float:
    info = catalog.get(unit.name) if unit.name else None
    cost = info.cost if info else 1
    star = max(1, min(3, unit.star))
    base = COST_BASE_POWER.get(cost, 3.0) if info else 3.2
    if info and catalog.combat_v2:
        profile = combat.PROFILES.get(info.key)
        if profile and min(profile["hp"]) > 0:
            pos = unit.slot_key
            back = None
            if isinstance(pos, tuple) and len(pos)==2 and pos[1] is not None and (
                    0 <= pos[1] < 4 or 350 <= pos[1] <= 655):
                back = combat.tile(unit, 0, profile["reach"])[1] >= 2
            return combat.power(info.key, star, tuple(unit.item_names), unit.items,
                                base * STAR_POWER_MULT[star], back, unit.component)
    item_bonus = 2.0 * max(0, unit.items)
    return base * STAR_POWER_MULT.get(star, 1.0) + item_bonus


def econ_utility(gold: int, w: StrategyWeights) -> float:
    g = max(0, int(gold))
    capped = min(g, MAX_INTEREST_GOLD)
    excess = max(0, g - MAX_INTEREST_GOLD)
    interest_step = capped // 10
    # 50 金以內結合「整十實領利息」與「連續複利斜率」；超過 50 金後複利歸零
    return (
        interest_step * (0.65 * w.w_econ)
        + (capped / 10.0) * (1.15 * w.w_econ)
        + capped * w.w_gold
        + excess * (w.w_gold * w.excess_gold_ratio)
    )


def trait_counts(board_names: Iterable[Optional[str]], catalog: Catalog) -> dict[str, int]:
    """嚴格去重計算場上羈絆數：重複同名棋子只計 1 次。"""
    unique = {n for n in board_names if n}
    counts: dict[str, int] = {}
    for name in unique:
        info = catalog.get(name)
        if not info:
            continue
        for trait_key in info.traits:
            counts[trait_key] = counts.get(trait_key, 0) + 1
    return counts


def trait_tier_score(count: int, breakpoints: Sequence[int]) -> float:
    """依真實 breakpoints 計算羈絆價值（達標大幅跳升，未達標給微小逼近分）。"""
    if count <= 0 or not breakpoints:
        return 0.0
    score = 0.0
    prev = 0
    nxt = None
    for bp in breakpoints:
        if count >= bp:
            score += 1.20 + 0.35 * bp
            prev = bp
        else:
            nxt = bp
            break
    if nxt is not None and nxt > prev:
        frac = (count - prev) / (nxt - prev)
        score += 0.55 * (frac ** 1.35)
    return score


def combat_traits(board, catalog):
    counts = trait_counts((u.name for u in board), catalog)
    # K/DA tiers use the best star per distinct member (see UnlockTracker.board).
    if "KDA" in counts:
        members = {}
        for u in board:
            info = catalog.get(u.name)
            if info and "KDA" in info.traits:
                members[info.key] = max(members.get(info.key, 0), u.star)
        counts["KDA"] = sum(members.values())
    return counts


def total_trait_score(board_names: Iterable[Optional[str]], catalog: Catalog, *, board=None) -> float:
    counts = combat_traits(board, catalog) if board is not None else trait_counts(board_names, catalog)
    total = 0.0
    for key, cnt in counts.items():
        bps = catalog.trait_breakpoints.get(key)
        if bps:
            total += trait_tier_score(cnt, bps)
        elif cnt >= 2:
            # 無門檻資料時的保守備援（僅在測試或殘缺資料時使用）
            total += 0.8 + 0.2 * min(cnt, 4)
    return total


def simulate_add_unit(
    board: Sequence[UnitState],
    bench: Sequence[UnitState],
    new_unit: UnitState,
    max_bench: int = MAX_BENCH,
) -> Optional[tuple[tuple[UnitState, ...], tuple[UnitState, ...], int]]:
    """模擬取得一張新牌並自動觸發 1★->2★->3★ 連鎖三合一（支援滿席合成）。"""
    if not new_unit.name:
        return None
    tagged: list[tuple[str, UnitState]] = (
        [("board", u) for u in board]
        + [("bench", u) for u in bench]
        + [("new", new_unit)]
    )
    merges = 0
    changed = True
    while changed:
        changed = False
        groups: dict[tuple[str, int], list[int]] = {}
        for idx, (loc, u) in enumerate(tagged):
            if u.name and u.star < 3 and u.star_source != "unknown":
                groups.setdefault((u.name, u.star), []).append(idx)
        for (gname, star), idxs in groups.items():
            if gname != new_unit.name or len(idxs) < 3:
                continue
            # 優先保留已在場上且裝備較多的單位作為升星宿主
            ranked = sorted(
                idxs,
                key=lambda i: (
                    2 if tagged[i][0] == "board" else 1 if tagged[i][0] == "bench" else 0,
                    tagged[i][1].items,
                    -i,
                ),
                reverse=True,
            )
            keep_idx = ranked[0]
            drop_idxs = sorted(ranked[1:3], reverse=True)
            keep_loc, keep_u = tagged[keep_idx]
            merged_items = sum(tagged[i][1].items for i in ranked[:3])
            parts = [tagged[i][1].component for i in ranked[:3] if tagged[i][1].component]
            tagged[keep_idx] = (
                keep_loc,
                UnitState(
                    name=keep_u.name,
                    star=star + 1,
                    items=min(3, merged_items),
                    slot_key=keep_u.slot_key,
                    item_names=tuple(g for i in ranked[:3] for g in tagged[i][1].item_names)[:3],
                    star_source="simulated", gear_source="simulated",
                    component=parts[0] if len(parts)==1 and merged_items<=3 else None,
                ),
            )
            for di in drop_idxs:
                tagged.pop(di)
            merges += 1
            changed = True
            break

    out_board = tuple(u for loc, u in tagged if loc == "board")
    out_bench = tuple(u for loc, u in tagged if loc in ("bench", "new"))
    if len(out_bench) > max_bench:
        return None
    return out_board, out_bench, merges


def _board_combat_power(board: Sequence[UnitState], catalog: Catalog) -> float:
    seen: dict[str, int] = {}
    total = 0.0
    for u in board:
        p = unit_base_power(u, catalog)
        if not u.name:
            total += p
            continue
        cnt = seen.get(u.name, 0)
        seen[u.name] = cnt + 1
        if cnt == 0:
            total += p
        else:
            # 重複上陣戰力打折＋平減懲罰，但保持 >0 避免寧可少上人也不填格
            total += max(MIN_DUPLICATE_POWER, p * DUPLICATE_POWER_FACTOR - DUPLICATE_FLAT_PENALTY)
    return total


def _comp_affinity(
    name: Optional[str],
    core_targets: frozenset[str],
    flex_targets: frozenset[str],
) -> float:
    if not name:
        return 0.0
    if name in core_targets:
        return 3.0
    if name in flex_targets:
        return 1.8
    return 0.0


def _weakest_board_power(board: Sequence[UnitState], catalog: Catalog) -> float:
    if not board:
        return 0.0
    return min(unit_base_power(u, catalog) for u in board)


def score_state(
    state: GameState,
    catalog: Catalog,
    weights: StrategyWeights,
    *,
    apply_tempo: bool = False,
) -> dict[str, float]:
    """回傳完整分數拆解與總分 total（所有動作皆共用同一把尺）。"""
    w = weights.effective(state.stage, state.hp, state.streak) if apply_tempo else weights

    board_power = _board_combat_power(state.board, catalog)
    board_names = [u.name for u in state.board]
    trait_val = total_trait_score(board_names, catalog)

    occupied = sum(unit_slots(u, catalog) for u in state.board)
    free_slots = max(0, state.level - occupied)

    # 1. 攻略目標契合度（場上 > 備戰席；已有 3★ 或 ≥9 張等價份額不再加分）
    copy_equiv_total: dict[str, int] = {}
    has_3star: set[str] = set()
    for u in state.board + state.bench:
        if u.name:
            copy_equiv_total[u.name] = copy_equiv_total.get(u.name, 0) + COPY_EQUIV.get(u.star, 1)
            if u.star >= 3:
                has_3star.add(u.name)

    board_star_mult = {1: 1.00, 2: 1.95, 3: 3.30}
    bench_star_mult = {1: 0.65, 2: 1.60, 3: 2.85}
    comp_val = 0.0
    seen_board_comp: dict[str, int] = {}
    for u in state.board:
        aff = _comp_affinity(u.name, state.core_targets, state.flex_targets)
        if aff > 0 and u.name:
            c_idx = seen_board_comp.get(u.name, 0)
            seen_board_comp[u.name] = c_idx + 1
            sm = board_star_mult.get(max(1, min(3, u.star)), 1.0)
            comp_val += aff * sm if c_idx == 0 else aff * 0.25 * sm

    bench_comp_count: Counter[str] = Counter()
    for u in state.bench:
        if not u.name:
            continue
        aff = _comp_affinity(u.name, state.core_targets, state.flex_targets)
        if aff <= 0:
            continue
        if u.name in has_3star and u.star < 3:
            continue
        already_on_board = seen_board_comp.get(u.name, 0)
        b_idx = bench_comp_count[u.name]
        bench_comp_count[u.name] += 1
        total_eq = copy_equiv_total.get(u.name, 0)
        if total_eq > 9 and b_idx > 0:
            continue
        sm = bench_star_mult.get(max(1, min(3, u.star)), 0.65)
        if u.star >= 2:
            comp_val += aff * sm
        elif already_on_board == 0 and b_idx == 0:
            comp_val += aff * sm
        elif total_eq <= 3:
            comp_val += aff * 0.35
        else:
            comp_val += aff * 0.16

    # 2. 聽牌／對子合星期望（2 張 1★ 或 2 張 2★）
    major_stage, _ = parse_stage(state.stage)
    locked_comp = bool(state.core_targets or state.flex_targets)
    pair_val = 0.0
    on_board_names = {u.name for u in state.board if u.name}
    star_counts: dict[tuple[str, int], int] = {}
    for u in state.board + state.bench:
        if u.name and u.star < 3:
            k = (u.name, u.star)
            star_counts[k] = star_counts.get(k, 0) + 1
    for (name, star), cnt in star_counts.items():
        if cnt < 2 or name in has_3star:
            continue
        info = catalog.get(name)
        cost = info.cost if info else 1
        upgrade_gain = COST_BASE_POWER.get(cost, 3.0) * (
            STAR_POWER_MULT.get(star + 1, 3.3) - STAR_POWER_MULT.get(star, 1.0)
        )
        aff = _comp_affinity(name, state.core_targets, state.flex_targets)
        if star == 1:
            # 鎖陣後中後期壓低備戰席雜牌對子；但場上正在打工的對子保留升二星意願
            if aff <= 0 and locked_comp and major_stage >= 3 and name not in on_board_names:
                mult = 0.10
            elif name in on_board_names and major_stage <= 3:
                mult = 0.50 if aff >= 3.0 else 0.44
            else:
                mult = 0.44 if aff >= 3.0 else 0.38 if aff > 0 else 0.30
            pair_val += upgrade_gain * mult
        elif star == 2:
            # 3★ chase 僅對核心陣容或低費主力給予較高權重
            mult = 0.24 if aff >= 3.0 else 0.16 if (aff > 0 or cost <= 2) else 0.05
            pair_val += upgrade_gain * mult

    # 3. 備戰席潛力（有空位時折算 0.85x，讓「買進」和「放上場」各自保持正確梯度）
    bench_potential = 0.0
    bench_items_val = sum(1.10 * max(0, u.items) for u in state.bench)
    if state.bench:
        if free_slots > 0:
            rem = free_slots
            sim_board = list(state.board)
            sim_power = board_power
            sim_trait = trait_val
            # 依預估邊際戰力排序，貪心填入空位
            ordered_bench = sorted(
                state.bench,
                key=lambda u: (
                    unit_base_power(u, catalog)
                    + _comp_affinity(u.name, state.core_targets, state.flex_targets) * 0.5
                ),
                reverse=True,
            )
            for u in ordered_bench:
                sl = unit_slots(u, catalog)
                if sl > rem:
                    continue
                rem -= sl
                sim_board.append(u)
                new_power = _board_combat_power(sim_board, catalog)
                new_trait = total_trait_score([x.name for x in sim_board], catalog)
                delta_p = max(0.0, new_power - sim_power)
                delta_t = max(0.0, new_trait - sim_trait)
                bench_potential += 0.85 * (w.w_power * delta_p + w.w_trait * delta_t)
                sim_power, sim_trait = new_power, new_trait
                if rem <= 0:
                    break
        else:
            weakest_p = _weakest_board_power(state.board, catalog)
            for u in state.bench:
                up = unit_base_power(u, catalog) - 2.0 * max(0, u.items)
                if up > weakest_p + 0.5:
                    bench_potential += 0.08 * w.w_power * (up - weakest_p)
                elif u.name:
                    bench_potential += 0.06

    # 4. 備戰席擁擠懲罰（7/9 起漸進加壓，自然清出晶球與鐵砧空位）
    n_bench = len(state.bench)
    congestion = 0.0
    if n_bench >= state.max_bench:
        congestion = 2.15
    elif n_bench == state.max_bench - 1:
        congestion = 0.95
    elif n_bench == state.max_bench - 2:
        congestion = 0.25

    econ_val = econ_utility(state.gold, w)

    total = (
        w.w_power * board_power
        + w.w_trait * trait_val
        + w.w_comp * comp_val
        + w.w_pair * pair_val
        + bench_potential
        + bench_items_val
        + econ_val
        - congestion
    )
    return {
        "total": total,
        "power": w.w_power * board_power,
        "trait": w.w_trait * trait_val,
        "comp": w.w_comp * comp_val,
        "pair": w.w_pair * pair_val,
        "bench_potential": bench_potential,
        "econ": econ_val,
        "congestion": -congestion,
    }


# =========================================================
# 6. 統一動作搜尋引擎
# =========================================================
class UnifiedEvaluator:
    def __init__(self, catalog: Catalog, default_weights: StrategyWeights | None = None):
        self.catalog = catalog
        self.default_weights = default_weights or StrategyWeights()

    def _marginal_roll_ev(
        self,
        state: GameState,
        w: StrategyWeights,
        base_score: float,
    ) -> float:
        """以精確 5 格商店 order-statistic 計算按一次 D 的期望淨收益。"""
        if state.gold < 2:
            return -1e9
        gold_after_roll = state.gold - 2
        odds = self.catalog.odds_for(state.level)
        owned_counts: Counter[str] = Counter()
        for u in state.board + state.bench:
            if u.name:
                owned_counts[u.name] += COPY_EQUIV.get(u.star, 1)

        interesting = set(state.core_targets | state.flex_targets) | set(owned_counts.keys())
        occupied = sum(unit_slots(u, self.catalog) for u in state.board)
        free_slots = max(0, state.level - occupied)
        weakest_p = _weakest_board_power(state.board, self.catalog)

        # 若滿席，找出最弱且已知的備戰席單位供「換掉買好牌」試算
        worst_bench_idx: Optional[int] = None
        if len(state.bench) >= state.max_bench:
            candidates = [
                (i, u) for i, u in enumerate(state.bench)
                if u.name and u.items == 0
            ]
            if candidates:
                worst_bench_idx = min(
                    candidates,
                    key=lambda item: (
                        _comp_affinity(item[1].name, state.core_targets, state.flex_targets),
                        owned_counts.get(item[1].name or "", 0),
                        unit_cost(item[1], self.catalog),
                    ),
                )[0]

        outcomes: list[tuple[float, float]] = []
        miss_prob = 0.0

        for cost in range(1, 6):
            tier_prob = odds[cost - 1]
            if tier_prob <= 0.0:
                continue
            tier_champs = self.catalog.by_cost.get(cost, ())
            if not tier_champs or gold_after_roll < cost:
                miss_prob += tier_prob
                continue

            pool_size = self.catalog.pool_sizes.get(cost, 15)
            special = [c for c in tier_champs if c.name in interesting]
            other_cnt = len(tier_champs) - len(special)

            special_weights = [
                max(0.15, (pool_size - min(pool_size, owned_counts.get(c.name, 0))) / pool_size)
                for c in special
            ]
            total_w = sum(special_weights) + other_cnt * 1.0
            if total_w <= 0.0:
                miss_prob += tier_prob
                continue

            for champ, cw in zip(special, special_weights):
                p_card = tier_prob * (cw / total_w)
                new_u = UnitState(name=champ.name, star=1)
                merged_state = simulate_add_unit(state.board, state.bench, new_u, state.max_bench)
                gold_final = gold_after_roll - cost
                if merged_state is not None:
                    nb, nbench, _ = merged_state
                    ns = GameState(
                        level=state.level,
                        gold=gold_final,
                        board=nb,
                        bench=nbench,
                        stage=state.stage,
                        hp=state.hp,
                        streak=state.streak,
                        core_targets=state.core_targets,
                        flex_targets=state.flex_targets,
                        max_bench=state.max_bench,
                    )
                    gain = score_state(ns, self.catalog, w)["total"] - base_score
                elif worst_bench_idx is not None:
                    trimmed = list(state.bench)
                    dropped = trimmed.pop(worst_bench_idx)
                    refund = sell_value(unit_cost(dropped, self.catalog), dropped.star)
                    m2 = simulate_add_unit(state.board, trimmed, new_u, state.max_bench)
                    if m2 is None or gold_after_roll + refund < cost:
                        gain = 0.0
                    else:
                        nb, nbench, _ = m2
                        ns = GameState(
                            level=state.level,
                            gold=gold_after_roll + refund - cost,
                            board=nb,
                            bench=nbench,
                            stage=state.stage,
                            hp=state.hp,
                            streak=state.streak,
                            core_targets=state.core_targets,
                            flex_targets=state.flex_targets,
                            max_bench=state.max_bench,
                        )
                        gain = score_state(ns, self.catalog, w)["total"] - base_score
                else:
                    gain = 0.0

                if gain > 0.0:
                    outcomes.append((gain, p_card))
                else:
                    miss_prob += p_card

            if other_cnt > 0:
                p_other = tier_prob * (other_cnt / total_w)
                generic_p = COST_BASE_POWER.get(cost, 3.0)
                if free_slots > 0 and state.gold > MAX_INTEREST_GOLD:
                    raw_g = 0.18 * w.w_power * generic_p
                elif generic_p > weakest_p + 1.0:
                    raw_g = 0.14 * w.w_power * (generic_p - weakest_p)
                else:
                    raw_g = 0.0
                econ_delta = econ_utility(gold_after_roll - cost, w) - econ_utility(state.gold, w)
                g_other = raw_g + econ_delta
                if g_other > 0.0:
                    outcomes.append((g_other, p_other))
                else:
                    miss_prob += p_other

        if miss_prob > 0.0:
            outcomes.append((0.0, miss_prob))
        outcomes.sort(key=lambda pair: pair[0])

        prev_cdf = 0.0
        ev_hit = 0.0
        for gain, prob in outcomes:
            cdf = min(1.0, prev_cdf + prob)
            if gain > 0.0:
                ev_hit += gain * (cdf ** 5 - prev_cdf ** 5)
            prev_cdf = cdf

        # 若沒買任何牌，至少付出了 2 金幣與可能的利息損失
        roll_only_delta = econ_utility(gold_after_roll, w) - econ_utility(state.gold, w)
        if prev_cdf > 0.0:
            p_all_miss = (
                sum(p for g, p in outcomes if g <= 0.0) ** 5
                if any(g <= 0.0 for g, _ in outcomes)
                else 0.0
            )
            roll_tempo_mult = 1.0
            if state.core_targets and state.gold >= 50:
                core_costs = [c.cost for n in state.core_targets if (c := self.catalog.get(n))]
                if core_costs:
                    avg_cc = sum(core_costs) / float(len(core_costs))
                    if avg_cc <= 2.2 and state.level in (5, 6):
                        roll_tempo_mult = 1.35
                    elif avg_cc >= 2.8 and state.level >= 8:
                        roll_tempo_mult = 1.25
            return w.w_roll * roll_tempo_mult * ev_hit + p_all_miss * roll_only_delta
        return roll_only_delta

    def _level_up_delta(
        self,
        state: GameState,
        w: StrategyWeights,
        base_score: float,
    ) -> float:
        if state.level >= MAX_LEVEL or state.gold < 4:
            return -1e9
        xp_need = self.catalog.xp_needed(state.level)
        frac = min(1.0, 4.0 / xp_need)
        immediate = (state.xp + 4) >= xp_need

        # 評估 +1 人口帶來的立即場上強化
        occupied = sum(unit_slots(u, self.catalog) for u in state.board)
        best_slot_gain = 0.0
        if state.bench:
            for u in state.bench:
                if occupied + unit_slots(u, self.catalog) > state.level + 1:
                    continue
                cand_state = GameState(
                    level=state.level + 1,
                    gold=state.gold,
                    board=state.board + (u,),
                    bench=tuple(x for x in state.bench if x is not u),
                    stage=state.stage,
                    hp=state.hp,
                    streak=state.streak,
                    core_targets=state.core_targets,
                    flex_targets=state.flex_targets,
                    max_bench=state.max_bench,
                )
                d = score_state(cand_state, self.catalog, w)["total"] - base_score
                if d > best_slot_gain:
                    best_slot_gain = d
        # 無論備戰席空不空，+1 人口本身皆有潛在戰力價值
        est_open_slot = w.w_power * (3.2 + 0.75 * state.level) * 0.65
        slot_gain = max(best_slot_gain, est_open_slot)

        # 高費核心陣容在升等後商店機率提升
        cur_odds = self.catalog.odds_for(state.level)
        nxt_odds = self.catalog.odds_for(state.level + 1)
        odds_gain = 0.0
        targets = state.all_targets()
        if targets:
            for name in targets:
                info = self.catalog.get(name)
                if not info:
                    continue
                c = info.cost
                weight = 1.6 if name in state.core_targets else 0.9
                odds_gain += weight * (nxt_odds[c - 1] - cur_odds[c - 1]) * 18.0
        else:
            # 未鎖陣時，仍獎勵往高費卡機率前進
            odds_gain = sum((nxt_odds[c] - cur_odds[c]) * (c + 1) for c in range(5)) * 1.4

        # 依陣容核心平均費用區分營運陣（速八）與低費賭狗陣（5/6 等慢 D）
        tempo_mult = 1.0
        is_reroll_comp = False
        if state.core_targets:
            core_costs = [c.cost for n in state.core_targets if (c := self.catalog.get(n))]
            if core_costs:
                avg_core_cost = sum(core_costs) / float(len(core_costs))
                if avg_core_cost >= 2.5 and state.level < 8 and state.gold >= 54:
                    tempo_mult = 1.85
                elif avg_core_cost <= 2.2 and state.level in (5, 6) and state.gold >= 50:
                    tempo_mult = 0.72
                    is_reroll_comp = True
        # 54 金以上且未滿 8 等（非低費賭狗陣）時，拉高單次按 F 的進度折算，避免被 D 牌永遠壓過
        if immediate:
            prog_factor = 1.0
        elif state.gold >= 54 and state.level < 8 and not is_reroll_comp:
            prog_factor = max(frac * 0.85, 0.24)
        else:
            prog_factor = frac * 0.55
        xp_reward = (slot_gain + max(0.0, odds_gain)) * prog_factor * tempo_mult
        econ_delta = econ_utility(state.gold - 4, w) - econ_utility(state.gold, w)
        return w.w_level * xp_reward + econ_delta

    def evaluate_actions(
        self,
        state: GameState,
        weights: StrategyWeights | None = None,
        *,
        include_board_moves: bool = True,
        include_economy: bool = True,
        allow_sell_unknown: bool = False,
        min_swap_delta: float = 0.15,
        action_biases: Mapping[str, float] | None = None,
    ) -> list[ActionCandidate]:
        """列舉所有合法動作並依統一總分降冪排序。"""
        base_w = weights or self.default_weights
        w = base_w.effective(state.stage, state.hp, state.streak)
        base_score = score_state(state, self.catalog, w)["total"]

        actions: list[ActionCandidate] = [
            ActionCandidate(kind="WAIT", score=base_score, delta=0.0, note="hold")
        ]

        # ---- A. 棋盤操作：DEPLOY / SWAP ----
        if include_board_moves and state.bench:
            occupied = sum(unit_slots(u, self.catalog) for u in state.board)
            seen_deploy: set[tuple] = set()
            for bi, bu in enumerate(state.bench):
                sig = (bu.name, bu.star, bu.items)
                if sig in seen_deploy:
                    continue
                seen_deploy.add(sig)
                bslots = unit_slots(bu, self.catalog)
                if occupied + bslots <= state.level:
                    nb = state.board + (bu,)
                    nbench = state.bench[:bi] + state.bench[bi + 1:]
                    ns = GameState(
                        level=state.level,
                        gold=state.gold,
                        board=nb,
                        bench=nbench,
                        stage=state.stage,
                        hp=state.hp,
                        streak=state.streak,
                        core_targets=state.core_targets,
                        flex_targets=state.flex_targets,
                        max_bench=state.max_bench,
                    )
                    sc = score_state(ns, self.catalog, w)["total"]
                    if sc > base_score + 1e-6:
                        actions.append(
                            ActionCandidate(
                                kind="DEPLOY",
                                score=sc,
                                delta=sc - base_score,
                                bench_idx=bi,
                                unit_name=bu.name,
                                bench_key=bu.slot_key,
                                note="fill_slot",
                            )
                        )
                elif state.board:
                    seen_board: set[tuple] = set()
                    for fi, fu in enumerate(state.board):
                        fsig = (fu.name, fu.star, fu.items)
                        if fsig in seen_board:
                            continue
                        seen_board.add(fsig)
                        if fsig == sig:
                            continue
                        fslots = unit_slots(fu, self.catalog)
                        if occupied - fslots + bslots > state.level:
                            continue
                        nb = state.board[:fi] + (bu,) + state.board[fi + 1:]
                        nbench = state.bench[:bi] + (fu,) + state.bench[bi + 1:]
                        ns = GameState(
                            level=state.level,
                            gold=state.gold,
                            board=nb,
                            bench=nbench,
                            stage=state.stage,
                            hp=state.hp,
                            streak=state.streak,
                            core_targets=state.core_targets,
                            flex_targets=state.flex_targets,
                            max_bench=state.max_bench,
                        )
                        sc = score_state(ns, self.catalog, w)["total"]
                        delta = sc - base_score
                        if delta > min_swap_delta:
                            actions.append(
                                ActionCandidate(
                                    kind="SWAP",
                                    score=sc,
                                    delta=delta,
                                    bench_idx=bi,
                                    board_idx=fi,
                                    unit_name=bu.name,
                                    target_name=fu.name,
                                    bench_key=bu.slot_key,
                                    board_key=fu.slot_key,
                                    note="upgrade_board",
                                )
                            )

        # ---- B. 商店與經濟操作：BUY / SELL_BUY / SELL / F_LEVEL / D_REROLL ----
        if include_economy:
            # B1. 直接購買（含滿席三合一合成）
            bench_full = len(state.bench) >= state.max_bench
            seen_shop_buy: set[str] = set()
            for si, raw_name in enumerate(state.shop):
                if not raw_name:
                    continue
                info = self.catalog.get(raw_name)
                if not info or info.cost > state.gold:
                    continue
                if info.name in seen_shop_buy:
                    continue
                seen_shop_buy.add(info.name)
                res = simulate_add_unit(
                    state.board,
                    state.bench,
                    UnitState(name=info.name, star=1),
                    state.max_bench,
                )
                if res is not None:
                    nb, nbench, merges = res
                    ns = GameState(
                        level=state.level,
                        gold=state.gold - info.cost,
                        board=nb,
                        bench=nbench,
                        stage=state.stage,
                        hp=state.hp,
                        streak=state.streak,
                        core_targets=state.core_targets,
                        flex_targets=state.flex_targets,
                        max_bench=state.max_bench,
                    )
                    sc = score_state(ns, self.catalog, w)["total"]
                    actions.append(
                        ActionCandidate(
                            kind="BUY",
                            score=sc,
                            delta=sc - base_score,
                            shop_slot=si,
                            unit_name=info.name,
                            note="merge_buy" if merges else "buy",
                        )
                    )
                elif bench_full:
                    # B2. 滿席複合動作：SELL_BUY（一次試算賣掉備戰席某格＋買商店目標）
                    seen_sell: set[tuple] = set()
                    for bi, bu in enumerate(state.bench):
                        if not bu.name and not allow_sell_unknown:
                            continue
                        bsig = (bu.name, bu.star, bu.items)
                        if bsig in seen_sell:
                            continue
                        seen_sell.add(bsig)
                        refund = sell_value(unit_cost(bu, self.catalog), bu.star)
                        if state.gold + refund < info.cost:
                            continue
                        trimmed = state.bench[:bi] + state.bench[bi + 1:]
                        m2 = simulate_add_unit(
                            state.board,
                            trimmed,
                            UnitState(name=info.name, star=1),
                            state.max_bench,
                        )
                        if m2 is None:
                            continue
                        nb, nbench, merges = m2
                        ns = GameState(
                            level=state.level,
                            gold=state.gold + refund - info.cost,
                            board=nb,
                            bench=nbench,
                            stage=state.stage,
                            hp=state.hp,
                            streak=state.streak,
                            core_targets=state.core_targets,
                            flex_targets=state.flex_targets,
                            max_bench=state.max_bench,
                        )
                        sc = score_state(ns, self.catalog, w)["total"]
                        if sc > base_score + 1e-6:
                            actions.append(
                                ActionCandidate(
                                    kind="SELL_BUY",
                                    score=sc,
                                    delta=sc - base_score,
                                    shop_slot=si,
                                    bench_idx=bi,
                                    unit_name=bu.name,
                                    target_name=info.name,
                                    bench_key=bu.slot_key,
                                    note="merge_replace" if merges else "replace_full_bench",
                                )
                            )

            # B3. 純賣牌（解滿席擁擠或湊 10/20/30/40/50 利息）
            seen_pure_sell: set[tuple] = set()
            for bi, bu in enumerate(state.bench):
                if not bu.name and not allow_sell_unknown:
                    continue
                bsig = (bu.name, bu.star, bu.items)
                if bsig in seen_pure_sell:
                    continue
                seen_pure_sell.add(bsig)
                refund = sell_value(unit_cost(bu, self.catalog), bu.star)
                nbench = state.bench[:bi] + state.bench[bi + 1:]
                ns = GameState(
                    level=state.level,
                    gold=state.gold + refund,
                    board=state.board,
                    bench=nbench,
                    stage=state.stage,
                    hp=state.hp,
                    streak=state.streak,
                    core_targets=state.core_targets,
                    flex_targets=state.flex_targets,
                    max_bench=state.max_bench,
                )
                sc = score_state(ns, self.catalog, w)["total"]
                if sc > base_score + 1e-6:
                    actions.append(
                        ActionCandidate(
                            kind="SELL",
                            score=sc,
                            delta=sc - base_score,
                            bench_idx=bi,
                            unit_name=bu.name,
                            bench_key=bu.slot_key,
                            note="free_or_econ",
                        )
                    )

            # B4. F_LEVEL（Lv10 自動停用）
            if state.level < MAX_LEVEL and state.gold >= 4:
                lv_delta = self._level_up_delta(state, w, base_score)
                actions.append(
                    ActionCandidate(
                        kind="F_LEVEL",
                        score=base_score + lv_delta,
                        delta=lv_delta,
                        note="xp_progress",
                    )
                )

            # B5. D_REROLL（精確 5 格商店期望淨收益；扣除刷掉當前商店好牌的機會成本）
            if state.gold >= 2:
                best_shop_delta = max(
                    (a.delta for a in actions if a.kind in ("BUY", "SELL_BUY") and a.delta > 0.0),
                    default=0.0,
                )
                roll_delta = self._marginal_roll_ev(state, w, base_score) - best_shop_delta
                actions.append(
                    ActionCandidate(
                        kind="D_REROLL",
                        score=base_score + roll_delta,
                        delta=roll_delta,
                        note="ev_reroll",
                    )
                )

        if action_biases:
            nudged: list[ActionCandidate] = []
            for a in actions:
                bkey = (
                    "BUY" if a.kind in ("BUY", "SELL_BUY")
                    else "BOARD" if a.kind in ("DEPLOY", "SWAP")
                    else a.kind
                )
                bias = float(action_biases.get(bkey, 0.0))
                if bias:
                    nudged.append(
                        ActionCandidate(
                            kind=a.kind,
                            score=a.score + bias,
                            delta=a.delta + bias,
                            shop_slot=a.shop_slot,
                            bench_idx=a.bench_idx,
                            board_idx=a.board_idx,
                            unit_name=a.unit_name,
                            target_name=a.target_name,
                            bench_key=a.bench_key,
                            board_key=a.board_key,
                            note=a.note,
                        )
                    )
                else:
                    nudged.append(a)
            actions = nudged
        actions.sort(key=lambda a: (a.delta, a.kind == "WAIT"), reverse=True)
        return actions

    def best_action(
        self,
        state: GameState,
        weights: StrategyWeights | None = None,
        **kwargs,
    ) -> ActionCandidate:
        return self.evaluate_actions(state, weights, **kwargs)[0]

    def choose_economy_action(
        self,
        state: GameState,
        weights: StrategyWeights | None = None,
        *,
        allow_sell_unknown: bool = False,
    ) -> ActionCandidate:
        return self.best_action(
            state,
            weights,
            include_board_moves=False,
            include_economy=True,
            allow_sell_unknown=allow_sell_unknown,
        )

    def choose_board_action(
        self,
        state: GameState,
        weights: StrategyWeights | None = None,
    ) -> ActionCandidate:
        return self.best_action(
            state,
            weights,
            include_board_moves=True,
            include_economy=False,
        )
