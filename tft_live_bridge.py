"""實戰橋接層：將離線演化出的 CommanderFly + UnifiedEvaluator 接進 pc_tft_fly_v3_yolo.py（步驟 3）。

設計原則：
1. 完整沿用既有 BoardPlan 的座標、像素驗證、裝備合成與 RecycleTrial 回收流程。
2. 所有決策（上棋、替換、買牌、滿席賣換買、湊息賣牌、升等、D 牌）統一由 UnifiedEvaluator 評分。
3. 動態策略權重與 FLYLOCK 3D 24 維神經活化直接由 commander_best.npz 提供。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from typing import Iterable, Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np

from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import (
    ActionCandidate,
    Catalog,
    GameState,
    MAX_LEVEL,
    StrategyWeights,
    UnifiedEvaluator,
    UnitState,
)


@dataclass(frozen=True)
class LiveDecision:
    act_code: str
    neural_24: list[float]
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


class LiveCommanderBridge:
    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        source_path: Path | str | None = None,
        commander_path: Path | str | None = None,
        catalog: Catalog | None = None,
        commander: Optional[CommanderFly] = None,
    ):
        root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        src = Path(source_path) if source_path else (root / "choko_s19_source.json")
        cmd_file = Path(commander_path) if commander_path else (root / "commander_best.npz")

        self.catalog = catalog if catalog is not None else Catalog.from_source_file(src)
        self.evaluator = UnifiedEvaluator(self.catalog)
        self.commander: Optional[CommanderFly] = commander
        self.commander_path: Path = cmd_file

        if self.commander is None and cmd_file.exists():
            try:
                self.commander = CommanderFly.load(cmd_file)
                print(
                    f"[指揮官] 已載入離線演化冠軍 {cmd_file.name} "
                    f"(Gen {self.commander.gen}, 驗證適應度 {self.commander.fitness:+.2f})"
                )
            except Exception as exc:
                print(f"[指揮官] 載入 {cmd_file.name} 失敗（{exc}），改用預設統一評分權重")
                self.commander = None
        elif self.commander is None:
            print("[指揮官] 未偵測到 commander_best.npz，使用預設統一評分權重")

        self.last_level: int = 1
        self.last_hp: Optional[int] = None
        self.last_stage: Optional[str] = None
        self.pvp_wins: int = 0
        self.pvp_total: int = 0
        self.sell_failed_slots: set[int] = set()
        self.failed_shop_slots: set[int] = set()
        self.last_weights: StrategyWeights = StrategyWeights()
        self.last_action_biases: dict[str, float] = {}
        self.last_neural_24: list[float] = [0.2] * 24

    def persist_commander(self, reason: str = "持續學習") -> None:
        if self.commander is None:
            return
        try:
            bak = self.commander_path.with_name(self.commander_path.stem + ".backup.npz")
            if self.commander_path.exists() and not bak.exists():
                shutil.copy2(self.commander_path, bak)
            self.commander.save(self.commander_path)
            print(f"[指揮官][持續學習] 已自動存檔至 {self.commander_path.name}（{reason}，累計微調 {getattr(self.commander, 'online_updates', 0)} 次）")
        except Exception as exc:
            print(f"[指揮官][持續學習] 存檔失敗：{exc}")

    def reset_match(self) -> None:
        if self.pvp_total > 0 and self.commander is not None:
            self.persist_commander(f"完賽存檔 勝場={self.pvp_wins}/{self.pvp_total}")
        self.last_level = 1
        self.last_hp = None
        self.last_stage = None
        self.pvp_wins = 0
        self.pvp_total = 0
        self.sell_failed_slots.clear()
        self.failed_shop_slots.clear()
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
                    if self.commander is not None and hasattr(self.commander, "online_learn"):
                        self.commander.online_learn(0.25)
                else:
                    drop = self.last_hp - hp
                    if 0 < drop <= 40 and self.commander is not None and hasattr(self.commander, "online_learn"):
                        self.commander.online_learn(-min(1.0, drop / 12.0))
                if self.pvp_total % 4 == 0:
                    self.persist_commander(f"對局中第 {self.pvp_total} 回合")
            self.last_stage = stage
            self.sell_failed_slots.clear()
            self.failed_shop_slots.clear()
        if hp is not None and 0 < hp <= 100:
            self.last_hp = int(hp)

    @property
    def recent_win_rate(self) -> float:
        return self.pvp_wins / float(self.pvp_total) if self.pvp_total > 0 else 0.5

    def sync_level(self, observed_level: Optional[int], board_len: int) -> int:
        if observed_level is not None and 1 <= int(observed_level) <= MAX_LEVEL:
            self.last_level = max(self.last_level, int(observed_level))
        return max(self.last_level, min(MAX_LEVEL, max(1, int(board_len))))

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
            weights, raw_mbon, neural_24 = self.commander.forward(pn)
            self.last_action_biases = self.commander.action_biases_from_raw(raw_mbon)
        else:
            weights = StrategyWeights()
            self.last_action_biases = {}
            pn_vis = np.clip(pn.reshape(8, 3).max(axis=1) * 1.15, 0.12, 1.0)
            neural_24 = np.concatenate([pn_vis, np.full(16, 0.35, dtype=np.float32)]).tolist()
        self.last_weights = weights
        self.last_neural_24 = neural_24
        return weights, neural_24

    def pulse(self, gold: Optional[int] = None, hp: Optional[int] = None, stage: str = "") -> list[float]:
        """非決策畫面時回傳指揮官真實神經活化，供 FLYLOCK 儀表板顯示。"""
        if self.commander is None:
            return list(self.last_neural_24)
        st = GameState(
            level=self.last_level,
            gold=max(0, int(gold or 0)),
            stage=stage or (self.last_stage or ""),
            hp=hp if hp is not None else self.last_hp,
        )
        pn = extract_macro_pn(st, self.catalog, recent_win_rate=self.recent_win_rate)
        self.last_neural_24 = self.commander.activity(pn)
        return self.last_neural_24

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
        """以統一評分決定 BENCH / POSITION / SWAP / EQUIP，回傳與 BoardPlan.plan() 完全相容的 tuple。"""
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
        weights, _ = self.infer_weights(state, locked=bool(state.all_targets()))
        board_actions = self.evaluator.evaluate_actions(
            state,
            weights,
            include_board_moves=True,
            include_economy=False,
            min_swap_delta=0.65,
        )

        front = [p for p in board if p[1] < 475]
        back = [p for p in board if p[1] >= 475]

        def front_target():
            for x in (957, 1080, 836, 1195, 722, 1305, 607):
                if all(abs(x - u) > 85 for u, _ in front):
                    return (x, 441)
            return None

        front_dest = front_target()

        # 1. 上棋（DEPLOY）：由統一評分選出最高戰力＋真實羈絆＋不重複的備戰席單位
        if len(board) < safe_level and open_space and used.count("BENCH") < 2:
            for cand in board_actions:
                if cand.kind != "DEPLOY" or cand.bench_key is None:
                    continue
                bx, by = cand.bench_key
                bslot_i = _bench_slot_index(bx)
                if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(board_plan, "bench_failed_slots", ()):
                    continue
                name = board_plan.known.get(bx)
                if not board_plan.can_fit(name, safe_level, board):
                    continue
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
                if place_dest:
                    return "BENCH", (bx, by + 47), place_dest, len(board)

        # 2. 前排近戰補位（POSITION）
        melee_back = [
            p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
        ]
        if len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
            x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
            return "POSITION", (x, y + 48), front_dest, len(front)

        # 3. 滿人口替換（SWAP）：自動換掉場上重複棋／弱過渡棋，保護已穿裝主力
        if (
            len(board) == safe_level
            and not board_plan.pending_pair
            and used.count("SWAP") < 1
        ):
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

        # 4. 裝備合成與穿戴（沿用 BoardPlan.equip）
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
        """統一評分決定本拍經濟動作（SHOP_1..5 / SELL / F_LEVEL / D_REROLL / WAIT）。"""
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

        bought_slots = _shop_slots_bought_since_roll(used)
        total_buys = sum(code.startswith("SHOP_") for code in used)
        sell_limit = 2 if (gold >= 50 or len(bench) >= 9) else 1
        sells_done = used.count("SELL")
        sell_misses = used.count("SELL_MISS")
        can_sell = allow_sell and sells_done < sell_limit and sell_misses < 2
        bench_full = len(bench) >= 9 or bool(getattr(board_plan, "blocked", False))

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