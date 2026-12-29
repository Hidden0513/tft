import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

import tft_runtime  # noqa: F401
import numpy as np

from tft_evaluator import GameState, UnitState
from tft_live_bridge import LiveCommanderBridge
from tft_ppo_brain import PPOBrain
from tft_ppo_env import A_BUY, A_END, A_LEVEL, A_REROLL, A_SELL_BENCH, N_ACTIONS, Shared, TFTEnv
from tft_ppo_train import parse_scale_range
from tft_think_engine import ThinkEngine, compute_survival_urgency


class TestThinkEngineStageB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()
        cls.brain = PPOBrain(cls.shared.obs_dim, N_ACTIONS)
        cls.brain.eval()

    def _pick_two_distinct_comps(self, engine: ThinkEngine):
        self.assertGreaterEqual(len(engine.comps), 3)
        comp_a = engine.comps[0]
        comp_b = next(
            c for c in engine.comps[1:]
            if len(c.core - comp_a.core - comp_a.flex) >= 2
        )
        return comp_a, comp_b

    def test_upgrade_search_needs_money_space_and_real_shop_odds(self):
        from dataclasses import replace
        engine = ThinkEngine(self.shared.catalog, ppo_brain=self.brain, ppo_shared=self.shared, device="cpu")
        hero = UnitState(name="蓋倫", star=1)
        state = GameState(level=10, gold=120, board=(hero,), stage="6-1")
        odds = {hero.name:.02}
        self.assertGreater(engine._upgrade_options(state, odds, 50)[hero.name], 0)
        self.assertFalse(engine._upgrade_options(state, {}, 50))
        self.assertFalse(engine._upgrade_options(state, odds, 1))
        self.assertFalse(engine._upgrade_options(replace(state, bench=(hero,)), odds, 50))
        self.assertFalse(engine._upgrade_options(replace(state, bench=(UnitState(name="柔依"),)*9), odds, 50))

    def test_1_flexible_top3_routes_and_stage4_smooth_pivot(self):
        engine = ThinkEngine(
            self.shared.catalog,
            ppo_brain=self.brain,
            ppo_shared=self.shared,
            device="cpu",
            autonomous=False,
        )
        comp_a, comp_b = self._pick_two_distinct_comps(engine)
        a_cores = sorted(comp_a.core, key=lambda n: self.shared.catalog.get(n).cost if self.shared.catalog.get(n) else 2)
        b_unique_cores = sorted(
            comp_b.core - comp_a.core - comp_a.flex,
            key=lambda n: self.shared.catalog.get(n).cost if self.shared.catalog.get(n) else 3,
            reverse=True,
        )

        # 2-3 前期：僅持有 comp_a 的 2 張低費 1★，必須保留 Top-3 多線彈性，絕不 100% 死鎖單陣
        st_early = GameState(
            level=4,
            gold=18,
            board=(
                UnitState(name=a_cores[0], star=1),
                UnitState(name=a_cores[1], star=1),
            ),
            bench=(),
            shop=(a_cores[0], b_unique_cores[0], None, None, None),
            stage="2-3",
            hp=92,
        )
        routes_early = engine.update_comp_routes(st_early)
        self.assertEqual(len(routes_early), 3)
        self.assertEqual(routes_early[0].name, comp_a.name)
        self.assertLess(routes_early[0].weight, 0.85)
        self.assertGreater(routes_early[1].weight, 0.10)

        # 匯出的動態目標池應同時涵蓋副線候選，不鎖死買牌空間
        c_set, f_set = engine.dynamic_target_sets()
        self.assertTrue(comp_a.core.issubset(c_set))
        if routes_early[1].weight >= 0.22:
            self.assertTrue(routes_early[1].core.issubset(c_set | f_set))

        # 4-1 中後期：抽到 comp_b 的高費 2★ 雙核心並配戴裝備，應自動平滑轉陣切換主線
        st_stage4 = GameState(
            level=7,
            gold=32,
            board=(
                UnitState(name=a_cores[0], star=1),
                UnitState(name=b_unique_cores[0], star=2, items=2),
                UnitState(name=b_unique_cores[1], star=2, items=1),
            ),
            bench=(),
            shop=(b_unique_cores[0], None, None, None, None),
            stage="4-1",
            hp=68,
        )
        routes_stage4 = engine.update_comp_routes(st_stage4, component_ids=(1, 4, 8))
        self.assertEqual(routes_stage4[0].name, comp_b.name)
        self.assertGreaterEqual(engine.memory.pivot_count, 1)

    def test_2_high_urgency_breaks_50g_interest_to_level_or_reroll(self):
        engine = ThinkEngine(
            self.shared.catalog,
            ppo_brain=self.brain,
            ppo_shared=self.shared,
            device="cpu",
        )

        # 連續 2 回合掉血 >= 10 或 4 階段 HP <= 45 皆須觸發高 urgency
        u_low_hp = compute_survival_urgency("4-2", 34, recent_hp_drops=(6,))
        u_bleeding = compute_survival_urgency("3-6", 56, recent_hp_drops=(12, 11))
        self.assertGreaterEqual(u_low_hp, 0.74)
        self.assertGreaterEqual(u_bleeding, 0.78)

        c_names = self.shared.champ_names
        # 情境 A：4-2 殘血 HP=30、金幣=50、等級落後 (Lv6 < 標準 Lv8) 且備戰有棋可上 -> 打破 50 息執行 F_LEVEL 或 D_REROLL
        st_need_lv = GameState(
            level=6,
            gold=50,
            xp=16,
            board=tuple(UnitState(name=c_names[i], star=1) for i in range(6)),
            bench=(UnitState(name=c_names[6], star=2), UnitState(name=c_names[0], star=1)),
            shop=(None, None, None, None, None),
            stage="4-2",
            hp=30,
            streak=-3,
        )
        res_floor, _ = engine.compute_budget_reserve(st_need_lv)
        self.assertLessEqual(res_floor, 10)

        mask_lv = np.zeros(N_ACTIONS, dtype=bool)
        mask_lv[A_END] = True
        mask_lv[A_LEVEL] = True
        mask_lv[A_REROLL] = True
        rec_a, _ = engine.deliberate_economy(st_need_lv, used=(), legal_mask=mask_lv)
        self.assertIn(rec_a.act_code, {"F_LEVEL", "D_REROLL"})
        self.assertLess(rec_a.expected_gold, 50)

        # 情境 B：4-2 殘血 HP=28、金幣=50、已達 Lv8 但場上多為 1★ 聽牌對子 -> 打破 50 息主動 D_REROLL 搜二星鎖血
        st_need_roll = GameState(
            level=8,
            gold=50,
            xp=0,
            board=tuple(UnitState(name=c_names[i], star=1) for i in range(8)),
            bench=(UnitState(name=c_names[0], star=1), UnitState(name=c_names[1], star=1)),
            shop=(None, None, None, None, None),
            stage="4-2",
            hp=28,
            streak=-4,
        )
        mask_roll = np.zeros(N_ACTIONS, dtype=bool)
        mask_roll[A_END] = True
        mask_roll[A_REROLL] = True
        rec_b, _ = engine.deliberate_economy(st_need_roll, used=(), legal_mask=mask_roll)
        self.assertEqual(rec_b.act_code, "D_REROLL")
        self.assertEqual(rec_b.expected_gold, 48)

    def test_3_unified_valuation_clears_junk_without_selling_pairs_or_cores(self):
        engine = ThinkEngine(
            self.shared.catalog,
            ppo_brain=self.brain,
            ppo_shared=self.shared,
            device="cpu",
        )
        comp_a = engine.comps[0]
        core_units = list(comp_a.core)
        board_units = (
            UnitState(name=core_units[0], star=2, items=2),
            UnitState(name=core_units[1], star=2, items=1),
            UnitState(name=core_units[2 % len(core_units)], star=2),
        )

        # 挑出完全不在 Top-3 路線核心/彈性池內的無關 1 費雜牌
        probe_state = GameState(level=6, gold=29, board=board_units, stage="3-5", hp=76)
        routes = engine.update_comp_routes(probe_state)
        route_all_units = set().union(*(r.core | r.flex for r in routes))
        off_route_pool = [
            c.name
            for c in self.shared.catalog.champs.values()
            if c.name not in route_all_units and c.cost <= 2
        ]
        self.assertGreaterEqual(len(off_route_pool), 6)

        core_bench_u = core_units[-1]
        pair_u = off_route_pool[0]
        item_u = off_route_pool[1]
        two_star_u = off_route_pool[2]
        junk_units = off_route_pool[3:7]

        bench = (
            UnitState(name=core_bench_u, star=1),          # idx 0: 主線核心（不可清倉）
            UnitState(name=pair_u, star=1),                # idx 1: 對子第 1 張（不可清倉）
            UnitState(name=pair_u, star=1),                # idx 2: 對子第 2 張（不可清倉）
            UnitState(name=item_u, star=1, items=1),       # idx 3: 帶裝過渡（不可清倉）
            UnitState(name=two_star_u, star=2),            # idx 4: 已升二星（不可清倉）
            UnitState(name=junk_units[0], star=1),         # idx 5: 無關 1★ 爛牌（應入列）
            UnitState(name=junk_units[1], star=1),         # idx 6: 無關 1★ 爛牌（應入列）
            UnitState(name=junk_units[2], star=1),         # idx 7: 無關 1★ 爛牌（應入列）
            UnitState(name=junk_units[3], star=1),         # idx 8: 無關 1★ 爛牌（應入列）
        )
        full_state = GameState(
            level=6,
            gold=29,
            board=board_units,
            bench=bench,
            shop=(core_units[0], None, None, None, None),
            stage="3-5",
            hp=76,
        )
        engine.update_comp_routes(full_state)
        clearance = engine.get_clearance_queue(full_state)
        clear_indices = [v.index for v in clearance]
        self.assertTrue(len(clear_indices) >= 2)
        for protected_idx in (0, 1, 2, 3, 4):
            self.assertNotIn(protected_idx, clear_indices)
        for idx in clear_indices:
            self.assertIn(idx, {5, 6, 7, 8})

        # 滿席 9/9 且商店有核心牌、金幣 29 賣牌可湊 30 利息並騰位 -> 應輸出 SELL 且只賣爛牌格
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[A_END] = True
        for bi in range(9):
            mask[A_SELL_BENCH + bi] = True
        rec, _ = engine.deliberate_economy(full_state, used=(), legal_mask=mask)
        self.assertEqual(rec.act_code, "SELL")
        self.assertIn(rec.sell_bench_idx, {5, 6, 7, 8})

    def test_4_background_deliberation_outputs_24576_activity_and_summary(self):
        engine = ThinkEngine(
            self.shared.catalog,
            ppo_brain=self.brain,
            ppo_shared=self.shared,
            device="cpu",
        )
        c_names = self.shared.champ_names
        st = GameState(
            level=6,
            gold=34,
            board=(UnitState(name=c_names[0], star=2), UnitState(name=c_names[1], star=1)),
            bench=(UnitState(name=c_names[2], star=1),),
            shop=(c_names[0], c_names[3], None, None, None),
            stage="3-3",
            hp=72,
        )
        vec1, summary1 = engine.background_deliberate(st, force=True)
        vec2, summary2 = engine.background_deliberate(st, force=True)

        self.assertEqual(len(vec1), 24576)
        self.assertTrue(all(0.03 <= v <= 1.0 for v in vec1))
        self.assertGreater(sum(1 for v in vec1 if v > 0.15), 200)
        self.assertTrue(summary1["deliberating"])
        self.assertEqual(len(summary1["top_routes"]), 3)
        self.assertIn("背景推演", summary1["reason"])
        self.assertNotEqual(summary1["reason"], summary2["reason"])
        self.assertEqual(len(vec2), 24576)

    def test_5_live_bridge_think_mode_and_curriculum_flags(self):
        self.assertEqual(parse_scale_range("1.10,1.30"), (1.10, 1.30))
        self.assertEqual(parse_scale_range("1.25"), (1.25, 1.25))

        env_curr = TFTEnv(
            self.shared,
            seed=99,
            opponent_scale_range=(1.10, 1.30),
            low_hp_drill_prob=1.0,
        )
        self.assertGreaterEqual(env_curr.opponent_scale, 1.10)
        self.assertLessEqual(env_curr.opponent_scale, 1.30)
        while not env_curr.done:
            env_curr.step(A_END)
        self.assertTrue(env_curr._low_hp_drill_applied)
        self.assertIn(env_curr.result["rank"], range(1, 9))

        with tempfile.TemporaryDirectory() as td:
            bridge = LiveCommanderBridge(
                brain="ppo",
                device="cpu",
                think_mode=True,
                ppo_brain=self.brain,
                ppo_path=Path(td) / "isolated_ppo.pt",
            )
            self.assertTrue(bridge.think_mode)
            bridge.on_stage_change("4-1", 65)
            bridge.on_stage_change("4-2", 52)
            bridge.on_stage_change("4-3", 38)
            self.assertGreaterEqual(bridge.think_engine.memory.urgency, 0.74)

            c1, c2 = self.shared.champ_names[0], self.shared.champ_names[1]
            chosen_comp = []
            mock_bp = SimpleNamespace(
                roles={(607, 441): c1},
                known={408: c2},
                itemized=set(),
                targets=set(),
                ghost_bench_slots=set(),
                bench_failed_slots=set(),
                swap_failed=set(),
                merge_failed=set(),
                blocked=False,
                pending_pair=False,
                observed_stage="4-3",
                stats={
                    c1: {"cost": 2, "range": 1, "slots": 1},
                    c2: {"cost": 3, "range": 4, "slots": 1},
                },
                guide=SimpleNamespace(
                    position=lambda name, lv: None,
                    choose=lambda comp_name: chosen_comp.append(comp_name),
                ),
                can_fit=lambda name, lv, bd: len(bd) < lv,
                equip=lambda frame, bd, strict=False: None,
                components=lambda frame: [(1, (32, 277)), (4, (32, 330))],
            )
            plan = bridge.choose_board_plan(
                mock_bp,
                np.zeros((10, 10, 3), dtype=np.uint8),
                level=6,
                used=[],
                board_positions=[(607, 441)],
                bench_positions=[(408, 700)],
                has_open_space=True,
                stage="4-3",
                hp=38,
                gold=50,
                shop_names=[c1, c2, None, None, None],
                allow_equip=False,
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan[0], "BENCH")
            self.assertTrue(len(mock_bp.targets) > 0)
            self.assertTrue(len(chosen_comp) >= 1)

            pulse_vec = bridge.pulse(gold=50, hp=38, stage="4-3")
            self.assertEqual(len(pulse_vec), 24576)
            self.assertTrue(bridge.last_think_summary["deliberating"])


    def test_ranked_session_and_lv6_unstick(self):
        import numpy as np
        from pc_tft_fly_v3_yolo import ACT_IDX, match_choices
        from tft_auto_queue import NormalSession
        from tft_evaluator import GameState, UnitState
        from tft_ppo_env import A_END, A_LEVEL, A_REROLL, A_SELL_BENCH, N_ACTIONS

        rs = NormalSession(queue_mode="ranked")
        b = {"left": 0, "top": 0, "width": 2560, "height": 1440}
        self.assertIsNone(rs.arm("TFT \u7a4d\u5206\u5c0d\u6230\u914d\u5c0d\u5927\u5ef3", {"\u958b\u59cb": (2303, 1330)}, b, 1.0))
        hit = rs.arm("TFT \u7a4d\u5206\u5c0d\u6230\u914d\u5c0d\u5927\u5ef3", {"\u958b\u59cb": (2303, 1330)}, b, 2.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], "\u958b\u59cb")
        rs.state = "queued"
        rs.until = 0.0
        self.assertIsNone(rs.arm("TFT \u7a4d\u5206\u6230\u7e3e", {"\u518d\u4f86\u4e00\u5834": (2295, 1329)}, b, 10.0))
        hit2 = rs.arm("TFT \u7a4d\u5206\u6230\u7e3e", {"\u518d\u4f86\u4e00\u5834": (2295, 1329)}, b, 11.0)
        self.assertIsNotNone(hit2)
        self.assertEqual(hit2[0], "\u518d\u4f86\u4e00\u5834")

        valid = np.ones(len(ACT_IDX), dtype=float)
        coach = np.zeros(len(ACT_IDX), dtype=float)
        dets = {"augment_card": [(0.28, 0.49, 0.45), (0.50, 0.49, 0.42)], "carousel_unit": []}
        ch = match_choices(valid, coach, "3-2", [], None, 80, ["", "", "", "", ""], dets)
        self.assertEqual(ch[ACT_IDX["AUGMENT"]], 1.0)
        self.assertEqual(ch[ACT_IDX["WAIT"]], 0.0)

        from tft_ppo_env import Shared
        cat = getattr(self, "catalog", None) or (self.shared.catalog if hasattr(self, "shared") else Shared().catalog)
        engine = ThinkEngine(cat, device="cpu")
        names = list(cat.champs.keys())
        board = tuple(UnitState(name=names[i], star=1) for i in range(6))
        bench = tuple(UnitState(name=names[i % 4], star=1) for i in range(9))
        st = GameState(stage="4-1", hp=52, gold=110, level=6, xp=0, board=board, bench=bench, shop=(None,)*5)
        engine.update_comp_routes(st)
        self.assertGreater(len(engine.get_clearance_queue(st)), 0)
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[A_END] = mask[A_LEVEL] = mask[A_REROLL] = True
        for bi in range(9):
            mask[A_SELL_BENCH + bi] = True
        rec, _ = engine.deliberate_economy(st, used=(), legal_mask=mask)
        self.assertIn(rec.act_code, ("F_LEVEL", "SELL", "D_REROLL"))


if __name__ == "__main__":
    unittest.main()
