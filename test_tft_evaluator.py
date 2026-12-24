import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from tft_evaluator import (
    Catalog,
    ChampInfo,
    GameState,
    StrategyWeights,
    UnifiedEvaluator,
    UnitState,
    score_state,
    trait_counts,
    trait_tier_score,
)


def make_mock_catalog() -> Catalog:
    champs = {
        "甲": ChampInfo("甲", "A", cost=1, traits=("T1", "T2")),
        "乙": ChampInfo("乙", "B", cost=1, traits=("T1", "T3")),
        "丙": ChampInfo("丙", "C", cost=2, traits=("T1", "T4")),
        "丁": ChampInfo("丁", "D", cost=2, traits=("T2", "T3")),
        "戊": ChampInfo("戊", "E", cost=3, traits=("T1", "T5")),
        "己": ChampInfo("己", "F", cost=3, traits=("T2", "T5")),
        "庚": ChampInfo("庚", "G", cost=4, traits=("T3", "T5")),
        "辛": ChampInfo("辛", "H", cost=4, traits=("T4", "T5")),
        "壬": ChampInfo("壬", "I", cost=5, traits=("T1", "T4")),
        "廢1": ChampInfo("廢1", "J1", cost=1, traits=("X",)),
        "廢2": ChampInfo("廢2", "J2", cost=2, traits=("Y",)),
        "廢3": ChampInfo("廢3", "J3", cost=3, traits=("Z",)),
        "廢4": ChampInfo("廢4", "J4", cost=4, traits=("W",)),
    }
    bps = {
        "T1": (3, 5, 7),
        "T2": (2, 4),
        "T3": (2, 4),
        "T4": (2, 4),
        "T5": (2, 4),
        "X": (3, 5),
        "Y": (3, 5),
        "Z": (3, 5),
        "W": (3, 5),
    }
    return Catalog(champs, trait_breakpoints=bps)


class TestUnifiedEvaluator(unittest.TestCase):
    def setUp(self):
        self.cat = make_mock_catalog()
        self.ev = UnifiedEvaluator(self.cat)
        self.w = StrategyWeights()

    def test_real_choko_source_if_present(self):
        src = Path(__file__).with_name("choko_s19_source.json")
        if not src.exists():
            self.skipTest("無 choko_s19_source.json")
        cat = Catalog.from_source_file(src)
        self.assertGreater(len(cat.champs), 30)
        self.assertGreater(len(cat.trait_breakpoints), 20)
        self.assertIn("IonicSpark", cat.trait_breakpoints)
        self.assertEqual(cat.trait_breakpoints["IonicSpark"], (3, 5, 7, 10))

    def test_trait_counts_dedup_and_breakpoints(self):
        cnt = trait_counts(["甲", "甲", "乙"], self.cat)
        self.assertEqual(cnt["T1"], 2)  # 重複甲只計 1 次
        s1 = trait_tier_score(1, (3, 5, 7))
        s2 = trait_tier_score(2, (3, 5, 7))
        s3 = trait_tier_score(3, (3, 5, 7))
        self.assertLess(s1, s2)
        self.assertGreater(s3 - s2, 1.5)  # 真正觸發 3 羈絆需明顯跳升

    def test_no_duplicate_deploy_over_unique_and_still_fills_empty_slot(self):
        # 情況 1：板上有空位，只有重複棋時仍應上場避免少打多
        only_dup = GameState(
            level=2,
            gold=10,
            board=(UnitState("甲"),),
            bench=(UnitState("甲"),),
            stage="2-1",
            hp=100,
        )
        act_dup = self.ev.choose_board_action(only_dup, self.w)
        self.assertEqual(act_dup.kind, "DEPLOY")

        # 情況 2：同時有重複甲與不重複乙，應優先上乙（不重複且湊羈絆）
        choice_state = GameState(
            level=2,
            gold=10,
            board=(UnitState("甲"),),
            bench=(UnitState("甲"), UnitState("乙")),
            stage="2-1",
            hp=100,
        )
        act = self.ev.choose_board_action(choice_state, self.w)
        self.assertEqual(act.kind, "DEPLOY")
        self.assertEqual(act.unit_name, "乙")

        # 情況 3：滿人口時，備戰席不重複乙應替換場上重複甲
        swap_state = GameState(
            level=2,
            gold=10,
            board=(UnitState("甲"), UnitState("甲")),
            bench=(UnitState("乙"),),
            stage="2-1",
            hp=100,
        )
        swap_act = self.ev.choose_board_action(swap_state, self.w)
        self.assertEqual(swap_act.kind, "SWAP")
        self.assertEqual(swap_act.unit_name, "乙")

    def test_full_bench_sell_buy_beats_deadlock_even_with_3cost_and_pairs(self):
        # 9/9 備戰席全是 3 費/4 費非目標，含對子，商店出現核心牌「戊」
        bench = (
            UnitState("廢3"),
            UnitState("廢4"), UnitState("廢4"),
            UnitState("廢2"), UnitState("廢2"),
            UnitState("廢1"), UnitState("廢1"),
            UnitState("廢3", star=2), UnitState("廢4", star=2),
        )
        state = GameState(
            level=7,
            gold=54,
            board=(
                UnitState("甲"), UnitState("乙"), UnitState("丙"), UnitState("丁"),
                UnitState("己"), UnitState("庚"), UnitState("辛"),
            ),
            bench=bench,
            shop=("戊", None, None, None, None),
            stage="4-1",
            hp=60,
            core_targets=frozenset({"戊", "己", "庚"}),
        )
        act = self.ev.choose_economy_action(state, self.w)
        self.assertIn(act.kind, ("SELL_BUY", "F_LEVEL"))
        if act.kind == "SELL_BUY":
            self.assertEqual(act.target_name, "戊")
        # 應優先賣單張「廢3」或低價值，保留 4 費對子（若有更好的單張）
        if act.kind == "SELL_BUY":
            self.assertIn(act.unit_name, {"廢1", "廢2", "廢3"})

    def test_full_bench_pure_sell_clears_junk(self):
        bench = (UnitState("廢1"),) * 9
        state = GameState(
            level=6,
            gold=62,
            board=(UnitState("甲"), UnitState("乙"), UnitState("丙")),
            bench=bench,
            shop=(None, None, None, None, None),
            stage="3-5",
            hp=75,
        )
        act = self.ev.choose_economy_action(state, self.w)
        self.assertIn(act.kind, {"SELL", "F_LEVEL", "D_REROLL"})
        self.assertNotEqual(act.kind, "WAIT")

    def test_merge_buy_allowed_on_full_bench(self):
        bench = (UnitState("甲"), UnitState("甲")) + (UnitState("廢1"),) * 7
        state = GameState(
            level=5,
            gold=50,
            board=(UnitState("丙"),),
            bench=bench,
            shop=("甲", None, None, None, None),
            stage="3-2",
            hp=80,
            core_targets=frozenset({"甲"}),
        )
        act = self.ev.choose_economy_action(state, self.w)
        self.assertEqual(act.kind, "BUY")
        self.assertEqual(act.note, "merge_buy")

    def test_no_gold_hoarding_above_50_and_respects_lv10_cap(self):
        # 120 金、Lv7、無目標牌在商店 -> 絕不能選擇 WAIT
        rich = GameState(
            level=7,
            gold=120,
            board=(UnitState("甲"), UnitState("乙"), UnitState("丙")),
            bench=(),
            shop=("廢1", "廢1", "廢2", None, None),
            stage="4-5",
            hp=65,
            core_targets=frozenset({"戊", "己", "庚"}),
        )
        act = self.ev.choose_economy_action(rich, self.w)
        self.assertIn(act.kind, {"D_REROLL", "F_LEVEL"})

        # Lv10 時禁止出現 F_LEVEL，但仍會花超額金幣 D 牌找核心
        lv10 = GameState(
            level=10,
            gold=120,
            board=(UnitState("甲"), UnitState("乙"), UnitState("丙")),
            bench=(),
            shop=(None, None, None, None, None),
            stage="6-1",
            hp=55,
            core_targets=frozenset({"戊", "己", "庚", "壬"}),
        )
        acts = self.ev.evaluate_actions(lv10, self.w, include_board_moves=False)
        self.assertNotIn("F_LEVEL", [a.kind for a in acts])
        self.assertEqual(acts[0].kind, "D_REROLL")

    def test_holds_50_gold_when_healthy_and_low_ev(self):
        state = GameState(
            level=6,
            gold=50,
            board=(
                UnitState("戊", star=2), UnitState("己", star=2), UnitState("丙", star=2),
                UnitState("甲", star=2), UnitState("乙", star=2), UnitState("丁", star=2),
            ),
            bench=(),
            shop=("廢1", "廢1", "廢2", None, None),
            stage="3-5",
            hp=95,
            core_targets=frozenset({"戊", "己"}),
        )
        act = self.ev.choose_economy_action(state, self.w)
        self.assertEqual(act.kind, "WAIT")

    def test_shop_target_beats_blind_reroll(self):
        state = GameState(
            level=7,
            gold=64,
            board=(UnitState("甲"), UnitState("乙")),
            bench=(),
            shop=("戊", "廢1", "廢2", None, None),
            stage="4-1",
            hp=70,
            core_targets=frozenset({"戊", "己", "庚"}),
        )
        act = self.ev.choose_economy_action(state, self.w)
        self.assertEqual(act.kind, "BUY")
        self.assertEqual(act.unit_name, "戊")

    def test_sells_junk_to_hit_interest_but_keeps_core(self):
        # 19 金 + 1 隻無用 1 費「廢1」 -> 賣掉湊 20 金多 1 塊利息
        junk_state = GameState(
            level=5,
            gold=19,
            board=(
                UnitState("甲"), UnitState("乙"), UnitState("丙"), UnitState("丁"), UnitState("己"),
            ),
            bench=(UnitState("廢1"),),
            shop=(None, None, None, None, None),
            stage="3-1",
            hp=85,
            core_targets=frozenset({"戊"}),
        )
        act_j = self.ev.choose_economy_action(junk_state, self.w)
        self.assertEqual(act_j.kind, "SELL")

        # 19 金 + 1 隻核心「戊」 -> 應留住核心，不為了 1 元利息亂賣
        core_state = GameState(
            level=5,
            gold=19,
            board=(
                UnitState("甲"), UnitState("乙"), UnitState("丙"), UnitState("丁"), UnitState("己"),
            ),
            bench=(UnitState("戊"),),
            shop=(None, None, None, None, None),
            stage="3-1",
            hp=85,
            core_targets=frozenset({"戊"}),
        )
        acts_c = self.ev.evaluate_actions(core_state, self.w, include_board_moves=False)
        self.assertNotEqual(acts_c[0].kind, "SELL")
        self.assertNotIn("SELL", [a.kind for a in acts_c])

    def test_itemized_unit_protected_against_lateral_swap(self):
        state = GameState(
            level=2,
            gold=10,
            board=(UnitState("甲", items=1), UnitState("丙")),
            bench=(UnitState("乙"),),
            stage="2-5",
            hp=80,
        )
        act = self.ev.choose_board_action(state, self.w)
        self.assertEqual(act.kind, "WAIT")

    def test_from_board_plan_adapter(self):
        mock_bp = SimpleNamespace(
            roles={(600, 420): "甲", (720, 420): "乙"},
            known={408: "戊", 529: "廢1"},
            itemized={(600, 420)},
            targets={"甲", "戊"},
        )
        st = GameState.from_board_plan(
            mock_bp,
            board_positions=[(605, 425), (722, 418), (850, 420)],
            bench_positions=[(410, 700), (532, 700), (650, 700)],
            shop_names=["戊", "", "甲", "", ""],
            gold=54,
            level=4,
            stage="3-2",
            hp=78,
            core_names=["戊"],
            catalog=self.cat,
        )
        self.assertEqual(st.board[0].name, "甲")
        self.assertEqual(st.board[0].items, 1)
        self.assertIsNone(st.board[2].name)
        self.assertEqual(st.bench[0].name, "戊")
        self.assertEqual(st.core_targets, frozenset({"戊"}))
        self.assertEqual(st.flex_targets, frozenset({"甲"}))
        best = self.ev.best_action(st, self.w)
        self.assertIsNotNone(best.to_fly_action())

    def test_strategy_weights_from_raw_outputs(self):
        w = StrategyWeights.from_raw_outputs([100.0, -100.0, 0.0, 1.5, -2.0])
        self.assertGreater(w.w_power, 0.4)
        self.assertGreater(w.w_trait, 0.3)
        self.assertTrue(0.0 <= w.w_tempo <= 1.0)

    def test_speed_baseline(self):
        state = GameState(
            level=7,
            gold=62,
            board=(UnitState("甲"), UnitState("乙"), UnitState("丙"), UnitState("丁")),
            bench=(UnitState("戊"), UnitState("廢1"), UnitState("廢2")),
            shop=("戊", "己", "廢1", "廢3", "丁"),
            stage="4-1",
            hp=68,
            core_targets=frozenset({"戊", "己", "庚"}),
        )
        t0 = time.perf_counter()
        for _ in range(100):
            self.ev.evaluate_actions(state, self.w)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        self.assertLess(elapsed_ms, 20.0)


if __name__ == "__main__":
    unittest.main()