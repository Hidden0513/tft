import tempfile
import unittest
from pathlib import Path
try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np

from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import GameState, UnifiedEvaluator, UnitState
from tft_sim_trainer import calibrate_bot_curve, simulate_match
from test_tft_evaluator import make_mock_catalog


class TestCommanderAndSim(unittest.TestCase):
    def setUp(self):
        self.cat = make_mock_catalog()
        self.ev = UnifiedEvaluator(self.cat)

    def test_macro_pn_shape_and_bounds(self):
        st = GameState(
            level=6,
            gold=54,
            board=(UnitState("甲", star=2), UnitState("乙")),
            bench=(UnitState("甲"), UnitState("甲")),
            shop=("甲", "戊", None, None, None),
            stage="3-5",
            hp=42,
            streak=3,
            xp=8,
            core_targets=frozenset({"甲", "戊"}),
        )
        pn = extract_macro_pn(st, self.cat)
        self.assertEqual(pn.shape, (24,))
        self.assertTrue(np.all(pn >= 0.0) and np.all(pn <= 1.0))
        self.assertEqual(pn[0], 1.0)   # 商店第 1 格命中核心
        self.assertEqual(pn[13], 1.0)  # 超過 50 金旗標
        self.assertEqual(pn[20], 1.0)  # 商店存在三合一機會

    def test_commander_forward_save_load_and_w_pn_kc_evolves(self):
        fly = CommanderFly(seed=7)
        pn = np.linspace(0.1, 0.9, 24, dtype=np.float32)
        w1, raw1, act1 = fly.forward(pn)
        self.assertEqual(len(act1), 96)
        self.assertEqual(len(raw1), 15)
        self.assertTrue(all(0.05 <= v <= 1.0 for v in act1))

        # 驗證突變真的會改變 W_pn_kc（不再凍結）
        rng = np.random.default_rng(123)
        mutated = fly.clone().mutate(rng, sigma=0.15, pn_sigma=0.1, rewire_prob=0.1)
        self.assertFalse(np.allclose(fly.W_pn_sens, mutated.W_pn_sens))
        self.assertFalse(np.allclose(fly.dec_w, mutated.dec_w))

        # 驗證存檔讀檔完全一致
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cmd.npz"
            fly.save(p)
            loaded = CommanderFly.load(p)
            _, raw2, act2 = loaded.forward(pn)
            self.assertTrue(np.allclose(raw1, raw2))
            self.assertTrue(np.allclose(act1, act2))

    def test_offline_match_simulator_runs_cleanly(self):
        curve = calibrate_bot_curve(self.cat, self.ev, comps=[], n_games=3, seed_base=100)
        self.assertGreater(len(curve), 10)
        fly = CommanderFly(seed=99)
        s1 = simulate_match(fly, self.cat, self.ev, comps=[], base_curve=curve, seed=2026)
        s2 = simulate_match(fly, self.cat, self.ev, comps=[], base_curve=curve, seed=2026)
        # 同種子結果必須完全可重現（CRN 保證）
        self.assertEqual(s1, s2)
        self.assertTrue(1 <= s1.rank <= 8)
        self.assertGreaterEqual(s1.rounds_survived, 3)


if __name__ == "__main__":
    unittest.main()