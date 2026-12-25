import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

import tft_runtime  # noqa: F401
import numpy as np
import torch

from tft_live_bridge import LiveCommanderBridge
from tft_ppo_brain import PPOBrain, PPOOnlineLearner, TOTAL_NEURONS, load_brain, save_brain
from tft_ppo_env import A_END, N_ACTIONS, Shared, TFTEnv


class TestPPOEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()

    def test_random_episode_terminates(self):
        env = TFTEnv(self.shared, 123)
        rng = np.random.default_rng(0)
        for _ in range(5000):
            m = env.mask()
            self.assertTrue(m[A_END])
            self.assertEqual(m.shape, (N_ACTIONS,))
            o, r, d, info = env.step(int(rng.choice(np.flatnonzero(m))))
            self.assertEqual(o.shape, (self.shared.obs_dim,))
            self.assertTrue(np.isfinite(o).all())
            self.assertGreaterEqual(env.gold, 0)
            self.assertLessEqual(len(env.bench), 9)
            if d:
                self.assertIn(info["rank"], range(1, 9))
                return
        self.fail("episode did not terminate")

    def test_brain_has_8192_neurons_and_ui_readout(self):
        self.assertEqual(TOTAL_NEURONS, 8192)
        m = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        m.eval()
        env = TFTEnv(self.shared, 1)
        o = torch.as_tensor(env.obs()[None])
        act_raw = m.activity(o)
        self.assertEqual(act_raw.shape[-1], 8192)
        ui_vec = m.activity_ui(o)
        self.assertEqual(len(ui_vec), 8192)
        self.assertTrue(all(0.03 <= v <= 1.0 for v in ui_vec))
        logits, _ = m(o, torch.as_tensor(env.mask()[None]))
        self.assertTrue(env.mask()[int(logits.argmax())])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "brain.pt"
            save_brain(m, p, {"tag": "unit_test"})
            loaded = load_brain(p, device="cpu")
            logits2, _ = loaded(o, torch.as_tensor(env.mask()[None]))
            self.assertTrue(torch.allclose(logits, logits2, atol=1e-5))

    def test_autonomous_hide_guide_zeroes_static_comp_flags(self):
        env = TFTEnv(self.shared, 7)
        if self.shared.comps:
            env.locked = self.shared.comps[0]
        obs_guided = env.obs(hide_guide=False)
        obs_auto = env.obs(hide_guide=True)
        # 全局第 22 維為 has_guide 旗標
        if self.shared.comps:
            self.assertEqual(float(obs_guided[22]), 1.0)
        self.assertEqual(float(obs_auto[22]), 0.0)

    def test_online_learner_updates_and_aborted_game_rolls_back(self):
        brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        brain.eval()
        learner = PPOOnlineLearner(brain, device="cpu", lr=1e-3)
        learner.capture_snapshot()
        before = {k: v.clone() for k, v in brain.state_dict().items()}

        env = TFTEnv(self.shared, 11)
        for _ in range(2):
            o = env.obs()
            m = env.mask()
            with torch.no_grad():
                lg, v = brain(torch.as_tensor(o[None]), torch.as_tensor(m[None]))
            a = int(lg[0].argmax().item())
            learner.record_step(o, m, a, -0.5, float(v[0].item()))
            env.step(a)

        # 未滿 min_steps=3 視為中途放棄，必須回滾至初始權重
        learner.finish_episode_update(terminal_reward=0.8, min_steps=3)
        for k, v in brain.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

        # 滿 4 步完賽後應正常執行 Clipped PPO 更新並遞增 online_updates
        for step_i in range(4):
            o = env.obs()
            m = env.mask()
            legal = np.flatnonzero(m)
            a = int(legal[min(step_i, len(legal) - 1)])
            learner.record_step(o, m, a, -1.2, 0.1)
            learner.add_reward(0.05)
            env.step(a)
        learner.finish_episode_update(terminal_reward=1.0, min_steps=3)
        self.assertEqual(learner.online_updates, 1)
        changed = any(not torch.allclose(before[k], v) for k, v in brain.state_dict().items())
        self.assertTrue(changed)

    def test_live_bridge_ppo_and_commander_modes(self):
        c_names = self.shared.champ_names
        u1, u2, u3 = c_names[0], c_names[1], c_names[2]
        mock_bp = SimpleNamespace(
            roles={(607, 441): u1},
            known={408: u2, 529: u3},
            itemized=set(),
            targets={u1, u2},
            ghost_bench_slots=set(),
            bench_failed_slots=set(),
            swap_failed=set(),
            merge_failed=set(),
            blocked=False,
            pending_pair=False,
            observed_stage="3-2",
            stats={
                u1: {"cost": 1, "range": 1, "slots": 1},
                u2: {"cost": 2, "range": 4, "slots": 1},
                u3: {"cost": 1, "range": 1, "slots": 1},
            },
            guide=SimpleNamespace(position=lambda name, lv: None),
            can_fit=lambda name, lv, bd: len(bd) < lv,
            equip=lambda frame, bd, strict=False: None,
        )

        mem_brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        bridge_ppo = LiveCommanderBridge(
            brain="ppo",
            device="cpu",
            autonomous=True,
            ppo_brain=mem_brain,
        )
        self.assertEqual(bridge_ppo.active_brain, "ppo")
        pulse_vec = bridge_ppo.pulse(gold=30, hp=88, stage="3-2")
        self.assertEqual(len(pulse_vec), 8192)

        plan = bridge_ppo.choose_board_plan(
            mock_bp,
            None,
            level=3,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700), (529, 700)],
            has_open_space=True,
            stage="3-2",
            hp=88,
            gold=30,
            shop_names=[u1, u2, None, None, None],
            allow_equip=False,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan[0], "BENCH")

        dec = bridge_ppo.decide_economy(
            mock_bp,
            None,
            shop_names=[u1, u2, u3, None, None],
            gold=34,
            level=3,
            used=[],
            board_positions=[(607, 441), (722, 441), (836, 441)],
            bench_positions=[(408, 700), (529, 700)],
            stage="3-2",
            hp=88,
        )
        self.assertEqual(len(dec.neural_24), 8192)
        self.assertIn(
            dec.act_code,
            {"WAIT", "SHOP_1", "SHOP_2", "SHOP_3", "SELL", "F_LEVEL", "D_REROLL"},
        )

        bridge_cmd = LiveCommanderBridge(brain="commander", device="cpu")
        self.assertEqual(bridge_cmd.active_brain, "commander")
        dec_c = bridge_cmd.decide_economy(
            mock_bp,
            None,
            shop_names=[u1, u2, None, None, None],
            gold=34,
            level=3,
            used=[],
            board_positions=[(607, 441), (722, 441), (836, 441)],
            bench_positions=[(408, 700)],
            stage="3-2",
            hp=88,
        )
        self.assertEqual(len(dec_c.neural_24), 96)


if __name__ == "__main__":
    unittest.main()
