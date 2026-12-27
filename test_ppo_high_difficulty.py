from types import SimpleNamespace
import unittest

from tft_ppo_train import Shared, TFTEnv, train, training_ranges


class HighDifficultyTrainingTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            envs=32, resume=True, no_bc=True, bc_games=0, dagger_games=0,
            autonomous_prob=1., low_hp_drill=0., opponent_scale_range="1.0,1.35",
        )

    def test_opt_in_and_default_compatibility(self):
        self.assertEqual(training_ranges(self.args, 24576), [(1., 1.35)] * 32)
        legacy = SimpleNamespace(envs=2)
        self.assertEqual(training_ranges(legacy, 8192), [(1., 1.)] * 2)
        with self.assertRaisesRegex(ValueError, "isolated"):
            train(self.args, hard_envs=8)

    def test_keeps_mixed_slots_and_disallows_other_training_modes(self):
        for count in (-1, 32, 33, 2.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                training_ranges(self.args, 24576, count)
        with self.assertRaises(ValueError):
            training_ranges(self.args, 8192, 8)
        for key, value in dict(resume=False, no_bc=False, bc_games=1, dagger_games=1,
                               autonomous_prob=.9, low_hp_drill=.1,
                               opponent_scale_range="1.35,1.35").items():
            args = SimpleNamespace(**{**vars(self.args), key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                training_ranges(args, 24576, 8)

    def test_quarter_of_steps_at_fixed_scale_survives_resets(self):
        ranges = training_ranges(self.args, 24576, 8)
        self.assertEqual(ranges, [(1.35, 1.35)] * 8 + [(1., 1.35)] * 24)
        shared = Shared()
        hard = TFTEnv(shared, 123, hide_guide=True, opponent_scale_range=ranges[0])
        mixed = TFTEnv(shared, 123, hide_guide=True, opponent_scale_range=ranges[8])
        seen = set()
        for seed in range(124, 132):
            for env in (hard, mixed):
                env.reset(seed, hide_guide=True)
                self.assertTrue(env.hide_guide)
            self.assertEqual(hard.opponent_scale, 1.35)
            self.assertTrue(1. <= mixed.opponent_scale <= 1.35)
            seen.add(mixed.opponent_scale)
        self.assertGreater(len(seen), 1)
