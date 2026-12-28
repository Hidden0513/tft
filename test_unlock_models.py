import json
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import unittest

import tft_runtime
import torch
from eval_unlock_models import setup, layouts
from tft_augment_policy import CARDS, passive_estimate
from tft_evaluator import GameState, UnitState
from tft_ppo_env import Shared
from tft_unlock_models import MODELS, UnlockModels, WIDTHS
from tft_unlocks import UnlockTracker


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()
        cls.models = UnlockModels()
        cls.cat = cls.shared.catalog
        cls.names = {c.key: c.name for c in cls.cat.champs.values()}

    def units(self, *keys):
        return tuple(UnitState(self.names[k]) for k in keys)

    def test_bundle_and_policy_rng(self):
        before = torch.random.get_rng_state()
        models = UnlockModels()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(len(models.single.heads), 4)
        self.assertEqual(len(models.multi), 8)
        self.assertEqual(len(UnlockTracker(self.cat).model), 32)

    def test_bad_weights_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "models"
            shutil.copytree(MODELS, directory)
            for filename in ("Taliyah.npy", "Smeech.pt"):
                (directory / filename).write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    UnlockModels(directory)
                shutil.copyfile(MODELS / filename, directory / filename)

    def test_simulation_probe_is_read_only(self):
        for key in WIDTHS:
            with self.subTest(key=key):
                env = setup(self.shared, 206381000, key)
                candidates = None
                if key == "Taliyah":
                    units, centers, _, _ = env.event_sim.forecast(env.board, env.level, True)
                    candidates = list(layouts(env, [u.cell for u in units], centers))
                def stamp():
                    return (env.board, env.bench, env.gold, env.mask().tobytes(),
                            env.event_sim.rng.getstate(), json.dumps(env.unlocks.summary(), sort_keys=True))
                before = stamp()
                result = self.models.probe(env, layouts=candidates)
                self.assertIn(key, result["multi"])
                self.assertEqual(stamp(), before)
                for action in result["one_step"].values():
                    self.assertTrue(env.mask()[action])

    def test_budget_and_locked_shop(self):
        self.assertEqual(self.models.rerolls(0, 1), 0)
        self.assertEqual(self.models.rerolls(0, 8, 1), 1)
        self.assertEqual(self.models.rerolls(0, 8, -1), 0)
        self.assertEqual(self.models.market(1, 2, set(), refresh=True), (0, 0))
        self.assertEqual(self.models.market(50, 4, {4}, refresh=False), (0, 0))
        self.assertEqual(self.models.market(50, 4, set(), refresh=False), (1, 0))

    def test_seraphine_and_unknown_gold(self):
        tracker = UnlockTracker(self.cat)
        state = GameState(4, 10, stage="2-2")
        def hints(known):
            return self.models.live(state, tracker, self.shared, 0, gold_known=known)
        self.assertEqual(hints(False), [])
        self.assertTrue(hints(True))
        for _ in range(3):
            tracker.reroll(state.stage)
        self.assertIn("一步可達", hints(True)[0])
        tracker.reroll(state.stage)
        self.assertEqual(hints(True), [])

    def test_no_guess_from_incomplete_or_conflicting_akali(self):
        tracker = UnlockTracker(self.cat)
        state = GameState(2, 10, board=self.units("Ekko", "Vi"), bench=self.units("Senna"), stage="5-1")
        def hints(s):
            return self.models.live(s, tracker, self.shared, 0, gold_known=True)
        self.assertTrue(hints(state))
        self.assertFalse(hints(replace(state, bench=(UnitState(None),))))
        tracker.observed.add("AkaliKDA")
        self.assertFalse(hints(state))
        tracker.observed.clear()
        tracker.conflict = True
        self.assertFalse(hints(state))

    def test_item_and_star_uncertainty(self):
        state = GameState(2, 10, board=self.units("Ziggs", "Vi"), bench=self.units("Kobuko"), stage="5-1")
        tracker = UnlockTracker(self.cat)
        hints = self.models.live(state, tracker, self.shared, 0, gold_known=True)
        self.assertTrue(any(tracker.names["Teemo"] in h and self.names["Vi"] in h for h in hints))

    def test_augment_requires_verified_titles_and_roster(self):
        state = GameState(2, 10, board=self.units("Ziggs", "Vi"), stage="2-1")
        def predict(s, titles):
            return passive_estimate(s, self.cat, titles, "2-1", 100, 10, 25.)
        self.assertIn(predict(state, CARDS[:3]), CARDS[:3])
        self.assertIsNone(predict(state, [CARDS[0], "???"]))
        self.assertIsNone(predict(replace(state, bench=(UnitState(None),)), CARDS[:3]))
