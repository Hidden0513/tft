import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import tft_runtime  # noqa: F401
import torch
from tft_ppo_continuation import Continuation, accepted_latest, digest, passes_screen, pressure_guard


class PressureGuardTests(unittest.TestCase):
    def panels(self, pressure=4, hard=4):
        return {"1.28": dict(start=10, ranks=[pressure]*64),
                "1.35": dict(start=110, ranks=[hard]*64)}

    def test_one_tier_cannot_hide_the_other_and_cap_does_not_compound(self):
        for candidate in (self.panels(5, 3), self.panels(3, 5)):
            for cap in (2e-6, 1e-6, 5e-7):
                report = pressure_guard(candidate, self.panels(), max_lr=cap)
                self.assertTrue(report["regressed"])
                self.assertEqual(report["next_max_lr"], min(cap, 1e-6))

    def test_noise_or_flat_top4_does_not_cut_rate(self):
        candidate = self.panels(4, 6)
        candidate["1.28"]["ranks"] = [8, 1]*32
        report = pressure_guard(candidate, self.panels(4, 5), max_lr=2e-6)
        self.assertFalse(report["regressed"])
        self.assertEqual(report["next_max_lr"], 2e-6)

    def test_reject_short_unpaired_or_invalid_panels(self):
        for change in (dict(start=11), dict(ranks=[4]*63), dict(ranks=[0]*64)):
            candidate = self.panels()
            candidate["1.28"].update(change)
            with self.assertRaises(ValueError):
                pressure_guard(candidate, self.panels(), max_lr=2e-6)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.trial = self.work / "trial.pt"
        self.model = torch.nn.Linear(2, 1)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        torch.save(self.model.state_dict(), self.trial)
        self.first = Continuation(dict(sha256=digest(self.trial)), self.work, 128)
        self.args = SimpleNamespace(resume=True, no_bc=True, bc_games=0, dagger_games=0,
                                    autonomous_prob=1., eval_every=16, updates=16)

    @staticmethod
    def step(model, opt):
        opt.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        opt.step()

    def start(self):
        self.assertEqual(self.first.restore(self.trial, self.opt, self.args), 0)
        self.step(self.model, self.opt)
        torch.save(self.model.state_dict(), self.trial)
        self.first.publish(self.trial, self.opt, 16)
        return Continuation(self.first.result, self.work, 128)

    def test_resume_matches_uninterrupted_adam_and_preserves_prior_slot(self):
        second = self.start()
        previous = self.first.result
        model = torch.nn.Linear(2, 1)
        shutil.copyfile(self.work / previous["path"], self.trial)
        model.load_state_dict(torch.load(self.trial, weights_only=True))
        opt = torch.optim.Adam(model.parameters())
        self.assertEqual(second.restore(self.trial, opt, self.args), 16)
        self.step(self.model, self.opt)
        self.step(model, opt)
        for actual, expected in zip(model.parameters(), self.model.parameters()):
            self.assertTrue(torch.equal(actual, expected))
        torch.save(model.state_dict(), self.trial)
        second.publish(self.trial, opt, 32)
        self.assertNotEqual(previous["path"], second.result["path"])
        self.assertEqual(previous["sha256"], digest(self.work / previous["path"]))
        self.assertEqual(previous["adam_sha256"], digest(self.work / previous["adam"]))

    def test_wrong_or_corrupt_sidecar_stops_resume(self):
        second = self.start()
        second.previous["completed"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            second.restore(self.trial, self.opt, self.args)
        (self.work / second.previous["adam"]).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            second.restore(self.trial, self.opt, self.args)

    def test_unselected_batch_advances_latest_but_stale_result_cannot(self):
        self.start()
        old = dict(self.first.previous, width="24576", batch=30, path="start.pt")
        data = dict(source=old["sha256"], source_batch=30, batch=31, width="24576",
                    updates=16, episodes=200, continuation=self.first.result,
                    sha256=self.first.result["sha256"], confirmed=False)
        latest = accepted_latest(self.work, old, data)
        self.assertEqual(latest["batch"], 31)
        self.assertEqual(latest["completed"], 16)
        with self.assertRaisesRegex(ValueError, "Stale"):
            accepted_latest(self.work, latest, data)

    def test_reject_wrong_weights_and_multiple_internal_saves(self):
        second = self.start()
        self.args.eval_every = 8
        with self.assertRaisesRegex(ValueError, "single final"):
            second.restore(self.trial, self.opt, self.args)
        self.args.eval_every = 16
        self.trial.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "source checkpoint"):
            second.restore(self.trial, self.opt, self.args)

    def test_middle_tier_cannot_hide_hard_regression(self):
        def panel(middle, hard):
            return {"1.22": dict(start=10, ranks=middle), "1.35": dict(start=20, ranks=hard)}
        base = panel([4, 5], [4, 7])
        self.assertFalse(passes_screen(panel([1, 1], [4, 8]), base))
        self.assertFalse(passes_screen(panel([1, 1], [5, 6]), base))
        self.assertTrue(passes_screen(panel([3, 4], [4, 7]), base))
        changed = panel([3, 4], [4, 7])
        changed["1.35"]["start"] = 21
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            passes_screen(changed, base)
