"""Unit tests for dual-track noise filtering and watchdog infra exclusion in auto_orchestrator."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import auto_orchestrator as ao


class TestAutoOrchestratorDualTrack(unittest.TestCase):
    def _clean_report(self, rank=3):
        return {
            "ok": True,
            "status": "completed",
            "aborted_infra": False,
            "completed_games": 1,
            "ranks": [rank],
            "log_file": "sample.log",
            "log_summary": {
                "gold_waste_rate": 0.04,
                "idle_item_rounds": 1,
                "invalid_action_ratio": 0.02,
                "ocr_anomaly_rate": 0.0,
                "neuron_active_rate": 0.99,
                "skip_hits": 0,
                "input_fail_hits": 0,
                "unconfirmed_hits": 0,
                "drag_fail_hits": 0,
            },
            "snapshots": [],
        }

    def test_aborted_infra_excluded_from_buffer_and_tracks(self):
        with tempfile.TemporaryDirectory() as td:
            buf_path = Path(td) / "live_buffer.json"
            aborted = {
                "ok": False,
                "status": "aborted_infra",
                "aborted_infra": True,
                "completed_games": 0,
                "ranks": [],
                "log_summary": {},
                "snapshots": [],
            }
            self.assertIsNone(ao.append_live_buffer(aborted, 1, buf_path))
            self.assertEqual(ao.load_live_buffer(buf_path), [])
            decision = ao.decide_live_track(aborted, [], brain_batch=5)
            self.assertEqual(decision["track"], "none")
            self.assertEqual(decision["reason"], "aborted_infra_excluded")

    def test_fast_track_triggers_on_hard_fault_and_locks_scope(self):
        fault = self._clean_report(rank=6)
        fault["log_summary"]["skip_hits"] = 3
        fault["log_summary"]["ocr_anomaly_rate"] = 0.07
        fault["snapshots"] = [{"triggers": ["ocr_anomaly"], "stage": "2-3", "idle_items_count": 0}]
        decision = ao.decide_live_track(fault, [], brain_batch=5)
        self.assertEqual(decision["track"], "fast")
        self.assertIn("pc_tft_fly_v3_yolo.py", decision["allowed_files"])
        self.assertIn("tft_ppo_brain.py", decision["forbidden_files"])
        self.assertIn("tft_ppo_env.py", decision["forbidden_files"])

    def test_slow_track_requires_brain_batch_valid_games(self):
        with tempfile.TemporaryDirectory() as td:
            buf_path = Path(td) / "live_buffer.json"
            clean = self._clean_report(rank=2)
            for r in range(1, 5):
                entry = ao.append_live_buffer(clean, r, buf_path)
                self.assertIsNotNone(entry)
                dec = ao.decide_live_track(clean, ao.load_live_buffer(buf_path), brain_batch=5)
                self.assertEqual(dec["track"], "sampling_only")
            ao.append_live_buffer(clean, 5, buf_path)
            dec_slow = ao.decide_live_track(clean, ao.load_live_buffer(buf_path), brain_batch=5)
            self.assertEqual(dec_slow["track"], "slow")
            self.assertEqual(dec_slow["batch_summary"]["games"], 5)
            self.assertEqual(dec_slow["batch_summary"]["avg_rank"], 2.0)


if __name__ == "__main__":
    unittest.main()
