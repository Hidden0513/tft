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

    def test_extract_conversation_id_nested_agentapi_response(self):
        import json

        payload = json.dumps({
            "response": {
                "newConversation": {
                    "prompt": "[AUTO-EXP RELAY Round 1 - WORK ORDER ONLY]",
                    "conversationId": "11111111-2222-3333-4444-555555555555",
                }
            }
        })
        self.assertEqual(ao._extract_conversation_id(payload), "11111111-2222-3333-4444-555555555555")

    def test_dual_track_acceptance_thresholds(self):
        base = {
            "passed": True,
            "tracks": {"free_mode": {"avg_rank": 2.0}},
            "summary": {"composite_score": 8.2072},
        }
        same = {
            "passed": True,
            "tracks": {"free_mode": {"avg_rank": 2.0}},
            "summary": {"composite_score": 8.2072},
        }
        better = {
            "passed": True,
            "tracks": {"free_mode": {"avg_rank": 2.0}},
            "summary": {"composite_score": 8.25},
        }
        # Perception/exec passes on non-regression (==)
        acc, free_ok, score_ok, kind = ao.evaluate_acceptance(base, same, ["pc_tft_fly_v3_yolo.py"])
        self.assertTrue(acc and free_ok and score_ok)
        self.assertEqual(kind, "perception_exec")
        # Brain/strategy rejects on == and requires >
        acc_b, _, score_b, kind_b = ao.evaluate_acceptance(base, same, ["tft_think_engine.py"])
        self.assertFalse(acc_b)
        self.assertFalse(score_b)
        self.assertEqual(kind_b, "brain_strategy")
        acc_b2, _, score_b2, _ = ao.evaluate_acceptance(base, better, ["tft_think_engine.py"])
        self.assertTrue(acc_b2 and score_b2)

    def test_dashboard_full_auto_api_and_mutex(self):
        from http.server import ThreadingHTTPServer
        import json
        import threading
        from unittest import mock
        from urllib.request import Request, urlopen
        import tft_flylock_ui as ui

        class DummyProc:
            pid = 42424

            def __init__(self):
                self._stopped = False

            def poll(self):
                return 0 if self._stopped else None

            def terminate(self):
                self._stopped = True

        class DummyRanked:
            def update(self, action=None):
                return ("idle", "等待啟動")

        with tempfile.TemporaryDirectory() as td:
            server = ThreadingHTTPServer(("127.0.0.1", 0), ui.FlylockHandler)
            server.ranked = DummyRanked()
            server.full_auto = ui.FullAutoSession(base_dir=Path(td))
            port = server.server_port
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def req(path, method="GET"):
                    r = Request(
                        f"http://127.0.0.1:{port}{path}",
                        method=method,
                        headers={
                            "Host": f"127.0.0.1:{port}",
                            "Origin": f"http://127.0.0.1:{port}",
                            "X-Flylock-Control": "1",
                        },
                    )
                    with urlopen(r, timeout=5) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                with mock.patch.object(server.full_auto, "_external_orchestrator_pids", return_value=[]), \
                     mock.patch.object(server.full_auto, "_stop_live_agents", return_value=None):
                    st0 = req("/api/full_auto")
                    self.assertFalse(st0["running"])
                    self.assertEqual(st0["stage_label"], "待命")

                    dummy = DummyProc()
                    with mock.patch.object(ui.subprocess, "Popen", return_value=dummy):
                        st1 = req("/api/full_auto/start", method="POST")
                        self.assertTrue(st1["running"])
                        # Manual ranked start must be locked while full-auto is running
                        rk = req("/api/ranked/start", method="POST")
                        self.assertEqual(rk["phase"], "error")
                        self.assertTrue(rk["full_auto_active"])
                        st2 = req("/api/full_auto/stop", method="POST")
                        self.assertFalse(st2["running"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
