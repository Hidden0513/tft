"""Offline verification of the three readout paths. No live game or input."""
from unittest import TestCase
from unittest.mock import Mock, patch
from http.client import HTTPConnection
import json
import threading

import tft_runtime
import numpy as np
import torch
import tft_flylock_ui as ui
from pc_tft_fly_v3_yolo import DrosophilaBrain
from tft_commander import CommanderFly
from tft_flylock_ui import ReadoutMonitor, measured_activity
from tft_ppo_brain import PPOBrain


class DashboardRefreshTest(TestCase):
    def test_passive_dashboard_does_not_load_preview_or_simulate_inputs(self):
        with patch.dict(ui.LIVE_STATE,last_agent_push=0.,manual_until=0.,action="SHOP_1"), \
                patch.object(ui,"panel_idle",return_value=False), \
                patch.object(ui.Path,"exists") as weights, \
                patch.object(ui.time,"sleep",side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                ui.demo_brain_loop(passive=True)
            weights.assert_not_called()
            self.assertEqual(ui.LIVE_STATE["action"],"WAIT")
            self.assertIsNone(ui.LIVE_STATE["activity"])
            ui.LIVE_STATE.update(last_agent_push=ui.time.time(),action="F_LEVEL")
            with self.assertRaises(StopIteration):
                ui.demo_brain_loop(passive=True)
            self.assertEqual(ui.LIVE_STATE["mode"],"LIVE AGENT")
            self.assertEqual(ui.LIVE_STATE["action"],"F_LEVEL")

    def setUp(self):
        self.server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.FlylockHandler)
        self.server.ranked = Mock()
        self.server.ranked.update.return_value = ("idle", "等待啟動")
        worker = threading.Thread(target=self.server.serve_forever, args=(.02,), daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, path, method="GET"):
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request(method, path)
            response = conn.getresponse()
            data = response.read()
            if response.status == 200:
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertEqual(int(response.getheader("Content-Length")), len(data))
            return response.status, data
        finally:
            conn.close()

    def test_refresh_reuses_panel_without_action(self):
        for i in range(4):
            self.assertEqual(self.request("/?reload="+str(i))[0], 200)
            self.assertIn("last_agent_push", json.loads(self.request("/api/state")[1]))
            self.assertEqual(json.loads(self.request("/api/ranked")[1])["phase"], "idle")
        self.assertEqual(self.server.ranked.update.call_count, 4)
        self.assertTrue(all(args == (None,) for args, _ in self.server.ranked.update.call_args_list))

    def test_refresh_cannot_turn_into_start(self):
        self.assertEqual(self.request("/api/ranked/start")[0], 404)
        self.assertEqual(self.request("/api/ranked/start", "POST")[0], 403)
        self.server.ranked.update.assert_not_called()

    def test_local_panel_sleeps_and_wakes_on_refresh(self):
        with patch.object(ui, "HOST", "127.0.0.1"), patch.object(ui, "last_view", -16.), \
                patch.dict(ui.LIVE_STATE, last_agent_push=0):
            self.assertTrue(ui.panel_idle())
            self.assertEqual(self.request("/")[0], 200)
            self.assertFalse(ui.panel_idle())
            ui.last_view = -16.
            ui.LIVE_STATE["last_agent_push"] = ui.time.time()
            self.assertFalse(ui.panel_idle())


class ReadoutTest(TestCase):
    def test_signed_and_zero(self):
        record = measured_activity("test", "cpu", (np.array([-1.,0.]),np.zeros(5),np.ones(3)))
        self.assertEqual((record["active"],record["total"]),(4,10))
        self.assertEqual(record["regions"][1],{"active":0,"total":5})

    def test_ppo_before_brightness_floor(self):
        br = PPOBrain(32,15).eval()
        meter = ReadoutMonitor(ppo=br,checkpoint="sample.pt")
        obs = torch.randn(1,32)
        vec = br.activity_ui(obs)
        with torch.no_grad():
            _,_,parts = br(obs,return_acts=True)
        actual = [int(torch.count_nonzero(x)) for x in parts]
        self.assertEqual(len(vec),24576)
        self.assertGreater(min(vec),0)
        self.assertEqual([r["active"] for r in meter.measurement["regions"]],actual)
        self.assertEqual(meter.measurement["active"],sum(actual))
        self.assertLess(sum(actual),24576)
        self.assertEqual(meter.measurement["checkpoint"],"sample.pt")

    def test_legacy_ppo_without_width_metadata(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from tft_ppo_brain import LEGACY_WIDTHS, load_brain
        with TemporaryDirectory() as td:
            p = Path(td) / "legacy.pt"
            old = PPOBrain(32, 15, widths=LEGACY_WIDTHS).eval()
            torch.save(dict(obs_dim=32, n_actions=15, state=old.state_dict()), p)
            loaded = load_brain(p)
            meter = ReadoutMonitor(ppo=loaded)
            obs = torch.randn(1, 32)
            self.assertEqual(loaded.activity_ui(obs), old.activity_ui(obs))
            self.assertEqual(meter.measurement["total"], 8192)
            self.assertEqual([r["total"] for r in meter.measurement["regions"]], list(LEGACY_WIDTHS))

    def test_partial_save_cannot_replace_checkpoint(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from tft_ppo_brain import save_brain
        with TemporaryDirectory() as td:
            path = Path(td) / "ppo.pt"
            path.write_bytes(b"original")
            def interrupt(payload, tmp):
                Path(tmp).write_bytes(b"partial")
                raise OSError("simulated interruption")
            model = PPOBrain(32, 15, widths=(8, 16, 8))
            with patch("torch.save", side_effect=interrupt), self.assertRaises(OSError):
                save_brain(model, path)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_commander_before_pooling(self):
        br = CommanderFly()
        pn = np.ones(br.n_pn,np.float32)
        old = br.activity(pn)
        meter = ReadoutMonitor(commander=br)
        self.assertEqual(br.activity(pn),old)
        self.assertEqual(len(old),96)
        self.assertEqual(meter.measurement["total"],br.total_neurons)
        self.assertEqual(meter.measurement["model"],"CommanderFly")
        _,kc = br._encode(pn,update_memory=False)
        self.assertEqual(meter.measurement["regions"][1]["active"],int(np.count_nonzero(kc)))

    def test_legacy_zero_activity(self):
        br = DrosophilaBrain()
        self.assertEqual(len(br.activity(np.zeros(24))),24)
        self.assertEqual(br.last_activity["active"],0)
        self.assertEqual(br.last_activity["total"],24+512+15)
