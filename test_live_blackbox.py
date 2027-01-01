"""Unit tests for live_blackbox.BlackboxRecorder."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from live_blackbox import BlackboxRecorder


class TestBlackboxRecorder(unittest.TestCase):
    def _frame(self):
        return np.zeros((32, 48, 3), dtype=np.uint8)

    def test_consecutive_invalid_actions_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = BlackboxRecorder(Path(tmp), session_id="s1", max_snapshots=20)
            rec.note_action_outcome(ok=False, reason="SHOP_1_skipped")
            self.assertIsNone(
                rec.observe(
                    frame=self._frame(),
                    stage="2-2",
                    hp=100,
                    gold=10,
                    shop_names=["A"],
                    dets={"my_unit": [1]},
                    act_code="WAIT",
                    act_label="wait",
                )
            )
            rec.note_action_outcome(ok=False, reason="F_LEVEL_not_sent")
            out = rec.observe(
                frame=self._frame(),
                stage="2-2",
                hp=100,
                gold=10,
                shop_names=["A", "B"],
                dets={"my_unit": [1, 2]},
                act_code="F_LEVEL",
                act_label="level",
                decision_summary="tempo",
                used=["SHOP_1"],
            )
            self.assertIsNotNone(out)
            self.assertTrue(out.exists())
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("consecutive_invalid_actions", data["triggers"])
            self.assertEqual(data["yolo_counts"], {"my_unit": 2})
            self.assertTrue((out.parent / data["image_file"]).exists())

    def test_idle_items_over_2_rounds_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = BlackboxRecorder(Path(tmp), session_id="s2", max_snapshots=20)
            self.assertIsNone(
                rec.observe(frame=self._frame(), stage="2-2", hp=95, gold=12, shop_names=[], dets={}, act_code="WAIT", act_label="", idle_items_count=1)
            )
            self.assertIsNone(
                rec.observe(frame=self._frame(), stage="2-3", hp=95, gold=16, shop_names=[], dets={}, act_code="WAIT", act_label="", idle_items_count=1)
            )
            out = rec.observe(frame=self._frame(), stage="2-5", hp=90, gold=20, shop_names=[], dets={}, act_code="WAIT", act_label="", idle_items_count=2)
            self.assertIsNotNone(out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("idle_items_over_2_rounds", data["triggers"])

    def test_ocr_anomaly_and_stage_transition_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = BlackboxRecorder(Path(tmp), session_id="s3", max_snapshots=20)
            out = rec.observe(
                frame=self._frame(),
                stage="2-1",
                hp=None,
                gold=10,
                shop_names=[],
                dets={},
                act_code="WAIT",
                act_label="",
            )
            self.assertIsNotNone(out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("ocr_anomaly", data["triggers"])
            self.assertIn("stage_transition", data["triggers"])

            # Repeating the same stage should not re-trigger
            out2 = rec.observe(
                frame=self._frame(),
                stage="2-1",
                hp=None,
                gold=10,
                shop_names=[],
                dets={},
                act_code="WAIT",
                act_label="",
            )
            self.assertIsNone(out2)

    def test_rotation_caps_at_max_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = BlackboxRecorder(Path(tmp), session_id="s4", max_snapshots=20)
            for i in range(23):
                rec.note_action_outcome(ok=False, reason=f"err_{i}")
                rec.note_action_outcome(ok=False, reason=f"err_{i}_b")
                rec.observe(
                    frame=self._frame(),
                    stage="3-1",
                    hp=80,
                    gold=30,
                    shop_names=[],
                    dets={},
                    act_code="WAIT",
                    act_label="",
                )
            pngs = sorted(rec.session_dir.glob("*.png"))
            jsons = sorted(rec.session_dir.glob("*.json"))
            self.assertEqual(len(pngs), 20)
            self.assertEqual(len(jsons), 20)
            # Oldest 3 should be rotated out
            self.assertFalse((rec.session_dir / "0001_consecutive_invalid_actions.png").exists())
            self.assertFalse((rec.session_dir / "0003_consecutive_invalid_actions.json").exists())
            self.assertTrue((rec.session_dir / "0023_consecutive_invalid_actions.png").exists())


if __name__ == "__main__":
    unittest.main()
