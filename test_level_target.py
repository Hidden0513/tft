import unittest
from unittest.mock import patch

import numpy as np

import pc_tft_fly_v3_yolo as tft


class LevelTargetTests(unittest.TestCase):
    def setUp(self):
        self.make_hud(1920, 1057)
        self.now = 1.0
        self.button_ocr = tft.level_button_visible
        for name in ("match_stage", "read_balance", "level_button_visible"):
            setattr(self, name, self.enterContext(patch.object(tft, name, return_value=None)))
        clock = self.enterContext(patch.object(tft, "time"))
        clock.monotonic.side_effect = lambda: self.now

    def make_hud(self, w, h):
        self.before = np.full((h, w, 3), 32, np.uint8)
        self.regions = {
            "回合": np.s_[:int(.043*h), int(.39*w):int(.465*w)],
            "金幣": np.s_[int(.812*h):int(.851*h), int(.493*w):int(.519*w)],
            "經驗按鈕": np.s_[int(.805*h):int(.935*h), int(.145*w):int(.25*w)],
        }
        for roi in self.regions.values():
            self.before[roi][5:25, 5:125:4] = 220
            self.before[roi][10:13, 5:125] = 220

    def check_frames(self, *frames, stage="3-7"):
        return tft.verify_level_target(self.before, stage, 52, None, iter(frames).__next__, 25)

    def test_dark_background_pulse(self):
        for w, h in ((1280, 720), (1920, 1057), (2560, 1440)):
            self.make_hud(w, h)
            for stage, elapsed in (("3-7", 9.3), ("5-2", 12.5), ("1-3", 1.0)):
                self.now = elapsed
                for label, roi in self.regions.items():
                    with self.subTest(size=w, stage=stage, region=label):
                        pulse = self.before.copy()
                        tile = pulse[roi]
                        tile[tile == 32] += 6
                        self.assertEqual(self.check_frames(self.before, pulse, self.before, pulse,
                                                           stage=stage), "通過")

    def test_small_stroke_requires_ocr(self):
        for label, reader, value, reason in (
            ("回合", self.match_stage, "4-1", "回合已變"),
            ("金幣", self.read_balance, 48, "金幣已變"),
            ("經驗按鈕", self.level_button_visible, False, "購買經驗值未確認"),
        ):
            with self.subTest(region=label):
                frame = self.before.copy()
                frame[self.regions[label]][5:8, 5] = 32
                reader.return_value = value
                self.assertEqual(self.check_frames(frame, frame), reason)

    def test_last_frame_reports_all_changed_regions(self):
        changed = self.before.copy()
        for roi in self.regions.values():
            changed[roi][5:8, 5] = 32
        self.assertEqual(self.check_frames(self.before, changed, self.before, changed),
                         "覆核期間畫面變動(回合、金幣、經驗按鈕)")

    def test_button_disappears_before_final_capture(self):
        hidden = self.before.copy()
        hidden[self.regions["經驗按鈕"]] = 0
        self.assertEqual(self.check_frames(self.before, hidden, hidden), "購買經驗值未確認")

    def test_button_retry_reads_native_tile_and_still_checks_final(self):
        frame = self.before.copy()
        frame[self.regions["經驗按鈕"]][5:8, 5] = 32
        self.level_button_visible.side_effect = self.button_ocr
        missed = [("購買經值", None, .92)]
        exact = [("購買經驗值", None, .93)]
        with patch.object(tft, "read_ocr", side_effect=[missed, exact]) as read:
            self.assertEqual(self.check_frames(frame, frame, frame), "通過")
            h, w = frame[self.regions["經驗按鈕"]].shape[:2]
            self.assertEqual([call.args[1].shape[:2] for call in read.call_args_list],
                             [(2*h, 2*w), (h, w)])
        with patch.object(tft, "read_ocr", side_effect=[missed, missed]):
            self.assertEqual(self.check_frames(frame, frame), "購買經驗值未確認")
        with patch.object(tft, "read_ocr", side_effect=[missed, exact]):
            self.assertEqual(self.check_frames(frame, frame, None), "視窗或控制狀態已變")

    def test_pulse_cannot_hide_new_stroke_or_large_change(self):
        roi = self.regions["金幣"]
        for delta, stroke in ((6, True), (22, False)):
            changed = self.before.copy()
            tile = changed[roi]
            tile[tile == 32] += delta
            if stroke:
                tile[5:10, 6] = 220
            self.assertEqual(self.check_frames(self.before, changed, self.before, changed),
                             "覆核期間畫面變動(金幣)")

    def test_retry_uses_only_verified_frame(self):
        checked = self.before.copy()
        checked[self.regions["回合"]][5:8, 5] = 32
        self.match_stage.return_value = "3-7"
        changed = checked.copy()
        changed[self.regions["金幣"]][5:10, 5] = 32
        self.read_balance.return_value = 48
        self.assertEqual(self.check_frames(checked, changed, changed), "金幣已變")
        self.match_stage.assert_called_once()
        self.read_balance.assert_called_once()

    def test_first_frame_background_change_still_requires_ocr(self):
        current = self.before.copy()
        for roi in self.regions.values():
            tile = current[roi]
            tile[tile == 32] += 6
        self.match_stage.return_value = "3-7"
        self.read_balance.return_value = 52
        self.level_button_visible.return_value = True
        self.assertEqual(self.check_frames(current, self.before), "通過")
        for reader in (self.match_stage, self.read_balance, self.level_button_visible):
            reader.assert_called_once()

    def test_retry_needs_matching_balance(self):
        frame = self.before.copy()
        frame[self.regions["金幣"]] = 90
        self.read_balance.side_effect = [None, 52]
        self.assertEqual(self.check_frames(frame, frame, frame), "通過")
        self.read_balance.side_effect = [None, None]
        self.assertEqual(self.check_frames(frame, frame), "金幣未讀到")

    def test_lost_control_or_resized_window(self):
        for invalid in (None, self.before[:-1]):
            self.assertEqual(self.check_frames(invalid), "視窗或控制狀態已變")
            self.assertEqual(self.check_frames(self.before, invalid), "視窗或控制狀態已變")

    def test_deadline_before_and_during_review(self):
        self.now = 25
        self.assertEqual(self.check_frames(), "畫面已過期")
        self.now = 24

        def delayed_capture():
            self.now += .5
            return self.before

        self.assertEqual(tft.verify_level_target(self.before, "1-3", 52, None, delayed_capture, 25),
                         "畫面已過期")
