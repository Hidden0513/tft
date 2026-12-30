import unittest
from unittest.mock import Mock, patch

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

    def test_level_digits_fast_path_falls_back_only_on_missing_data(self):
        from types import SimpleNamespace
        fast = object()
        engine = SimpleNamespace(digit_reader=fast)
        changed = self.before.copy()
        for roi in (self.regions["回合"], self.regions["金幣"]):
            changed[roi][5:8,5] = 32
        def verify():
            return tft.verify_level_target(self.before,"6-2",134,engine,lambda:changed,25)
        self.match_stage.side_effect = [None,"6-2"]
        self.read_balance.side_effect = [None,134]
        self.assertEqual(verify(),"通過")
        self.assertEqual([call.args[1] for call in self.read_balance.call_args_list],[fast,engine])
        self.match_stage.side_effect = ["6-3"]
        self.assertEqual(verify(),"回合已變")
        self.match_stage.side_effect = ["6-2"]
        self.read_balance.side_effect = [135]
        self.assertEqual(verify(),"金幣已變")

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

    def test_sparse_dark_noise_and_small_text_shimmer(self):
        for w, h in ((1280, 720), (1920, 1057), (2560, 1440)):
            self.make_hud(w, h)
            noisy = self.before.copy()
            for label in ("回合", "經驗按鈕"):
                tile = noisy[self.regions[label]]
                tile[2, 2] = 82
                tile[10, 10] = 228
            self.assertEqual(self.check_frames(self.before, noisy), "通過")

    def test_retry_anchors_exact_text_outside_animation(self):
        # 兩次末幀的動態圖示都會使整區失穩，但標題及數字完全相同。
        changed = self.before.copy()
        for label in ("回合", "經驗按鈕"):
            changed[self.regions[label]][30:35, 12:22] = 255
        box = np.array([[8, 8], [160, 8], [160, 46], [8, 46]])
        def read(engine, tile):
            return [("3-7" if len(tile) < 100 else "購買經驗值", box, .96)]
        with patch.object(tft, "read_ocr", side_effect=read):
            self.assertEqual(self.check_frames(self.before, changed, self.before, changed), "通過")
            for label in ("回合", "經驗按鈕"):
                altered = changed.copy()
                altered[self.regions[label]][5:8, 5] = 32
                self.assertEqual(self.check_frames(self.before, changed, self.before, altered),
                                 f"覆核期間畫面變動({label})")

    def test_retry_rejects_ambiguous_or_mismatched_title(self):
        changed = self.before.copy()
        changed[self.regions["經驗按鈕"]][45:50, 60:70] = 255
        box = np.array([[8, 8], [160, 8], [160, 46], [8, 46]])
        for labels in ([], ["購買經值"], ["購買經驗值"]*2):
            with patch.object(tft, "read_ocr", return_value=[(t, box, .95) for t in labels]):
                self.assertEqual(self.check_frames(self.before, changed, self.before, changed),
                                 "覆核期間畫面變動(經驗按鈕)")

    def test_split_round_needs_complete_native_read(self):
        current = self.before.copy()
        current[self.regions["回合"]][32:36, 100:105] = 250
        box = np.array([[5, 5], [55, 5], [55, 23], [5, 23]])
        with patch.object(tft, "read_ocr", return_value=[("3-7", box, .94)]):
            self.assertEqual(self.check_frames(current, current), "通過")
        for text in ("-7", "4-7"):
            with patch.object(tft, "read_ocr", return_value=[(text, box, .95)]):
                self.assertEqual(self.check_frames(current, current), "回合未讀到")

    def test_extra_leading_digit_box_is_also_checked(self):
        roi = self.regions["回合"]
        changed = self.before.copy()
        changed[roi][5:8, 5] = 32
        rows = [("3-7", np.array([[40, 8], [120, 46]]), .91),
                ("3", np.array([[8, 8], [45, 46]]), .97)]
        with patch.object(tft, "read_ocr", return_value=rows):
            self.assertEqual(self.check_frames(self.before, changed, self.before, changed),
                             "覆核期間畫面變動(回合)")


class LevelResultTests(unittest.TestCase):
    def test_xp_change_can_reuse_only_both_unchanged_shop_labels(self):
        raw = np.zeros((1057,1920,3),np.uint8)
        raw[910:940,300:400:3] = 230
        raw[997:1025,300:400:3] = 230
        new = raw.copy()
        new[875,400] = 222
        self.assertTrue(tft.unchanged_shop_buttons(raw,new))
        new[920,300] = 0
        self.assertFalse(tft.unchanged_shop_buttons(raw,new))
        self.assertFalse(tft.unchanged_shop_buttons(self.frame,self.frame))

    def setUp(self):
        self.before = np.zeros((720, 1280, 3), np.uint8)
        self.frame = self.before.copy()
        self.guard = Mock(return_value=True)
        self.price_ocr = tft.level_price
        for name, value in (("match_stage", "4-6"), ("shop_visible", True), ("read_balance", 96),
                            ("level_progress", (7, 12, 48)), ("level_price", None)):
            setattr(self, name, self.enterContext(patch.object(tft, name, return_value=value)))
        self.enterContext(patch.object(tft.time, "sleep"))
        self.tap = self.enterContext(patch.object(tft, "tap_key"))
        self.capture = Mock(return_value=self.frame)

    def tearDown(self):
        self.tap.assert_not_called()

    def verify(self, gold=100, sent=1, progress=(7, 8, 48)):
        return tft.verify_level_result(self.before, "4-6", gold, sent, None, self.capture,
                                       self.guard, progress)

    def test_batch_amounts_with_simulated_xp_confirmation(self):
        for gold, sent, end in ((39, 1, 36), (91, 4, 79), (100, 8, 76), (141, 10, 111),
                                (111, 2, 105), (8, 1, 4)):
            with self.subTest(gold=gold, sent=sent):
                self.read_balance.return_value = end
                self.level_progress.return_value = (7, 4*sent, 48)
                self.assertEqual(self.verify(gold, sent, (7, 0, 48))[:3], (True, sent, end))

    def test_cross_level_and_partial_burst(self):
        self.read_balance.return_value = 94
        self.level_progress.return_value = (8, 4, 72)
        self.assertEqual(self.verify(sent=2, progress=(7, 44, 48))[:3], (True, 2, 94))
        self.read_balance.return_value = 92
        self.assertEqual(self.verify(sent=3, progress=(7, 44, 48))[:3], (True, 2, 92))

    def test_unreadable_xp_requires_price_for_discount(self):
        self.level_progress.return_value = (None, None, None)
        self.read_balance.return_value = 88
        self.assertEqual(self.verify(sent=4)[:2], (None, 0))
        self.level_price.return_value = 3
        self.assertEqual(self.verify(sent=4)[:3], (True, 4, 88))
        self.level_price.side_effect = [3, 4]*3
        self.assertEqual(self.verify(sent=4)[:2], (None, 0))

    def test_full_regular_cost_without_xp(self):
        self.level_progress.return_value = (None, None, None)
        self.assertEqual(self.verify()[:3], (True, 1, 96))
        self.level_price.assert_not_called()

    def test_no_debit_and_contradictions_never_confirmed(self):
        self.read_balance.return_value = 100
        self.assertEqual(self.verify()[:2], (False, 0))
        for balance, xp in ((97, 8), (96, 16), (95, 12), (101, 12)):
            self.read_balance.return_value = balance
            self.level_progress.return_value = (7, xp, 48)
            self.assertEqual(self.verify()[:2], (None, 0))

    def test_delayed_debit_needs_two_adjacent_samples(self):
        self.read_balance.side_effect = [100, 100, 96, 96]
        self.assertEqual(self.verify()[:3], (True, 1, 96))
        self.read_balance.side_effect = [100, 96, None, 96]
        self.assertEqual(self.verify()[:2], (None, 0))

    def test_partial_debit_can_settle_later(self):
        self.read_balance.side_effect = [96, 96, 92, 92]
        self.level_progress.side_effect = [(7, 12, 48), (7, 16, 48)]
        self.assertEqual(self.verify(sent=2)[:3], (True, 2, 92))

    def test_lost_shop_breaks_pair(self):
        self.shop_visible.side_effect = [True, False, True, False]
        self.assertEqual(self.verify()[:2], (None, 0))

    def test_abort_on_resize_or_stage_change(self):
        self.capture.side_effect = [self.frame, self.frame[:-1]]
        self.assertEqual(self.verify()[:2], (None, 0))
        self.capture.side_effect = None
        self.match_stage.side_effect = ["4-6", "4-7"]
        self.assertEqual(self.verify()[:2], (None, 0))

    def test_guard_lost_during_last_ocr(self):
        def lose_focus(frame, engine):
            self.guard.return_value = False
            return 7, 12, 48
        self.level_progress.side_effect = lose_focus
        self.assertEqual(self.verify()[:2], (None, 0))

    def test_price_ignores_level_number_and_ambiguous_costs(self):
        title = ("購買經驗值", np.array([[25, 50], [95, 65]]), .95)
        level = ("4", np.array([[10, 0], [25, 12]]), .95)
        price = ("3", np.array([[26, 67], [36, 78]]), .96)
        with patch.object(tft, "read_ocr") as read:
            read.return_value = [level, title, price]
            self.assertEqual(self.price_ocr(self.frame, None), 3)
            read.return_value = [level, price]
            self.assertIsNone(self.price_ocr(self.frame, None))
            read.return_value = [title, price, price]
            self.assertIsNone(self.price_ocr(self.frame, None))
