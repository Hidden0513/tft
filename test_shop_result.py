import unittest
from unittest.mock import Mock, patch

import numpy as np

import pc_tft_fly_v3_yolo as tft


class ShopResultTests(unittest.TestCase):
    def setUp(self):
        self.make_shop(1920, 1057)
        self.clock = self.enterContext(patch.object(tft, "time"))
        self.stage = self.enterContext(patch.object(tft, "match_stage", return_value="3-5"))
        self.shop_ocr = tft.shop_visible
        self.visible = self.enterContext(patch.object(tft, "shop_visible", return_value=True))
        self.balance = self.enterContext(patch.object(tft, "read_balance", return_value=47))
        self.title = self.enterContext(patch.object(tft, "extract_ocr_text", return_value=""))
        self.guard = Mock(return_value=True)
        self.click = self.enterContext(patch.object(tft, "move_and_click"))
        self.addCleanup(self.click.assert_not_called)

    def make_shop(self, w, h):
        self.before = np.full((h, w, 3), 25, np.uint8)
        self.regions = []
        for slot in range(5):
            x = .25 + .105 * slot
            region = np.s_[int(.86*h):, int(x*w):int((x+.095)*w)]
            self.regions.append(region)
            self.before[region][:, ::3] = (150, 220, 180)

    def clear(self, *slots):
        frame = self.before.copy()
        for slot in slots:
            frame[self.regions[slot]] = 25
        return frame

    def verify(self, slot, *frames, delay=.16):
        self.capture = Mock(side_effect=frames)
        return tft.verify_shop_result(self.before, slot, 50, "3-5", None,
                                      self.capture, self.guard, delay)

    def test_late_debit_or_late_empty_slot(self):
        for size in ((1280, 720), (1920, 1057), (2560, 1440)):
            self.make_shop(*size)
            for slot in (2, 4):
                empty = self.clear(slot)
                for delay in (.16, .35):
                    for late_debit in (True, False):
                        with self.subTest(size=size, slot=slot, delay=delay, late_debit=late_debit):
                            first = empty if late_debit else self.before
                            self.balance.side_effect = [50 if late_debit else 47, 47, 47]
                            ok, after, balance, reason = self.verify(slot, first, empty, empty, delay=delay)
                            self.assertTrue(ok, reason)
                            self.assertIs(after, empty)
                            self.assertEqual(balance, 47)
                            self.assertEqual(self.capture.call_count, 3)
                            self.assertEqual(self.clock.sleep.call_args_list[-3].args, (delay,))

    def test_normal_purchase_all_slots(self):
        for slot in range(5):
            empty = self.clear(slot)
            self.assertTrue(self.verify(slot, empty, empty)[0])
            self.assertEqual(self.capture.call_count, 2)

    def test_single_empty_frame_and_unstable_debit_do_not_pass(self):
        empty = self.clear(2)
        self.balance.side_effect = [47, 46, 47, 50]
        self.assertIs(self.verify(2, empty, empty, empty, empty)[0], False)
        self.balance.side_effect = [50, 50, 50, 47]
        self.assertIs(self.verify(2, self.before, self.before, self.before, empty)[0], False)

    def test_same_card_hover_or_other_slot_missing(self):
        hover = self.before.copy()
        hover[self.regions[4]] += 20
        wrong = self.clear(2)
        self.assertIs(self.verify(4, hover, hover, wrong, wrong)[0], False)
        self.title.assert_not_called()

    def test_balance_and_empty_title_must_both_be_read(self):
        empty = self.clear(4)
        self.balance.side_effect = [None, 50, 51, 47]
        self.title.return_value = "莉莉亞"
        ok, _, _, reason = self.verify(4, *([empty] * 4))
        self.assertIs(ok, False)
        for item in ("金幣未讀到", "未扣金", "原格仍有字"):
            self.assertIn(item, reason)

    def test_unstable_animation_does_not_count_as_two_empty_frames(self):
        empty = self.clear(2)
        flash = empty.copy()
        flash[self.regions[2]] = 90
        self.assertIs(self.verify(2, empty, flash, empty, flash)[0], False)

    def test_recover_after_unreadable_stage_and_hidden_shop(self):
        empty = self.clear(4)
        self.stage.side_effect = [None, "3-5", "3-5", "3-5"]
        self.visible.side_effect = [False, True, True]
        self.assertTrue(self.verify(4, empty, empty, empty, empty)[0])
        self.assertEqual(self.capture.call_count, 4)

    def test_missing_shop_breaks_consecutive_evidence(self):
        empty = self.clear(4)
        self.visible.side_effect = [True, False, True, False]
        self.assertIsNone(self.verify(4, empty, empty, empty, empty)[0])

    def test_native_button_retry_requires_both_labels_and_two_new_frames(self):
        empty = self.clear(2)
        self.visible.side_effect = self.shop_ocr
        missed = [("購買經值", None, .9), ("重抽", None, .99)]
        exact = [("購買經驗值", None, .85), ("重抽", None, .99)]
        with patch.object(tft, "read_ocr", side_effect=[missed, exact, exact]) as read:
            self.assertTrue(self.verify(2, empty, empty, empty)[0])
            widths = [call.args[1].shape[1] for call in read.call_args_list]
            self.assertEqual(widths, [2 * widths[1], widths[1], widths[1]])
        with patch.object(tft, "read_ocr", return_value=exact[:1]):
            self.assertIsNone(self.verify(2, empty, empty, empty, empty)[0])

    def test_stage_change_and_refresh_cancel_observation(self):
        empty = self.clear(2)
        self.assertIsNone(self.verify(2, empty, self.clear(0, 2, 4))[0])
        self.stage.side_effect = ["3-5", "3-6"]
        self.assertIsNone(self.verify(2, empty, empty)[0])

    def test_interruption_or_resize_cancels_observation(self):
        empty = self.clear(2)
        for invalid in (None, empty[:-1]):
            self.assertIsNone(self.verify(2, empty, invalid)[0])
        self.guard.return_value = False
        self.assertIsNone(self.verify(2)[0])
        self.capture.assert_not_called()

    def test_loss_of_control_during_last_ocr(self):
        empty = self.clear(2)

        def stop_on_second_read(*args):
            if self.title.call_count == 2:
                self.guard.return_value = False
            return ""

        self.title.side_effect = stop_on_second_read
        self.assertIsNone(self.verify(2, empty, empty)[0])
