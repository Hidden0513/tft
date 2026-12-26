import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import pc_tft_fly_v3_yolo as tft


class AugmentTargetTests(unittest.TestCase):
    cards = [(.278, .49, .85), (.50, .49, .85), (.722, .49, .85)]

    def setUp(self):
        self.clock = self.enterContext(patch.object(tft, "time"))
        self.clock.monotonic.return_value = 1
        self.ocr = self.enterContext(patch.object(tft, "read_ocr"))
        self.click = self.enterContext(patch.object(tft, "move_and_click"))
        self.addCleanup(self.click.assert_not_called)
        self.before = self.screen()
        self.card = self.cards[1]
        h = tft.augment_crop(self.before, *self.card[:2]).shape[0]
        self.band = (195/h, 255/h)
        self.readings = [("左標題", "", self.band), ("", "", None), ("右標題", "", self.band)]
        self.hint = tft.augment_reroll_band(self.before, self.cards, self.readings, 1)
        self.box = np.array([[120, 15], [240, 15], [240, 45], [120, 45]])
        self.ocr.return_value = [("戰鬥訓練II", self.box, .94)]

    def screen(self, dx=0, dy=0, text="TRAIN II"):
        frame = np.full((1057, 1920, 3), 30, np.uint8)
        for card, label in zip(self.cards, ("LEFT", text, "RIGHT")):
            crop = tft.augment_crop(frame, *card[:2])
            cv2.putText(crop, label, (110+dx, 234+dy), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (235, 235, 235), 2, cv2.LINE_AA)
        return frame

    def verify(self, *frames, missing=False, hint=None):
        self.capture = Mock(side_effect=frames)
        return tft.verify_augment_target(self.before, self.card, None if missing else self.band,
                                         "3-2", None, self.capture, 25, reroll_band=hint)

    def test_shift_inside_same_card(self):
        for dx, dy in ((0, 0), (7, 0), (-7, 6), (0, -8)):
            recent = self.screen(dx, dy)
            self.assertEqual(self.verify(recent, recent), "通過")
        self.ocr.assert_not_called()

    def test_shift_does_not_expand_expired_text_cache(self):
        recent = self.screen(7, 0)
        readings = [("已讀", "", self.band)] * 3
        cache = self.before, "3-2", self.cards, readings
        self.assertIsNone(tft.retry_augment_text(cache, recent, "3-2", self.cards))

    def test_far_away_blank_and_changed_titles_are_rejected(self):
        for wrong in (self.screen(16), self.screen(text=""), self.screen(text="RAIN I"),
                      self.screen(text="TRAIN III"), self.screen(text="TRAIN II+")):
            self.assertEqual(self.verify(wrong, wrong), "所選卡標題不符")

    def test_last_frame_cannot_change_level(self):
        changed = self.screen(text="TRAIN I")
        self.assertEqual(self.verify(self.before, changed, self.before, changed), "驗證期間換牌")

    def test_missing_band_without_recovery_never_sends(self):
        self.assertEqual(self.verify(missing=True), "無標題定位")
        self.capture.assert_not_called()
        self.ocr.assert_not_called()

    def test_reroll_reads_target_on_both_frames(self):
        self.assertIsNotNone(self.hint)
        self.assertEqual(self.verify(self.before, self.before, missing=True, hint=self.hint), "通過")
        self.assertEqual(self.capture.call_count, 2)
        self.assertEqual(self.ocr.call_count, 2)
        for call in self.ocr.call_args_list:
            self.assertEqual(call.args[1].shape[:2], (60, 361))

    def test_reroll_requires_consistent_peer_locations(self):
        for peer in (("", "", None), ("偏移", "", (.2, .3))):
            readings = self.readings[:2] + [peer]
            self.assertIsNone(tft.augment_reroll_band(self.before, self.cards, readings, 1))
        for cards in (self.cards[:2], [self.card] * 3):
            self.assertIsNone(tft.augment_reroll_band(self.before, cards, self.readings, 1))
        self.assertIsNone(tft.augment_reroll_band(self.before, self.cards, self.readings, 0))

    def test_hint_uses_screen_row_for_each_selected_card(self):
        cards = [(x, y + offset, p) for (x, y, p), offset in zip(self.cards, [-.01, .01, 0])]
        for index, card in enumerate(cards):
            readings = []
            for i, (x, y, _) in enumerate(cards):
                crop = tft.augment_crop(self.before, x, y)
                top = int((y-.21)*1057)
                band = ((490-top)/len(crop), (550-top)/len(crop))
                readings.append(("", "", None) if i == index else ("同列標題", "", band))
            hint = tft.augment_reroll_band(self.before, cards, readings, index)
            row = int((card[1]-.21)*1057)
            height = len(tft.augment_crop(self.before, *card[:2]))
            self.assertEqual([row + round(v*height) for v in hint], [490, 550])

    def test_reroll_final_frame_still_requires_original_strokes(self):
        changed = self.screen(text="TRAIN III")
        self.assertEqual(self.verify(self.before, changed, self.before, changed,
                                     missing=True, hint=self.hint), "驗證期間換牌")

    def test_unreadable_second_title_does_not_authorize_reroll(self):
        self.ocr.side_effect = [self.ocr.return_value, [], []]
        self.assertEqual(self.verify(self.before, self.before, missing=True, hint=self.hint),
                         "重抽原格標題未讀到")

    def test_reroll_rejects_unreliable_original_title(self):
        row = ("戰鬥訓練II", self.box, .95)
        for rows in ([], [row, row], [("GD", self.box, .99)], [("戰鬥", self.box, .50)],
                     [("戰鬥", self.box + [90, 0], .95)]):
            self.ocr.return_value = rows
            self.assertEqual(self.verify(missing=True, hint=self.hint), "重抽原格標題未確認")
            self.capture.assert_not_called()

    def test_reroll_rejects_inconsistent_text_or_missing_strokes(self):
        self.ocr.side_effect = [self.ocr.return_value, [("戰鬥訓練I", self.box, .97)]]
        self.assertEqual(self.verify(self.before, missing=True, hint=self.hint), "重抽原格標題已變")
        self.ocr.side_effect = None
        blank = self.screen(text="")
        self.assertEqual(self.verify(blank, blank, missing=True, hint=self.hint), "所選卡標題不符")

    def test_changed_stage_and_open_shop(self):
        stage = self.before.copy()
        stage[:40, 750:890] = 240
        with patch.object(tft, "match_stage", return_value="3-3"):
            self.assertEqual(self.verify(stage), "回合已變")
        shop = self.before.copy()
        shop[900:, 300:450] = 240
        with patch.object(tft, "shop_visible", return_value=True):
            self.assertEqual(self.verify(shop), "商店已開啟")

    def test_lost_control_resize_and_expiry(self):
        for invalid in (None, self.before[:-1]):
            self.assertEqual(self.verify(invalid), "視窗或控制狀態已變")
            self.assertEqual(self.verify(self.before, invalid), "視窗或控制狀態已變")
        self.clock.monotonic.return_value = 25
        self.assertEqual(self.verify(missing=True, hint=self.hint), "畫面已過期")
        self.ocr.assert_not_called()
        self.clock.monotonic.side_effect = [1, 1, 25]
        self.assertEqual(self.verify(self.before, missing=True, hint=self.hint), "畫面已過期")
        self.assertEqual(self.capture.call_count, 1)
