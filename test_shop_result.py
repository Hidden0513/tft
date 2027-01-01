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

    def test_receipts_keep_only_independent_confirmed_frames(self):
        a, b = self.clear(1), self.clear(1)
        for final in (a, b):
            receipts = []
            ok, *_ = tft.verify_shop_result(self.before, 1, 50, "3-5", None,
                                          Mock(side_effect=[self.before, a, final]),
                                          self.guard, .16, confirmed_frames=receipts)
            self.assertTrue(ok)
            self.assertEqual(list(map(id, receipts)), [] if final is a else [id(a), id(b)])

    def test_receipt_ignores_xp_animation_but_rechecks_changed_button(self):
        first = self.clear(2)
        for y in (920, 1010):
            first[y:y+6, 300:385:2] = 220
        second = first.copy()
        second[860:866, 310:385] = 190
        self.assertTrue(self.verify(2, first, second)[0])
        self.visible.assert_called_once()
        self.assertEqual(self.balance.call_count, 2)
        self.assertEqual(self.title.call_count, 2)
        second[1010:1016, 300:385] = 25
        self.visible.side_effect = [True, False, True, False]
        self.assertIsNone(self.verify(2, first, second, first, second)[0])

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

    def income_scene(self, x=408, other=False):
        frame = self.clear(1, 4) if other else self.clear(1)
        if x:
            frame[686:691, x-30:x+30] = (0, 220, 0)
        return frame

    def test_income_during_slot_two_purchase_with_duplicate_next_door(self):
        self.balance.return_value = 12
        before = self.before
        after = self.income_scene()
        self.assertTrue(np.array_equal(after[self.regions[2]], before[self.regions[2]]))
        self.stage.return_value = "1-4"
        ok, confirmed, balance, reason = tft.verify_shop_result(
            before, 1, 9, "1-4", None, iter([after, after]).__next__, self.guard, .16)
        self.assertTrue(ok, reason)
        self.assertIs(confirmed, after)
        self.assertEqual(balance, 12)
        self.assertIn("候補新增=0", reason)

    def test_income_without_stable_bench_gain_is_unknown(self):
        self.balance.return_value = 53
        for a, b in ((None, None), (408, 536), (408, None)):
            frames = [self.income_scene(a), self.income_scene(b)]*2
            self.assertIsNone(self.verify(1, *frames)[0])

    def test_income_and_neighbor_changed_or_original_title_still_visible(self):
        self.balance.return_value = 53
        other = self.income_scene(other=True)
        self.assertIsNone(self.verify(1, *[other]*4)[0])
        ink = self.income_scene()
        ink[self.regions[1]][-20:-10, 15:45] = 230
        self.assertIsNone(self.verify(1, *[ink]*4)[0])
        self.title.return_value = "希格斯"
        self.assertIs(self.verify(1, *[self.income_scene()]*4)[0], False)

    def test_income_and_moved_bench_unit_is_not_a_gain(self):
        self.balance.return_value = 53
        self.before[686:691, 506:566] = (0, 220, 0)
        moved = self.income_scene()
        moved[686:691, 506:566] = 25
        self.assertIsNone(self.verify(1, *[moved]*4)[0])

    def test_income_does_not_substitute_neighbor_or_same_portrait(self):
        self.balance.return_value = 53
        wrong = self.income_scene()
        self.assertIs(self.verify(2, *[wrong]*4)[0], False)
        self.title.assert_not_called()

    def test_timeout_inside_ocr_stops_before_next_reader(self):
        def interrupted(*args, **kwargs):
            self.guard.return_value = False
            return "1-4"
        self.stage.side_effect = interrupted
        ok, _, _, reason = self.verify(4, self.clear(4))
        self.assertIsNone(ok)
        self.assertIn("讀取回合", reason)
        self.visible.assert_not_called()
        self.capture.assert_called_once()

    def test_split_round_must_be_aligned_adjacent_and_match(self):
        self.stage.return_value = None
        self.balance.return_value = 53
        a = self.income_scene()
        first = ("3", np.array([[22, 6], [39, 30]]), .96)
        for text, x, y, score, expected in (("-5", 36, 7, .99, True), ("-6", 36, 7, .99, None),
                                           ("-5", 80, 7, .99, None), ("-5", 36, 19, .99, None),
                                           ("-5", 36, 7, .65, None)):
            tail = (text, np.array([[x, y], [x+32, y+24]]), score)
            with patch.object(tft, "read_ocr", return_value=[tail, first]):
                self.assertIs(self.verify(1, *[a]*4)[0], expected)

    def test_net_increase_requires_two_stable_balances(self):
        self.balance.side_effect = [52, 53, 52, 53]
        self.assertIsNot(self.verify(1, *[self.income_scene()]*4)[0], True)

    def test_zero_net_cost_needs_same_new_slot_and_other_cards_intact(self):
        self.balance.return_value = 50
        same = self.income_scene()
        self.assertTrue(self.verify(1,same,same)[0])
        for frames in ([same,self.income_scene(536)]*2, [self.income_scene(other=True)]*4,
                       [self.income_scene(None)]*4):
            self.assertIsNone(self.verify(1,*frames)[0])


class ShopTargetTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(tft, "time"))
        self.clock.monotonic.return_value = 1.
        self.read = self.enterContext(patch.object(tft, "read_ocr", side_effect=self.ocr))
        self.addCleanup(self.enterContext(patch.object(tft, "move_and_click")).assert_not_called)
        self.frame = np.full((1057, 1920, 3), 25, np.uint8)
        self.round = np.s_[:45, 748:892]
        self.buttons = np.s_[850:, 278:480]
        self.title = np.s_[1012:1055, 681:839]
        self.portrait = np.s_[914:998, 700:854]
        self.coins = np.s_[858:899, 946:996]
        self.frame[self.portrait][:, ::3] = 190
        for roi, y in ((self.round, 10), (self.buttons, 65), (self.buttons, 165), (self.title, 10)):
            self.frame[roi][y:y+15, 11:65:4] = 225
        self.flash = self.frame.copy()
        self.flash[self.round][8:18, 110:130] = 200
        self.flash[self.buttons][10:25, 90:150] = 220
        self.flash[self.title][:, 135:] = 89

    def ocr(self, engine, tile):
        def row(name, y):
            return name, np.array([[18, 2*y], [134, 2*y+30]]), .95
        if len(tile) > 200:
            return [row("購買經驗值", 65), row("重抽", 165)]
        return [row("1-4" if tile.shape[1] < 300 else "希格斯", 10)]

    def check_frames(self, *frames):
        return tft.verify_shop_purchase(self.frame, 1, "希格斯", 9, "1-4", None,
                                        iter(frames).__next__, 25)

    def test_no_extra_ocr_for_stable_target(self):
        self.assertEqual(self.check_frames(self.frame, self.frame), "通過")
        self.read.assert_not_called()

    def test_rim_moving_around_merge_card_preserves_full_name(self):
        rim=self.frame.copy()
        rim[self.title][-7:,:]=245
        self.assertTrue(tft.same_glowing_shop_title(self.frame[self.title],rim[self.title]))
        self.assertEqual(self.check_frames(self.frame,rim),"通過")
        for a,b,v in [(11,18,25),(81,94,230)]:
            altered=rim.copy()
            altered[self.title][10:25,a:b]=v
            self.assertFalse(tft.same_glowing_shop_title(self.frame[self.title],altered[self.title]))
            self.assertIn("牌名",self.check_frames(self.frame,altered,self.frame,altered))

    def test_slot_one_panel_pulse_needs_unchanged_round_and_portrait(self):
        self.frame[:, 480:678] = self.frame[:, 681:879]
        def check(last):
            seq = iter((self.frame, pulse, self.frame, last))
            return tft.verify_shop_purchase(self.frame, 0, "妮可", 2, "1-4", None, seq.__next__, 25)
        pulse = self.frame.copy()
        panel = pulse[self.round]
        panel[panel == 25] = 45
        self.assertEqual(check(pulse), "通過")
        changed = pulse.copy()
        changed[self.round][11:19, 11:25] = 45
        self.assertIn("回合", check(changed))
        changed = pulse.copy()
        changed[915:990, 505:640] = 25
        self.assertIn("卡圖", check(changed))

    def test_blank_enlarged_name_can_use_unique_native_box(self):
        def rows(engine, tile):
            if tile.shape[1] == 316:
                return []
            if tile.shape[1] == 158:
                return [("希格斯", np.array([[9, 10], [67, 25]]), .96)]
            return self.ocr(engine, tile)
        self.read.side_effect = rows
        self.assertEqual(self.check_frames(self.frame, self.flash, self.frame, self.flash), "通過")
        changed = self.flash.copy()
        changed[self.title][10:25, 74:85] = 235
        self.assertIn("牌名", self.check_frames(self.frame, self.flash, self.frame, changed))

    def test_strong_dark_title_pulse_preserves_every_light_pixel(self):
        pulse = self.frame.copy()
        tile = pulse[self.title]
        tile[tile == 25] = 73
        def check(final):
            return self.check_frames(self.frame, pulse, self.frame, final)
        self.assertEqual(check(pulse), "通過")
        for left in (11, 80):
            changed = pulse.copy()
            changed[self.title][10:25, left:left+8] = 190
            self.assertIn("牌名", check(changed))
        changed = pulse.copy()
        changed[self.portrait] = 30
        self.assertIn("卡圖", check(changed))
        self.read.side_effect = lambda engine, tile: []
        self.assertIn("牌名", check(pulse))

    def test_retry_anchors_all_three_animated_regions(self):
        self.assertEqual(self.check_frames(self.frame, self.flash, self.frame, self.flash), "通過")
        self.assertEqual(self.read.call_count, 3)

    def check_button_animation(self, final):
        return self.check_frames(self.frame, final, self.frame, final)

    def test_two_labels_survive_dark_panel_pulse_or_text_dimming(self):
        for source, value in ((25, 45), (225, 205)):
            final = self.frame.copy()
            panel = final[self.buttons]
            panel[panel == source] = value
            self.assertEqual(self.check_button_animation(final), "通過")

    def test_button_retry_uses_both_native_labels_together(self):
        final = self.frame.copy()
        final[self.buttons][10:25, 90:150] = 220
        def read(engine, tile):
            rows = self.ocr(engine, tile)
            if tile.shape[1] == 202:
                return [(s, box/2, p) for s, box, p in rows]
            return rows[:1]
        self.read.side_effect = read
        self.assertEqual(self.check_button_animation(final), "通過")
        self.assertEqual(self.read.call_count, 2)

    def test_missing_duplicate_or_swapped_buttons_block_fallback(self):
        final = self.frame.copy()
        final[self.buttons][final[self.buttons] == 225] = 205
        a, b = self.ocr(None, self.frame[self.buttons])
        for rows in ([a], [a, a, b], [(a[0], b[1], .98), (b[0], a[1], .98)]):
            self.read.side_effect = None
            self.read.return_value = rows
            self.assertIn("商店按鈕", self.check_button_animation(final))

    def test_panel_pulse_does_not_cover_changed_stroke_or_overlay(self):
        for y in (65, 165):
            final = self.frame.copy()
            panel = final[self.buttons]
            panel[panel == 25] = 45
            panel[y:y+12, 11:16] = 45
            self.assertIn("商店按鈕", self.check_button_animation(final))
        final = self.frame.copy()
        final[self.buttons][:, 90:] = 180
        self.assertIn("商店按鈕", self.check_button_animation(final))

    def test_changed_text_and_hidden_button_never_pass(self):
        for roi, y, label in ((self.round, 10, "回合"), (self.buttons, 65, "商店按鈕"),
                              (self.buttons, 165, "商店按鈕"), (self.title, 10, "牌名")):
            changed = self.flash.copy()
            changed[roi][y:y+15, 11:45] = 25
            self.assertIn(label, self.check_frames(self.frame, self.flash, self.frame, changed))

    def test_wrong_name_or_ambiguous_anchor_rejected(self):
        for labels in (["柔依"], ["希格斯", "希格斯"], ["希格斯", "柔依"]):
            def rows(engine, tile):
                if tile.shape[1] == 316:
                    return [(name, np.array([[18, 20], [134, 50]]), .99) for name in labels]
                return self.ocr(engine, tile)
            self.read.side_effect = rows
            self.assertIn("牌名", self.check_frames(self.frame, self.flash, self.frame, self.flash))

    def test_extra_glyph_outside_title_box_is_not_background(self):
        changed = self.flash.copy()
        changed[self.title][10:25, 70:80] = 230
        self.assertIn("牌名", self.check_frames(self.frame, self.flash, self.frame, changed))

    def test_portrait_and_coin_change_cannot_use_text_fallback(self):
        frame = self.flash.copy()
        frame[self.coins][1:5, 1:5] = 250
        frame[self.portrait] = 0
        reason = self.check_frames(self.frame, self.flash, self.frame, frame)
        self.assertIn("金幣", reason)
        self.assertIn("卡圖", reason)
        self.assertEqual(self.check_frames(frame, frame), "目標格卡圖不符")

    def test_lost_control_after_anchor_ocr(self):
        self.assertEqual(self.check_frames(self.frame, self.flash, self.frame, None), "視窗或控制狀態已變")
        self.clock.monotonic.side_effect = [1, 2, 3, 26]
        self.assertEqual(self.check_frames(self.frame, self.flash, self.frame, self.flash), "畫面已過期")
