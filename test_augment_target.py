import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import pc_tft_fly_v3_yolo as tft


class DimStageTests(unittest.TestCase):
    def test_empty_dim_stage_retries_with_contrast(self):
        frame = np.full((720, 1280, 3), 18, np.uint8)
        frame[10:20, 512:530] = 104
        with patch.object(tft, "read_ocr", side_effect=[[], [("3-2", None, .99)]]) as read:
            self.assertEqual(tft.match_stage(frame, object()), "3-2")
        first, retry = [call.args[1] for call in read.call_args_list]
        self.assertLess(retry.shape[1], first.shape[1])
        self.assertEqual(np.ptp(retry), 255)

    def test_do_not_override_other_round_or_guess_on_blank_frame(self):
        frame = np.full((720, 1280, 3), 18, np.uint8)
        with patch.object(tft, "read_ocr", return_value=[]) as read:
            self.assertIsNone(tft.match_stage(frame, object()))
            read.assert_called_once()
        frame[10:20, 512:530] = 104
        with patch.object(tft, "read_ocr", return_value=[("3-3", None, .99)]) as read:
            self.assertEqual(tft.match_stage(frame, object()), "3-3")
            read.assert_called_once()


class AugmentSheetTests(unittest.TestCase):
    def setUp(self):
        self.reader = tft.AugmentReader()
        self.addCleanup(self.reader.close)
        self.now = 0.
        self.enterContext(patch.object(tft.time, "monotonic", side_effect=lambda: self.now))
        self.addCleanup(self.enterContext(patch.object(tft, "move_and_click")).assert_not_called)
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        self.cards = [(.278, .49, .85), (.5, .49, .85), (.722, .49, .85)]

    def test_scan_keeps_original_three_card_coordinates_and_text(self):
        def rows(sheet):
            stride = sheet.shape[1] // 3
            box = np.array([[23, 51], [165, 51], [165, 85], [23, 85]])
            return [(box + (stride*i, 0), name, .94)
                    for i, name in enumerate(("甲甲", "乙乙", "丙丙"))], None

        direct = tft.scan_augment_cards(self.frame, self.cards, rows)
        isolated = self.reader.augment_sheet_engine("3-2", "首讀", lambda: True, 25.)
        with patch.object(tft, "_augment_cpu_engine", return_value=rows), \
             patch.object(self.reader, "_run", side_effect=lambda fn, args, *_: fn(*args)) as run:
            actual = tft.scan_augment_cards(self.frame, self.cards, isolated)
        run.assert_called_once()
        self.assertEqual(len(actual), 3)
        for (_, expected), (_, got) in zip(direct, actual, strict=True):
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0][::2], expected[0][::2])
            np.testing.assert_array_equal(got[0][1], expected[0][1])

    def test_hung_sheet_discards_frame_and_respects_remaining_budget(self):
        for kind, deadline in (("首讀", 25.), ("全格補讀", 1.25)):
            self.now = 0.
            pool = self.reader.pool = Mock()
            job = pool.apply_async.return_value
            job.ready.return_value = False
            job.wait.side_effect = lambda delay: setattr(self, "now", self.now + delay)
            engine = self.reader.augment_sheet_engine("3-2", kind, lambda: True, deadline)
            with self.assertRaises(tft.MatchFrameExpired):
                engine(self.frame)
            self.assertAlmostEqual(self.now, min(8., deadline))
            pool.terminate.assert_called_once()
            job.get.assert_not_called()
            self.assertIsNone(self.reader.pool)

    def test_empty_read_is_distinct_from_interrupted_or_expired(self):
        with patch.object(self.reader, "_run", return_value=[]):
            engine = self.reader.augment_sheet_engine("2-1", "首讀", lambda: True, 5.)
            self.assertEqual(tft.read_ocr(engine, self.frame), [])
            lost = self.reader.augment_sheet_engine("2-1", "首讀", lambda: False, 5.)
            with self.assertRaises(tft.MatchFrameExpired):
                lost(self.frame)
            self.now = 5.
            with self.assertRaises(tft.MatchFrameExpired):
                engine(self.frame)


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

    def animated(self, text="TRAIN II"):
        frame = self.screen(text=text)
        crop = tft.augment_crop(frame, *self.card[:2])
        cv2.line(crop, (40, 210), (40, 237), (245, 245, 245), 3)
        return frame

    def verify_name(self, *frames, required=False):
        self.capture = Mock(side_effect=frames)
        return tft.verify_augment_target(
            self.before, self.card, self.band, "3-2", None, self.capture, 25,
            expected_title="戰鬥訓練II", require_text=required)

    def test_stable_selection_needs_no_extra_ocr(self):
        self.assertEqual(self.verify_name(self.before, self.before), "通過")
        self.ocr.assert_not_called()

    def test_meter_title_needs_exact_same_meter_in_live_frame(self):
        recent = self.animated()
        for fresh, expected in (("4/4拍", "通過"), ("3/4拍", "所選卡標題已變")):
            self.ocr.side_effect = [[("4/4拍", self.box, .99)], [(fresh, self.box, .99)]]
            self.assertEqual(tft.verify_augment_target(
                self.before, self.card, self.band, "3-2", None, lambda: recent, 25,
                expected_title="4/4拍"), expected)
        for invalid in ("拍", "空", "44拍", "4/4", "4/4拍+"):
            self.assertEqual(tft._anchor_line([(invalid, self.box, .99)], 360, 60, 0), ("", None))

    def test_rerolled_title_split_tier_and_variant_characters(self):
        recent = self.animated()
        left = np.array([[120, 15], [225, 45]])
        right = np.array([[228, 15], [240, 45]])
        self.ocr.side_effect = [[("Ⅰ", right, .98), ("治愈灵球", left, .97)],
                                [("治愈靈球I", self.box, .96)]]
        self.assertEqual(tft.verify_augment_target(
            self.before, self.card, self.band, "3-2", None, lambda: recent, 25,
            expected_title="治愈靈球I"), "通過")
        self.assertEqual(self.ocr.call_count, 2)

    def test_only_isolated_edge_square_is_ignored(self):
        for symbol, x, allowed in (("■", 20, True), ("□", 330, True), ("■", 245, False),
                                   ("+", 20, False), ("I", 330, False), ("II", 248, False)):
            rows = [("治愈灵球Ⅰ", self.box, .94), (symbol, np.array([[x, 15], [x+8, 45]]), .73)]
            self.assertEqual(tft._anchor_line(rows, 361, 60, 0)[0] == "治愈靈球I", allowed)

    def test_split_tier_requires_aligned_adjacent_boxes(self):
        for x, y, probability in ((230, 15, .94), (280, 15, .98), (245, 27, .91), (245, 15, .55)):
            rows = [("治愈靈球", self.box, .96), ("I", np.array([[x,y],[x+7,y+30]]), probability)]
            self.assertEqual(tft._anchor_line(rows, 361, 60, 0), ("", None))

    def test_partial_word_requires_complete_second_read(self):
        recent = self.animated()
        self.ocr.side_effect = [[("光四射", self.box, .98)], [("鳞光四射", self.box*2, .96)]]*2
        self.assertEqual(tft.verify_augment_target(
            self.before, self.card, self.band, "2-1", None, lambda: recent, 25,
            expected_title="鱗光四射"), "通過")
        self.assertEqual(self.ocr.call_count, 4)

    def test_explicit_tier_or_plus_conflict_cannot_retry(self):
        for wrong in ("治愈靈球II", "治愈靈球I+", "治愈靈球1", "治愈靈球川"):
            self.ocr.side_effect = [[(wrong, self.box, .96)]]
            self.assertNotEqual(tft.verify_augment_target(
                self.before, self.card, self.band, "3-2", None, lambda: self.animated(), 25,
                expected_title="治愈靈球I"), "通過")

    def tier_image(self, bars):
        image = np.zeros((60,361,3),np.uint8)
        for x in range(118,230,28):
            cv2.rectangle(image,(x,16),(x+24,43),(235,235,235),2)
        for i in range(bars):
            x = 232+9*i
            image[18:41,x:x+4] = 235
        return image

    def test_healing_orb_serif_tier_and_animated_card_edge(self):
        img = np.zeros((60,482,3),np.uint8)
        img[:,43:45] = img[:,438:441] = 255
        for x in range(175,287,28):
            img[18:45,x:x+26] = 235
        for x in (288,298):
            img[22:43,x+1:x+5] = 235
            img[[22,42],x:x+6] = 235
        known = tft.augment_catalog_titles()
        for name in ("治愈靈球","治愈靈球I","治愈靈球II","治癒靈球"):
            self.assertEqual(tft.visible_augment_tier(name,img,known),"治癒靈球II")
        img[32:34,298:304] = 0
        self.assertEqual(tft.visible_augment_tier("治癒靈球",img,known),"治癒靈球")

    def test_recover_roman_strokes_only_with_catalog_and_same_stem(self):
        img = self.tier_image(2)
        known = tft.augment_catalog_titles()
        for name in ("電音高潮", "資本利得"):
            self.assertIn(name+"ii",known)
            for noise in ("","1","I","1I"):
                self.assertEqual(tft.visible_augment_tier(name+noise,img,known),name+"II")
            for suffix in ("+", "III", "2", "川"):
                self.assertEqual(tft.visible_augment_tier(name+suffix,img,known),name+suffix)
            for bars in (0,1,3):
                self.assertEqual(tft.visible_augment_tier(name,self.tier_image(bars),known),name)
        self.assertEqual(tft.visible_augment_tier("資本利得",img,set()),"資本利得")
        img[27:32,235:248] = 235
        self.assertEqual(tft.visible_augment_tier("資本利得",img,known),"資本利得")

    def test_prismatic_noise_requires_three_visible_bars_and_catalog(self):
        stem = "潘朵拉的道具"
        known = tft.augment_catalog_titles()
        for noise in ("I川I", "！I", "!I"):
            for bars in (0, 1, 2, 3, 4):
                image = self.tier_image(bars)
                for x in (62, 90):
                    cv2.rectangle(image, (x,16), (x+24,43), (235,235,235), 2)
                image = np.roll(image, 22, axis=1)
                self.assertEqual(tft.visible_augment_tier(stem+noise, image, known),
                                 stem+("III" if bars == 3 else noise))
                self.assertEqual(tft.visible_augment_tier(stem+noise, image, set()), stem+noise)

    def test_tier_must_survive_fresh_and_final_frames(self):
        before = self.before.copy()
        crop = tft.augment_crop(before,*self.card[:2])
        crop[195:255] = self.tier_image(2)
        changed = before.copy()
        tft.augment_crop(changed,*self.card[:2])[195:255] = self.tier_image(1)
        self.ocr.return_value = [("資本利得1",self.box,.98)]
        for recent, last, valid in ((before,before,True),(changed,changed,False),(before,changed,False)):
            samples = iter([recent,last,last,last])
            reason = tft.verify_augment_target(
                before,self.card,self.band,"2-1",None,samples.__next__,25,
                expected_title="資本利得II",require_text=True,known_titles=tft.augment_catalog_titles())
            self.assertEqual(reason=="通過",valid,reason)

    def test_fight_or_flight_needs_all_four_glyphs_and_tier(self):
        import base64
        # 20270101-123115 4-2-field04, title only, 128x28 one-bit mask.
        data = (
            "AAcQAAAAAAAHEAAAAAAAAAAHPA/fjmAABzwP+OAAAAAABz4P347gAAc+D/jgAAAAAAcODNmOcAAHDg/4"
            "4AAAAAAHBgzZjnAABwYOGf/w/D////8P344w////Dhn/8Pge////D9+OIP///w4b//B4Hv///wAADgj/"
            "//8OH4BweB4AB4AAAA/4AAeAD/8AcHgeAAeAD///+AAHgA/7/nB4Hn/jjg//v/B/444P+f5weB5/444M"
            "c74Af+OOAMH+cHgef+OeDnOOMH/jngDBjmB4HnDjnA//jnBw45wMwY5geB5w45wP/45wcOOcDPmOYHge"
            "cOP8DHOH4HDj/Az5/nB4Hn/j+A5zh+B/4/gM+f5geB5/4fgP/4fgf+H4DMH+4Hgef+HwD/+HwH/h8AzB"
            "h+B4HgAB4gBwB8AAAeIMwYPgeB4AMeMAcAeQADHjDMGDgHgeB/Pjn//HmAfz44z5gAB4Hv/385//z5j/"
            "9/OP/YAYeB7/3/Of/9/Y///zn/nAOHge/B9/AHB/+Pwffx+B//j8P8A+PwBw+fjAPj8cAf/wAAAAHB4A"
            "cHDwABgeAAB/4AAAAAAAAFAAYAAAAAAAAAAAAA=="
        )
        tile = np.zeros((71,481,3),np.uint8)
        bits = np.unpackbits(np.frombuffer(base64.b64decode(data),np.uint8))
        tile[23:51,175:303] = bits.reshape(28,128,1)*255
        known = tft.augment_catalog_titles()
        check = tft.confirmed_fight_or_flight
        self.assertEqual(check("或或跑II",tile,known)[0],"或戰或跑II")
        for label in ("或或跑I","或或跑III","或或跑1I","戰鬥訓練II"):
            self.assertIsNone(check(label,tile,known))
        for start,end in ((203,231),(297,303)):
            changed = tile.copy()
            changed[:,start:end] = 0
            self.assertIsNone(check("或或跑II",changed,known))

    def test_title_catalog_is_independent_of_guide(self):
        names = tft.augment_catalog_titles()
        self.assertTrue({"中堅自強","大家來抱抱ii","生日禮物"} <= names)
        self.assertNotIn("中自強",names)

    def test_partial_read_does_not_start_retry_after_deadline(self):
        self.clock.monotonic.return_value = 25
        self.ocr.return_value = [("治愈靈球", self.box, .97)]
        label, _ = tft.augment_anchor_detail(self.before, self.card, self.band, None,
                                              expected="治愈靈球I", expires=25)
        self.assertEqual(label, "治愈靈球")
        self.ocr.assert_called_once()

    def test_missing_tier_needs_two_explicit_matching_reads(self):
        crop = tft.augment_crop(self.before, *self.card[:2])
        rows = [("治愈靈球", self.box + [0, 190], .99)]
        for enlarged, native, expected in (("I", "Ⅰ", "I"), ("II", "I", ""), ("1", "I", ""),
                                            ("+", "＋", "+"), ("I", "", "")):
            self.ocr.side_effect = [[("治愈靈球"+enlarged, (self.box+[0, 3])*1.6, .95)],
                                    [("治愈靈球"+native, self.box+[0, 3], .98)]]
            actual, _ = tft.read_augment_card(None, crop, set(), rows=rows)
            self.assertEqual(actual, "治愈靈球"+expected)

    def test_single_glyph_reread_still_requires_exact_title_on_both_frames(self):
        name = "魂力覺醒"
        wrong = [("魂力景醒", self.box, .94)]
        enlarged = [(name, self.box * 2, .98)]
        recent = self.animated()
        self.ocr.side_effect = [wrong, enlarged, wrong, enlarged]
        self.assertEqual(tft.verify_augment_target(
            self.before, self.card, self.band, "3-2", None, lambda: recent, 25,
            expected_title=name, known_titles={name}), "通過")
        self.assertEqual(self.ocr.call_count, 4)
        for retry in (wrong, [], [(name, self.box * 2 + (48, 0), .99)]):
            self.ocr.side_effect = [wrong, retry]
            self.assertEqual(tft.verify_augment_target(
                self.before, self.card, self.band, "3-2", None, lambda: recent, 25,
                expected_title=name, known_titles={name}), "所選卡標題不符")

    def test_glyph_reread_excludes_real_or_ambiguous_titles_and_tiers(self):
        name = "魂力覺醒"
        for known in (set(), {name, "魂力景醒"}, {name, "魂力夢醒"}):
            self.assertFalse(tft._retry_title_glyph("魂力景醒", name, known))
        for suffix in ("I", "II", "+", "2"):
            self.assertFalse(tft._retry_title_glyph("魂力景醒"+suffix, name+suffix, {name+suffix}))
        self.assertFalse(tft._retry_title_glyph("魂能景醒", name, {name}))

    def test_outer_animation_requires_original_and_live_text(self):
        recent = self.animated()
        self.assertFalse(tft.same_augment_title(self.before, recent, self.card, self.band, sending=True))
        self.assertEqual(self.verify_name(recent, recent), "通過")
        self.assertEqual(self.ocr.call_count, 2)
        self.assertEqual(self.capture.call_count, 2)

    def test_animation_starts_during_confirmation(self):
        recent = self.animated()
        self.assertEqual(self.verify_name(self.before, recent, recent, recent), "通過")
        self.assertEqual(self.capture.call_count, 4)

    def test_visual_mismatch_still_blocks_identical_ocr(self):
        for text in ("TRAIN I", "TRAIN III", "TRAIN II+", "TRAIM II", ""):
            wrong = self.animated(text)
            with self.subTest(text=text):
                self.assertNotEqual(self.verify_name(wrong, wrong), "通過")

    def test_animated_final_frame_must_preserve_suffix(self):
        recent, wrong = self.animated(), self.animated("TRAIN II+")
        self.assertEqual(self.verify_name(recent, wrong, recent, wrong), "驗證期間換牌")

    def test_changed_or_unreadable_label_cannot_be_recovered(self):
        recent = self.animated()
        other = [("戰鬥訓練III", self.box, .95)]
        exact = self.ocr.return_value
        self.ocr.side_effect = [exact, other]
        self.assertEqual(self.verify_name(recent), "所選卡標題已變")
        self.ocr.side_effect = [exact, [], []]
        self.assertNotEqual(self.verify_name(recent, recent), "通過")
        self.ocr.side_effect = [other]
        self.assertNotEqual(self.verify_name(recent), "通過")

    def test_recovered_title_must_be_read_even_if_pixels_match(self):
        self.ocr.return_value = []
        self.assertNotEqual(self.verify_name(self.before, required=True), "通過")
        self.ocr.assert_called_once()

    def test_same_name_in_different_box_does_not_authorize(self):
        moved = [("戰鬥訓練II", self.box + [24, 0], .96)]
        self.ocr.side_effect = [self.ocr.return_value, moved, moved]
        recent = self.animated()
        self.assertNotEqual(self.verify_name(recent, recent), "通過")

    def test_ordinary_retry_survives_missing_fallback_ocr(self):
        self.ocr.return_value = []
        self.assertEqual(self.verify_name(self.animated(), self.before, self.before), "通過")

    def test_blank_original_retry_requires_matching_live_title_and_strokes(self):
        frame = self.animated()
        large = [("戰鬥訓練II", self.box * 2, .96)]
        self.ocr.side_effect = [[], large, self.ocr.return_value]
        self.assertEqual(self.verify_name(frame, frame), "通過")
        self.assertEqual(self.ocr.call_count, 3)
        self.assertEqual(self.capture.call_count, 2)
        self.ocr.side_effect = [[], large, [("戰鬥訓練III", self.box, .96)]]
        self.assertEqual(self.verify_name(frame), "所選卡標題已變")

    def test_blank_retry_cannot_override_conflicting_tier(self):
        self.ocr.side_effect = [[], [("戰鬥訓練III", self.box * 2, .96)]]
        self.assertEqual(self.verify_name(self.animated()), "所選卡標題不符")
        self.assertEqual(self.capture.call_count, 1)

    def test_rejected_boxes_are_not_a_blank_original(self):
        self.ocr.side_effect = [[("戰鬥訓練III", self.box, .12)]]
        self.assertEqual(self.verify_name(self.animated(), self.animated()), "所選卡標題不符")
        self.ocr.assert_called_once()

    def test_expired_blank_does_not_start_enlargement(self):
        self.ocr.return_value = []
        self.clock.monotonic.side_effect = [1, 25, 25]
        self.assertEqual(self.verify_name(self.animated()), "畫面已過期")
        self.ocr.assert_called_once()

    def test_no_final_capture_when_validation_budget_has_expired(self):
        self.clock.monotonic.side_effect = [1, 25]
        self.assertEqual(self.verify_name(self.before), "畫面已過期")
        self.capture.assert_called_once()

    def test_expiry_and_interruption_while_reading_anchor(self):
        recent = self.animated()
        self.assertEqual(self.verify_name(recent, None), "視窗或控制狀態已變")
        self.clock.monotonic.side_effect = [1, 1, 25]
        self.assertEqual(self.verify_name(recent), "畫面已過期")
        self.assertEqual(self.capture.call_count, 1)

    def recovered(self, mutate=None):
        blank = [("", "保留說明", None)] * 3
        stride = max(int(.70*len(tft.augment_crop(self.before, x, y))) for x, y, _ in self.cards) + 16
        rows = [(title, self.box + [0, 210+i*stride-15], .95)
                for i, title in enumerate(("向上流動", "回收再利用", "珠光蓮花"))]
        if mutate:
            mutate(rows)
        self.ocr.return_value = rows
        return tft.recover_augment_titles(self.before, self.cards, blank, None)

    def test_empty_sheet_recovery_preserves_card_order_and_description(self):
        result = self.recovered(lambda rows: rows.reverse())
        self.assertEqual([r[0] for r in result], ["向上流動", "回收再利用", "珠光蓮花"])
        self.assertEqual(result[1][1], "回收再利用 保留說明")
        self.assertTrue(all(0 < top < bottom <= .70 for _, _, (top, bottom) in result))

    def test_missing_duplicate_and_unaligned_rows_stay_unconfirmed(self):
        self.assertIsNone(self.recovered(lambda rows: rows.pop()))
        self.assertIsNone(self.recovered(lambda rows: rows.append(rows[1])))
        for dx, dy, confidence in ((80, 0, .95), (0, 36, .95), (0, 0, .50)):
            def change(rows):
                title, box, _ = rows[1]
                rows[1] = (title, box + [dx, dy], confidence)
            self.assertIsNone(self.recovered(change))

    def test_recovery_does_not_replace_read_cards(self):
        self.assertIsNone(tft.recover_augment_titles(self.before, self.cards, self.readings, None))
        self.assertIsNone(tft.recover_augment_titles(
            self.before, [self.card]*3, [("", "", None)]*3, None))
        self.ocr.assert_not_called()

    def test_card_read_aborts_on_expiry_without_returning_partial_choices(self):
        scans = [(self.before, [])]*3
        with patch.object(tft, "read_augment_card", return_value=("標題", "", self.band)) as read:
            safe = Mock(side_effect=[True, False])
            self.assertIsNone(tft.read_augment_choices(self.before, self.cards, scans, set(), None, safe))
            read.assert_called_once()
            self.assertIsNone(tft.read_augment_choices(self.before, self.cards, scans, set(), None, lambda: False))
            read.assert_called_once()


class AugmentTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.enterContext(patch.object(tft, "time")).monotonic.side_effect = lambda: self.now
        self.factory = self.enterContext(patch.object(tft.multiprocessing, "get_context")).return_value.Pool
        self.pool = self.factory.return_value
        self.reader = tft.AugmentReader()
        self.addCleanup(self.reader.close)
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.cards = AugmentTargetTests.cards
        self.scans = [(tft.augment_crop(self.frame, *card[:2]), []) for card in self.cards]

    def read(self, deadline=125., safe=lambda: True):
        return tft.read_augment_choices(self.frame, self.cards, self.scans, set(), None, safe,
                                        reader=self.reader, deadline=deadline, stage="2-1")

    def pending(self):
        def wait(delay):
            self.assertGreater(delay, 0)
            self.assertLessEqual(delay, .05)
            self.now += delay
        job = Mock()
        job.ready.return_value = False
        job.wait.side_effect = wait
        return job

    def done(self, title):
        job = Mock()
        job.ready.return_value = True
        job.get.return_value = (title, title, (.3, .4))
        return job

    def test_second_card_stall_discards_first_and_restarts_on_fresh_frame(self):
        hung = self.pending()
        self.pool.apply_async.side_effect = [self.done("舊"), hung]
        self.assertIsNone(self.read())
        self.assertAlmostEqual(self.now, 108.)
        self.assertEqual(self.pool.apply_async.call_count, 2)
        hung.get.assert_not_called()
        self.pool.terminate.assert_called_once()
        fresh = Mock()
        self.factory.return_value = fresh
        fresh.apply_async.side_effect = [self.done(s) for s in ("左", "中", "右")]
        self.assertEqual([r[0] for r in self.read()], ["左", "中", "右"])
        self.assertEqual(self.factory.call_count, 2)
        fresh.terminate.assert_not_called()

    def test_remaining_frame_budget_overrides_card_limit(self):
        self.pool.apply_async.return_value = self.pending()
        self.assertIsNone(self.read(deadline=100.12))
        self.assertAlmostEqual(self.now, 100.12)
        self.pool.terminate.assert_called_once()

    def test_hung_verification_ocr_aborts_without_second_frame_or_click(self):
        job = self.pending()
        self.reader.pool = self.pool
        self.pool.apply_async.return_value = job
        capture = Mock(return_value=self.frame)
        with patch.object(tft, "same_augment_title", return_value=False):
            result = self.reader.verify(self.frame, self.cards[0], (.2, .5), "3-2", capture,
                                        lambda: True, 125., expected_title="電音高潮I")
        self.assertIn("中止", result)
        self.assertAlmostEqual(self.now, 104.)
        self.assertIs(self.pool.apply_async.call_args.args[0], tft._read_isolated_ocr)
        self.pool.terminate.assert_called_once()
        capture.assert_called_once()
        job.get.assert_not_called()

    def test_cold_start_never_uses_more_than_original_frame_budget(self):
        self.pool.apply_async.return_value = self.pending()
        with patch.object(tft, "same_augment_title", return_value=False):
            result = self.reader.verify(self.frame, self.cards[0], (.2, .5), "3-2",
                                        lambda: self.frame, lambda: True, 100.2,
                                        expected_title="電音高潮I")
        self.assertIn("中止", result)
        self.assertAlmostEqual(self.now, 100.2)
        self.pool.terminate.assert_called_once()

    def test_verification_roundtrips_boxes_and_rejects_late_results(self):
        box = np.array([[15, 20], [50, 40]])
        job = self.done("unused")
        job.get.return_value = [("4/4拍", box, .99)]
        self.pool.apply_async.return_value = job
        def probe(before, card, band, stage, engine, capture, expires):
            text, points, score = tft.read_ocr(engine, self.frame)[0]
            np.testing.assert_array_equal(points, box)
            self.assertEqual((text, score), ("4/4拍", .99))
            return "通過"
        with patch.object(tft, "verify_augment_target", side_effect=probe):
            args = self.frame, self.cards[1], (.2, .5), "3-2", Mock(), lambda: True, 100.1
            self.assertEqual(self.reader.verify(*args), "通過")
            job.get.side_effect = lambda: setattr(self, "now", 100.2) or job.get.return_value
            self.assertIn("中止", self.reader.verify(*args))
        self.pool.terminate.assert_called_once()

    def test_loss_of_control_while_waiting_cancels_before_next_card(self):
        self.pool.apply_async.return_value = self.pending()
        self.assertIsNone(self.read(safe=lambda: self.now < 100.04))
        self.assertAlmostEqual(self.now, 100.05)
        self.pool.apply_async.assert_called_once()
        self.pool.terminate.assert_called_once()

    def test_expired_frame_never_starts_process(self):
        self.assertIsNone(self.read(deadline=self.now))
        self.factory.assert_not_called()

    def test_late_result_is_not_used(self):
        job = self.done("逾時")
        job.get.side_effect = lambda: setattr(self, "now", 108.) or job.get.return_value
        self.pool.apply_async.return_value = job
        self.assertIsNone(self.read())
        self.pool.terminate.assert_called_once()

    def test_worker_error_is_not_an_empty_card(self):
        job = self.done("")
        job.get.side_effect = RuntimeError("OCR unavailable")
        self.pool.apply_async.return_value = job
        self.assertIsNone(self.read())
        self.pool.terminate.assert_called_once()

    def test_worker_uses_existing_rows_without_loading_cpu_ocr(self):
        crop = self.scans[0][0]
        box = np.array([[50, 100], [180, 100], [180, 126], [50, 126]])
        with patch.object(tft, "_augment_cpu_engine") as cpu:
            result = tft._read_isolated_card(crop, [("向上流動", box, .99)], {"向上流動"}, crop, "第1格")
        self.assertEqual(result[0], "向上流動")
        cpu.assert_not_called()
