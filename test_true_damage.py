import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import pc_tft_fly_v3_yolo as tft


ACCUMULATE, COLLECT = tft.TRUE_DAMAGE_LABELS


def dialog(labels=(ACCUMULATE, COLLECT), vertical=False):
    image = Image.new("RGB", (1280, 720), "#18283a")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("msjhbd.ttc", 17)
    for index, label in enumerate(labels):
        x, y = (640, 350+90*index) if vertical else (486+307*index, 490)
        draw.rectangle((x-68, y-21, x+68, y+21), fill="#133951", outline="#caa865", width=2)
        draw.text((x, y), label, font=font, fill="#ffefbd", anchor="mm")
    return np.asarray(image)[:, :, ::-1].copy()


def ocr_rows(*labels, confidence=.98):
    return [(label, np.array([[40, 26], [200, 26], [200, 70], [40, 70]]) + [0, i*96], confidence)
            for i, label in enumerate(labels)]


class TrueDamageTests(unittest.TestCase):
    def setUp(self):
        self.frame = dialog()
        self.closed = dialog(())
        self.ocr = self.enterContext(patch.object(tft, "read_ocr", return_value=ocr_rows(ACCUMULATE, COLLECT)))
        self.enterContext(patch.object(tft.time, "sleep"))
        self.choose = Mock(return_value=COLLECT)
        self.click = Mock(return_value=True)
        self.guard = Mock(return_value=True)
        self.used = []

    def handle(self, *frames):
        self.capture = Mock(side_effect=frames)
        return tft.handle_true_damage(self.frame, "3-5", None, self.used,
                                      self.choose, self.capture, self.click, self.guard)

    def test_ordinary_frame_falls_through_without_ocr(self):
        self.frame = self.closed
        self.assertFalse(self.handle())
        self.ocr.assert_not_called()
        self.choose.assert_not_called()
        self.click.assert_not_called()

    def test_partial_ocr_demands_all_four_glyphs(self):
        self.ocr.return_value = ocr_rows("續累", "收取")
        buttons = tft.true_damage_buttons(self.frame, None)
        self.assertEqual(set(buttons), {ACCUMULATE, COLLECT})
        for wrong in ("收取金幣", "收取道具", "收取獎金"):
            self.assertFalse(tft.true_damage_buttons(dialog((ACCUMULATE, wrong)), None))

    def test_ambiguous_or_uncertain_text_never_clicks(self):
        for rows in (ocr_rows(ACCUMULATE), ocr_rows(COLLECT, COLLECT),
                     ocr_rows(ACCUMULATE, COLLECT, confidence=.50)):
            self.ocr.return_value = rows
            self.assertTrue(self.handle())
        self.choose.assert_not_called()
        self.click.assert_not_called()

    def test_both_choices_use_label_not_order(self):
        for vertical in (False, True):
            for labels in ((ACCUMULATE, COLLECT), (COLLECT, ACCUMULATE)):
                for index, choice in enumerate(labels):
                    self.used.clear()
                    self.click.reset_mock()
                    self.frame = dialog(labels, vertical)
                    self.ocr.return_value = ocr_rows(*labels)
                    self.choose.return_value = choice
                    self.assertTrue(self.handle(self.frame, self.frame, self.closed, self.closed))
                    self.click.assert_called_once()
                    x, y = self.click.call_args.args
                    expected = (640, 350+90*index) if vertical else (486+307*index, 490)
                    self.assertLessEqual(abs(x-expected[0]), 2)
                    self.assertLessEqual(abs(y-expected[1]), 2)
                    self.assertEqual(self.capture.call_count, 4)

    def test_missing_choice_is_not_replaced(self):
        self.choose.return_value = None
        self.assertTrue(self.handle(self.frame))
        self.click.assert_not_called()
        self.assertFalse(self.used)

    def test_changed_title_or_geometry_before_send(self):
        for invalid in (None, self.closed, self.frame[:-1], dialog((COLLECT, ACCUMULATE))):
            self.assertTrue(self.handle(invalid))
            self.assertTrue(self.handle(self.frame, invalid))
        self.click.assert_not_called()
        self.assertFalse(self.used)

    def test_reversed_second_read_is_not_trusted(self):
        self.ocr.side_effect = [ocr_rows(ACCUMULATE, COLLECT), ocr_rows(COLLECT, ACCUMULATE)]
        self.assertTrue(self.handle(self.frame))
        self.choose.assert_not_called()
        self.click.assert_not_called()

    def test_stage_change_or_unreadable_stage(self):
        changed = self.frame.copy()
        changed[5:15, 510:550] = 255
        for new_stage in (None, "3-6"):
            with patch.object(tft, "match_stage", return_value=new_stage):
                self.assertTrue(self.handle(self.frame, changed))
        self.click.assert_not_called()

    def test_stop_or_deadline_during_decision(self):
        def stop():
            self.guard.return_value = False
            return COLLECT

        self.choose.side_effect = stop
        self.assertTrue(self.handle(self.frame))
        self.assertTrue(self.handle())
        self.click.assert_not_called()

    def test_failed_click_is_not_repeated(self):
        self.click.return_value = False
        self.handle(self.frame, self.frame)
        self.handle()
        self.click.assert_called_once()
        self.choose.assert_called_once()

    def test_one_frame_disappearance_does_not_confirm(self):
        with patch("builtins.print") as log:
            self.handle(self.frame, self.frame, self.closed, self.frame, self.closed, self.frame)
            self.assertIn("介面關閉確認=False", log.call_args.args[0])
        self.handle()
        self.click.assert_called_once()

    def test_fly_only_sees_two_available_outputs_without_bias(self):
        fly = Mock()
        pn = np.zeros(24, dtype=np.float32)
        for code, label in (("WAIT", ACCUMULATE), ("LOOT_ORB", COLLECT), ("SELL", None)):
            fly.forward.return_value = (tft.ACT_IDX[code], [])
            self.assertEqual(tft.fly_reward_label(fly, pn, 80, 25, "3-5"), label)
            inputs, mask, bias = fly.forward.call_args.args
            self.assertEqual(set(np.flatnonzero(mask)), {tft.ACT_IDX["WAIT"], tft.ACT_IDX["LOOT_ORB"]})
            self.assertFalse(bias.any())
            self.assertFalse(fly.forward.call_args.kwargs["record"])
            self.assertAlmostEqual(inputs[5], .5)
        self.assertFalse(pn.any())
        fly.commit.assert_not_called()
        fly.learn.assert_not_called()

    def test_inference_preserves_real_fly_learning_state(self):
        fly = tft.DrosophilaBrain(device="cpu")
        fly.last_kc = tft.torch.ones(fly.n_kc)
        fly.steps = 17
        tensors = ("last_kc", "eligibility", "W_pn_kc", "W_kc_mbon")
        before = {key: getattr(fly, key).clone() for key in tensors}
        result = tft.fly_reward_label(fly, None, 55, 29, "3-5")
        self.assertIn(result, tft.TRUE_DAMAGE_LABELS)
        self.assertEqual(fly.steps, 17)
        for key, saved in before.items():
            self.assertTrue(tft.torch.equal(saved, getattr(fly, key)), key)
