"""選秀追蹤離線測試，不執行遊戲輸入。"""
from pathlib import Path
import math
import unittest
import cv2
import numpy as np
from tft_carousel import carousel_visible, intercept, ring_units, tactician, contact, should_stop_carousel
import pc_tft_fly_v3_yolo as game


def at(a, score=.8):
    return (.5+.111*math.cos(a), .397+.132*math.sin(a), score)


class CarouselTests(unittest.TestCase):
    def test_side_spawn_is_outside_ring(self):
        from tft_carousel import on_ring
        self.assertFalse(on_ring((.23,.569)))
        self.assertFalse(on_ring((.715,.62)))
        self.assertFalse(on_ring(None))
        self.assertTrue(on_ring((.5,.587)))

    def test_release_and_contact(self):
        folder = Path(__file__).parent / "tft_yolo_dataset/raw_images"
        spawn = tactician(cv2.imread(str(folder/"tft_0081_manual.jpg")))
        moving = tactician(cv2.imread(str(folder/"tft_0093_manual.jpg")))
        self.assertGreater(spawn[1],.62)
        self.assertLess(moving[1],.62)
        self.assertFalse(contact(spawn,[at(math.pi/2)]))
        self.assertTrue(contact((.5,.54),[at(math.pi/2)]))
        self.assertFalse(contact(None,[at(math.pi/2)]))

    def test_frame(self):
        raw = Path(__file__).parent / "tft_yolo_dataset/raw_images/tft_0081_manual.jpg"
        frame = cv2.imread(str(raw))
        self.assertTrue(carousel_visible(frame))
        self.assertTrue(carousel_visible(cv2.resize(frame,(1920,1057))))
        frame[int(.85*len(frame)):] = 0
        self.assertFalse(carousel_visible(frame))

    def test_select_lower_target_and_project(self):
        bottom = math.pi/2
        for velocity in (-.45,.45):
            angles = [0,bottom,math.pi,-bottom]
            before = [at(a) for a in angles]
            now = [at(a+velocity*.2) for a in angles]
            target,heading = intercept(before,now,.2)
            self.assertAlmostEqual(target[0],at(bottom+.65*velocity)[0])
            self.assertAlmostEqual(target[1],at(bottom+.65*velocity)[1])
            later = [at(a+velocity*.9) for a in angles]
            nxt,_ = intercept([at(a+velocity*.7) for a in angles],later,.2,heading)
            self.assertAlmostEqual(nxt[0],at(bottom+1.35*velocity)[0])

    def test_target_change_and_guards(self):
        self.assertIsNone(intercept([],[],.2))
        self.assertIsNone(intercept([at(1)],[at(1)],2.))
        self.assertIsNone(intercept([at(1)],[at(1,.41)],.2))
        self.assertIsNone(intercept([at(1)],[at(2)],.2))
        target,_ = intercept([at(1),at(2)],[at(2.05)],.25,1)
        self.assertLess(target[0],.5)

    def test_zero_candidate_grace_period_allows_badge_recovery(self):
        self.assertFalse(should_stop_carousel(released=True, zero_candidate_streak=2,
                                              ring_track_fail_sec=.4)[0])
        self.assertFalse(should_stop_carousel(released=True, zero_candidate_streak=3,
                                              ring_track_fail_sec=.4)[0])
        self.assertTrue(should_stop_carousel(released=True, zero_candidate_streak=4,
                                             ring_track_fail_sec=.4)[0])

    def test_return_field_addition_survives_small_carousel_alignment_shift(self):
        baseline = (set(range(9)), ((500,400),(620,400)), [])
        first = ([(505,402),(620,400),(740,400)], [(408+121*i,690) for i in range(9)], None)
        second = ([(503,401),(621,402),(740,400)], [(408+121*i,690) for i in range(9)], None)
        strict = lambda p, xs: next((q for q in xs if abs(q[0]-p[0])<30 and abs(q[1]-p[1])<32), None)
        self.assertEqual(game.draft_new_unit(baseline,[first,second],strict), (True,(740,400)))

    def test_departure_keeps_richer_snapshot_when_late_ocr_drops_slots(self):
        same = lambda p, xs: next((q for q in xs if abs(q[0]-p[0])<30 and abs(q[1]-p[1])<32), None)
        previous = ("2-3", (set(range(4)), ((500,400),(620,400)), []))
        current = game.draft_departure(previous, "2-3", {7},
                                       [(501,401),(621,401)], [], same)
        self.assertEqual(current, previous)

    def test_departure_accepts_new_snapshot_when_field_changed(self):
        same = lambda p, xs: next((q for q in xs if abs(q[0]-p[0])<30 and abs(q[1]-p[1])<32), None)
        previous = ("3-3", (set(range(4)), ((500,400),(620,400)), []))
        current = game.draft_departure(previous, "3-3", {7},
                                       [(900,650),(1020,650),(1140,650)], [], same)
        self.assertEqual(current[1][0], {7})
        self.assertEqual(current[1][1], ((900,650),(1020,650),(1140,650)))

    def test_filter_boxes(self):
        class Box:
            cls, conf = [0], [.84]
            def __init__(self, coords):
                self.xyxy = np.array([coords])
        class Result:
            boxes = [Box((240,220,270,270)),Box((180,120,182,122)),Box((49,210,90,250))]
            names = ["carousel_unit"]
        self.assertEqual(ring_units(Result()),[(255/512,270/512,.84)])


if __name__=="__main__":
    unittest.main()
