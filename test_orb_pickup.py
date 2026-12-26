import unittest
from unittest.mock import Mock, call, patch

import numpy as np

import pc_tft_fly_v3_yolo as game
from tft_orbs import crossing


def orb(x=950, y=500, sim=.9):
    return x/1920, y/1057, sim


def near(a, b):
    return abs(a[0]-b[0]) < .026 and abs(a[1]-b[1]) < .046


def scene(*bodies, color=(0, 220, 0)):
    img = np.zeros((1057, 1920, 3), np.uint8)
    for x, y in bodies:
        img[y-62:y-57, x-30:x+30] = color
    return img


class OrbRouteTests(unittest.TestCase):
    def test_direct_and_retry(self):
        img = scene((950, 330))
        self.assertEqual(game.orb_route(img, img, orb(), False, crossing), ((950, 500),))
        self.assertEqual(game.orb_route(img, img, orb(), True, crossing), crossing(img, orb()))

    def test_first_try_crosses_blocked_center_in_either_frame(self):
        clear = scene()
        for x, y in [(950, 500), (1152, 184), (505, 320)]:
            blocked = scene((x, y))
            for a, b in [(clear, blocked), (blocked, clear), (blocked, blocked)]:
                with self.subTest(x=x, y=y):
                    p, q = game.orb_route(a, b, orb(x, y), False, crossing)
                    self.assertNotEqual(p, q)
                    self.assertEqual((p[0]+q[0], p[1]+q[1]), (2*x, 2*y))
                    for point in (p, q):
                        self.assertFalse(game.orb_point_blocked(blocked, point))

    def test_segmented_short_red_bar(self):
        img = scene()
        img[438:443, 920:950] = (0, 0, 220)
        img[438:443, 932:935] = 0
        self.assertTrue(game.orb_point_blocked(img, (950, 500)))
        self.assertFalse(game.orb_point_blocked(img, (1040, 500)))

    def test_round_glow_is_not_a_bar(self):
        img = scene()
        game.cv2.circle(img, (950, 500), 16, (0, 255, 0), -1)
        self.assertFalse(game.orb_point_blocked(img, (950, 500)))

    def test_reject_edge_or_obstructed_endpoint_without_center_fallback(self):
        img = scene((470, 500))
        self.assertEqual(game.orb_route(img, img, orb(470), False, crossing), ())
        initial = scene((950, 500), (860, 500))
        self.assertEqual(game.orb_route(initial, scene((950, 500)), orb(), False, crossing), ())

    def test_route_around_second_unit(self):
        img = scene((950, 500), (860, 500))
        p, q = game.orb_route(img, img, orb(), False, crossing)
        self.assertNotIn((860, 500), (p, q))
        self.assertEqual((p[0]+q[0], p[1]+q[1]), (1900, 1000))


class PickupTests(unittest.TestCase):
    def setUp(self):
        self.img = scene((950, 500))
        self.route = game.orb_route(self.img, self.img, orb(), False, crossing)
        self.safe = Mock(return_value=True)
        self.click = self.enterContext(patch.object(game, "move_and_click", return_value=True))
        self.stage = self.enterContext(patch.object(game, "match_stage", return_value="2-3"))
        self.enterContext(patch.object(game.time, "sleep"))

    def send(self, **overrides):
        args = dict(route=self.route, kind="晶球", ball=orb(), stage="2-3",
                    current=lambda: self.img, safe=self.safe, can_collect=lambda img: True,
                    detect=lambda img: [orb()], near=near, screen=lambda x, y: (x+100, y+30),
                    engine=None, orb_min_sim=.62)
        args.update(overrides)
        return game.follow_loot_route(**args)

    def test_two_guarded_right_clicks(self):
        self.assertTrue(self.send())
        self.assertEqual(self.click.call_args_list, [
            call(960, 530, right=True, guard=self.safe), call(1140, 530, right=True, guard=self.safe)])

    def test_direct_point_newly_blocked(self):
        self.assertFalse(self.send(route=((950, 500),)))
        self.click.assert_not_called()

    def test_second_point_newly_blocked(self):
        self.assertTrue(self.send(current=Mock(side_effect=[self.img, scene((1040, 500))])))
        self.click.assert_called_once()

    def test_missing_ambiguous_shifted_or_weak_target_stops_after_first_point(self):
        for candidates in ([], [orb(), orb(975)], [orb(975)], [orb(sim=.61)]):
            with self.subTest(candidates=candidates):
                self.click.reset_mock()
                self.assertTrue(self.send(detect=Mock(side_effect=[[orb()], candidates])))
                self.click.assert_called_once()

    def test_pve_accepts_same_low_score_with_small_jitter(self):
        self.assertTrue(self.send(orb_min_sim=0., detect=lambda img: [orb(955, 498, .3)]))
        self.assertEqual(self.click.call_count, 2)

    def test_stage_change_and_lost_permission(self):
        self.stage.side_effect = ["2-3", "2-4"]
        self.assertTrue(self.send())
        self.click.assert_called_once()
        self.click.reset_mock()
        self.assertFalse(self.send(can_collect=lambda img: False))
        self.click.assert_not_called()

    def test_interrupt_during_recheck(self):
        self.safe.side_effect = [True, False]
        self.assertFalse(self.send())
        self.click.assert_not_called()

    def test_failed_input_stops_route(self):
        self.click.return_value = False
        self.assertFalse(self.send())
        self.click.assert_called_once()

    def test_coin_keeps_original_proximity_check(self):
        self.assertTrue(self.send(kind="金幣", route=((950, 500),), orb_min_sim=None,
                                  detect=lambda img: [orb(975)]))
        self.click.assert_called_once_with(1050, 530, right=True, guard=self.safe)
        self.stage.assert_not_called()
