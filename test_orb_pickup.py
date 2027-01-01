import unittest
from unittest.mock import Mock, call, patch

import numpy as np

import pc_tft_fly_v3_yolo as game
from tft_orbs import crossing, OrbDetector, augment_blue_orb, augment_strip


def orb(x=950, y=500, sim=.9):
    return x/1920, y/1057, sim


class AugmentOrbTests(unittest.TestCase):
    def test_pedestal_remains_clickable_under_overlay(self):
        img = np.zeros((1057,1920,3),np.uint8)
        img[376:383,514:526] = (228,158,204)
        self.assertTrue(game.orb_point_blocked(img,(492,380)))
        for retry in (False,True):
            path = game.orb_route(img,img,orb(492,440),retry,crossing)
            self.assertEqual(len(path),1)
            self.assertGreaterEqual(path[0][1],440)
        with patch.object(game,"orb_point_blocked",return_value=True):
            self.assertEqual(game.orb_route(img,img,orb(492,440),True,crossing),())

    def scene(self, count=2, blue=True):
        import cv2
        img = np.full((1057,1920,3),(33,95,60),np.uint8)
        if blue:
            cv2.circle(img,(532,239),30,(250,201,40),-1)
            cv2.circle(img,(532,239),25,(200,65,20),-1)
        img[222:260,511-19*count:511+19*count] = 15
        for i in range(count):
            x = 511-19*count+19+38*i
            cv2.circle(img,(x,240),9,(230,192,195),2)
        return img

    def test_recover_caps_and_cross_around_hud(self):
        detector = OrbDetector()
        for count in (1,2,3):
            img = self.scene(count)
            x,y,score = augment_blue_orb(img)
            self.assertLessEqual(abs(x-532)+abs(y-239),3)
            self.assertGreaterEqual(score,.62)
            ball = detector.find(img)[0]
            self.assertTrue(game.orb_point_blocked(img,(x,y)))
            route = game.orb_route(img,img,ball,False,crossing)
            self.assertTrue(game.orb_segment_reaches(route,(x,y)))
            self.assertFalse(any(game.orb_point_blocked(img,p) for p in route))

    def test_single_cap_or_empty_icons_do_not_create_orb(self):
        img = self.scene(3,False)
        self.assertIsNone(augment_blue_orb(img))
        img[210:220,512:550] = (240,190,30)
        self.assertIsNone(augment_blue_orb(img))
        self.assertFalse(game.obscured_orb_clear(img,orb(532,239),lambda _:[],None))
        self.assertTrue(game.obscured_orb_clear(self.scene(2,False),orb(532,239),lambda _:[],None))
        empty = self.scene(0,False)
        self.assertIsNone(augment_strip(empty))
        self.assertFalse(game.obscured_orb_clear(empty,orb(532,239),lambda _:[],None))


class OrbBackoffTests(unittest.TestCase):
    def test_cross_round_repeated_center_only(self):
        cooldown = game.OrbBackoff()
        key = (1100, 476, 72)
        cooldown.visible_after_move(key, "4-7", 0)
        cooldown.visible_after_move(key, "4-7", 8)
        self.assertFalse(cooldown.paused(key, 9))
        cooldown.visible_after_move(key, "5-1", 55)
        self.assertTrue(cooldown.paused(key, 56))
        self.assertFalse(cooldown.paused((1100, 476, 120), 56))
        self.assertFalse(cooldown.paused((1120, 476, 72), 56))
        self.assertFalse(cooldown.paused(key, 145))
        cooldown.visible_after_move(key, "6-5", 300)
        self.assertFalse(cooldown.paused(key, 301))


def near(a, b):
    return abs(a[0]-b[0]) < .026 and abs(a[1]-b[1]) < .046


def scene(*bodies, color=(0, 220, 0)):
    img = np.zeros((1057, 1920, 3), np.uint8)
    for x, y in bodies:
        img[y-62:y-57, x-30:x+30] = color
    return img


class OrbRouteTests(unittest.TestCase):
    def test_upper_rim_first_pass_and_one_sided_obstruction(self):
        a,b = scene(),scene()
        ball = orb(1008,132,.67)
        for first,second in ((a,b),(b,a)):
            for retry in (False,True):
                with patch.object(game,"orb_point_blocked",side_effect=lambda f,p:
                                  f is b and 1090 <= p[0] <= 1175):
                    route = game.orb_route(first,second,ball,retry,crossing,released=True,
                                           alternatives=game.orb_crossings(first,crossing))
                    self.assertTrue(game.orb_segment_reaches(route,(1008,132)))
                    self.assertEqual(set(route),{(918,144),(1188,144)})
        with patch.object(game,"orb_point_blocked",return_value=True):
            self.assertEqual(game.orb_route(a,b,ball,False,crossing,
                             alternatives=game.orb_crossings(a,crossing)),())

    def test_right_wall_after_sale_crosses_short_clear_leg(self):
        img = scene()
        def blocked(frame,point):
            return point[1]<390
        with patch.object(game,"orb_point_blocked",side_effect=blocked):
            for retry in (False,True):
                route = game.orb_route(img,img,orb(1344,436),retry,crossing,released=True,
                                       alternatives=game.orb_crossings(img,crossing))
                self.assertTrue(game.orb_segment_reaches(route,(1344,436)))
                self.assertTrue(all(x<1344 and y>=390 for x,y in route))
                self.assertEqual(route[0][1]>route[1][1],retry)

    def test_side_orb_uses_in_bounds_line_not_ui_click(self):
        # 032601 3-7 and 1-3: projected path only, never move the target.
        for x,y in ((470,508),(472,500)):
            img = scene((x,y))
            route = game.orb_route(img,img,orb(x,y),True,crossing,
                                   alternatives=game.orb_crossings(img,crossing))
            self.assertTrue(game.orb_segment_reaches(route,(x,y)))
            self.assertTrue(all(px>480 for px,py in route))
            for bad in (orb(468,y),orb(x,y,.55),orb(x,350)):
                self.assertEqual(game.orb_route(img,img,bad,False,crossing,
                    alternatives=game.orb_crossings(img,crossing)),())
            with patch.object(game,"orb_point_blocked",return_value=True):
                self.assertEqual(game.orb_route(img,img,orb(x,y),True,crossing,
                    alternatives=game.orb_crossings(img,crossing)),())

    def test_lower_left_corner_can_cross_on_unequal_diagonal(self):
        for y in (665,669):
            img = scene((508,614))
            route = game.orb_route(img,img,orb(508,y),True,crossing,
                                   alternatives=game.orb_crossings(img,crossing))
            self.assertTrue(game.orb_segment_reaches(route,(508,y)))
            self.assertTrue(all(not game.orb_point_blocked(img,p) for p in route))
            self.assertNotEqual(route[0][1]+route[1][1],2*y)

    def test_first_click_avoids_bench_at_recorded_669_row(self):
        img = scene()
        ball = orb(1112,669)
        self.assertEqual(game.orb_route(img,img,ball,False,crossing), ((1112,659),))
        with patch.object(game, "orb_point_blocked", side_effect=lambda f,p:p[1]==659):
            self.assertEqual(game.orb_route(img,img,ball,False,crossing), ((1112,669),))

    def test_white_at_bench_after_sale_uses_ground_above_then_reverse(self):
        img = scene()
        target = orb(760,671)
        prior = ()
        for retry in (False, True):
            route = game.orb_route(img,img,target,retry,crossing,released=True,
                                   alternatives=game.orb_crossings(img,crossing,prior))
            self.assertTrue(game.orb_segment_reaches(route,(760,671)))
            self.assertTrue(all(y < 671 for x,y in route))
            self.assertEqual(route[0][0] > route[1][0], retry)
            prior = route

    def test_blue_cap_alone_does_not_override_low_confidence(self):
        detector = OrbDetector()
        patch = np.zeros((22,22,3),np.uint8)
        patch[:13:2] = (230,170,75)
        detector.templates = [patch.copy()]
        self.assertEqual(detector.visible_cap(patch,.59),.59)
        patch[15,:14] = (0,185,0)
        self.assertGreater(detector.visible_cap(patch,.59),.75)
        self.assertEqual(detector.visible_cap(patch,.45),.45)
        patch[:13:2] = (75,170,230)
        self.assertEqual(detector.visible_cap(patch,.59),.59)

    def test_lower_bench_extension_requires_two_safe_endpoints(self):
        frame = np.zeros((1057,1920,3),np.uint8)
        route = crossing(frame,orb(1112,669),accept=lambda pair: pair[1][0] > 1290)
        self.assertEqual(route,((1040,669),(1312,669)))
        self.assertTrue(game.orb_segment_reaches(route,(1112,669)))
        frame[620:625,1280:1341] = (0,200,0)
        self.assertFalse(crossing(frame,orb(1112,669),accept=lambda pair: pair[1][0] > 1290))

    def test_dark_leaves_only_ignored_along_upper_edge(self):
        for x,y in ((576,132),(640,144),(668,132),(792,132)):
            a = scene()
            a[82:89,x-13:x+13] = (47,88,48)
            self.assertEqual(game.orb_route(a,a,orb(x,y),False,crossing),((x,y),))
            for color in [(0,200,0),(0,0,110)]:
                a[82:89,x-13:x+13] = color
                self.assertTrue(game.orb_point_blocked(a,(x,y)))
        self.assertTrue(game.orb_point_blocked(scene((640,144),color=(47,88,48)),(640,144)))
        a[438:443,930:952] = (47,88,48)
        self.assertTrue(game.orb_point_blocked(a,(950,500)))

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

    def test_batch_edges_use_only_ground_points_from_crossing(self):
        # 批次四個高頻球位，血條相對位置為合成情境。
        for center, body in [((728, 132), (728, 132)), ((484, 440), (484, 416)),
                             ((1420, 661), (1420, 637)), ((584, 669), (629, 669))]:
            with self.subTest(center=center):
                img = scene(body)
                ball = orb(*center)
                original = crossing(img, ball)
                self.assertTrue(not original or any(game.orb_point_blocked(img, p) for p in original))
                route = game.orb_route(img, img, ball, False, crossing)
                self.assertTrue(game.orb_segment_reaches(route, center))
                mid = tuple((a+b)/2 for a, b in zip(*route))
                self.assertEqual(crossing(img, orb(*mid)), route)
                for point in route:
                    self.assertNotEqual(point, center)
                    self.assertFalse(game.orb_point_blocked(img, point))

    def test_joined_bars_never_enable_direct_click(self):
        img = scene((728, 132), (768, 127))
        self.assertTrue(game.orb_point_blocked(img, (728, 132)))
        self.assertNotEqual(game.orb_route(img, img, orb(728, 132), False, crossing), ((728, 132),))

    def test_shift_rejected_when_either_frame_has_occupied_end(self):
        blocked, open_end = scene((728, 132), (638, 144)), scene((728, 132))
        for a, b in [(blocked, open_end), (open_end, blocked), (blocked, blocked)]:
            self.assertEqual(game.orb_route(a, b, orb(728, 132), False, crossing), ())

    def test_cannot_extend_board_or_travel_past_wrong_target(self):
        for pos in [(470, 500), (728, 124), (1445, 410), (912, 730)]:
            img = scene(pos)
            self.assertEqual(game.orb_route(img, img, orb(*pos), False, crossing), ())
        for route in [((480, 500), (1040, 500)), ((920, 500), (1040, 500)),
                      ((860, 520), (1040, 520)), ((760, 500), (890, 500)),
                      ((950, 500), (950, 500))]:
            self.assertFalse(game.orb_segment_reaches(route, (950, 500)))

    def test_no_route_does_not_bypass_planner_or_reuse_positive_route(self):
        img = scene((950, 500))
        planner = Mock(return_value=())
        self.assertEqual(game.orb_route(img, img, orb(), False, planner), ())
        self.assertLessEqual(planner.call_count, 10)
        self.assertEqual(game.orb_route(img, img[:-1], orb(), True, crossing), ())

    def test_no_path_deferred_only_while_bars_and_target_are_unchanged(self):
        memo = {}
        blocked = scene((1420, 661))
        clear = scene((1420, 637))
        target = orb(1420, 661)
        planner = Mock(wraps=crossing)
        with patch.object(game.time, "monotonic", return_value=10) as now:
            self.assertEqual(game.orb_route(blocked, blocked, target, False, planner, deferred=memo), ())
            planner.reset_mock()
            now.return_value = 12
            self.assertIsNone(game.orb_route(blocked, blocked, target, False, planner, deferred=memo))
            planner.assert_not_called()
            route = game.orb_route(clear, clear, target, False, planner, deferred=memo)
            self.assertTrue(game.orb_segment_reaches(route, (1420, 661)))
            self.assertFalse(memo)

    def test_negative_cache_expires_without_becoming_a_permanent_ignore(self):
        memo = {}
        img = scene((950, 500))
        with patch.object(game.time, "monotonic", return_value=1) as now:
            self.assertEqual(game.orb_route(img, img, orb(), False, lambda *_: (), deferred=memo), ())
            now.return_value = 6
            self.assertEqual(game.orb_route(img, img, orb(), False, crossing, deferred=memo),
                             ((860, 500), (1040, 500)))
            self.assertFalse(memo)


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
        sent = self.send(current=Mock(side_effect=[self.img, scene((1040, 500))]))
        self.assertEqual(sent,1)
        self.click.assert_called_once()
        evidence = game.OrbSpace("2-3")
        evidence.located(orb())
        evidence.routed(orb(),self.route,sent)
        self.assertFalse(evidence.disappeared(orb(),same_stage=True,confirmed=True))
        self.assertFalse(evidence.completed_route_near(orb()))
        self.assertFalse(evidence.evidence_summary(orb())["reward"])
        self.assertEqual(evidence.evidence_summary(orb())["route_points"],1)
        self.assertEqual(evidence.evidence_summary(orb())["planned_points"],2)

    def test_complete_crossing_can_confirm_disappearance_but_not_reward(self):
        sent = self.send()
        self.assertEqual(sent,2)
        evidence = game.OrbSpace("2-3")
        evidence.located(orb())
        evidence.routed(orb(),self.route,sent)
        self.assertTrue(evidence.disappeared(orb(),same_stage=True,confirmed=True))
        self.assertTrue(evidence.completed_route_near(orb(952,501)))
        self.assertFalse(evidence.completed_route_near(orb(978,500)))
        self.assertFalse(evidence.evidence_summary(orb())["reward"])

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

    def test_shifted_path_uses_real_orb_and_rechecks_distance_before_second_click(self):
        frame = scene((728, 132))
        target = orb(728, 132)
        route = game.orb_route(frame, frame, target, False, crossing)
        # 新球位只漂移 10px，但已離偏移穿越線 22px，不能沿用第二點。
        detect = Mock(side_effect=[[target], [orb(728, 122)]])
        self.assertTrue(self.send(route=route, ball=target, current=lambda: frame, detect=detect))
        self.click.assert_called_once_with(738, 174, right=True, guard=self.safe)

    def test_shifted_path_stops_on_new_block_or_changed_stage(self):
        frame = scene((728, 132))
        target = orb(728, 132)
        route = game.orb_route(frame, frame, target, False, crossing)
        for latest in (scene((728, 132), (638, 144)), frame):
            self.stage.return_value = "2-4" if latest is frame else "2-3"
            self.assertFalse(self.send(route=route, ball=target, current=lambda: latest,
                                       detect=lambda img: [target]))
        self.click.assert_not_called()
