"""選秀追蹤離線測試，不執行遊戲輸入。"""
from pathlib import Path
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tft_board import BoardPlan
import cv2
import numpy as np
from tft_carousel import carousel_visible, intercept, ring_units, tactician, contact, should_stop_carousel
import pc_tft_fly_v3_yolo as game


def at(a, score=.8):
    return (.5+.111*math.cos(a), .397+.132*math.sin(a), score)


class CarouselTests(unittest.TestCase):
    def test_entry_lead_depends_on_motion_and_unique_marker(self):
        first,player = (.56875,.56806),(.57266,.54167)
        marker = (6,True,at(1.45))
        def aim(now=player, icon=marker, age=.1, speed=.42):
            return game.moving_intercept(first,now,.16,icon,speed,age)
        self.assertGreater(game.angle(aim()),1.45)
        self.assertLess(game.angle(aim(speed=-.42)),1.45)
        self.assertIsNone(aim(icon=(6,True,at(1.15))))
        self.assertLess(game.angle(aim(age=.32)),game.angle(aim()))
        self.assertIsNone(aim(now=first))
        self.assertIsNone(aim(icon=(6,False,at(1.15))))
        self.assertIsNone(aim(age=.59))
        self.assertIsNone(aim(icon=None))

    def test_lock_requires_a_unique_paired_moving_unit(self):
        self.assertIsNone(intercept([at(2.)],[at(.1),at(2.1)],.2,.1,locked=True))
        self.assertIsNone(intercept([at(0.),at(.3)],[at(.1),at(.38)],.2,.24,locked=True))
        self.assertIsNotNone(intercept([at(0.),at(2.)],[at(.1),at(2.1)],.2,.1,locked=True))

    def test_far_pick_approaches_from_outside_before_entry(self):
        for start, goal in [((.481,.682),(.534,.303)), ((.471,.67),(.48,.30))]:
            p = start
            for _ in range(6):
                q = game.carousel_waypoint(p, goal, .3)
                if not q:
                    break
                for x,y in np.linspace(p, q, 21):
                    self.assertGreater(math.hypot((x-.5)/.111,(y-.397)/.132),1.35)
                p = q
            self.assertNotEqual(p, start)
            self.assertIsNone(game.carousel_waypoint(p, goal, .3))
        self.assertIsNone(game.carousel_waypoint((.5,.68),(.5,.53),.3))
        self.assertIsNone(game.carousel_waypoint((.5,.53),(.5,.29),.3))

    def test_side_spawn_prefers_nearby_unlocked_pick_and_avoids_crossing(self):
        p = (558/1280,399/720)
        angle = game.angle(p)
        self.assertAlmostEqual(game.draft_approach_heading(p, None),angle)
        self.assertAlmostEqual(game.draft_approach_heading(p, angle+2),angle)
        self.assertEqual(game.draft_approach_heading(p, angle+.25),angle+.25)
        far = (555/1280,217/720)
        q = game.carousel_waypoint(p, far, .3)
        self.assertIsNotNone(q)
        for x,y in np.linspace(p, q, 21):
            self.assertGreater(math.hypot((x-.5)/.111,(y-.397)/.132),1.2)

    def test_orbit_cooldown_expires_after_motion_timeout_or_direct_pick(self):
        ev = game.DraftEvidence()
        p, q = (.25,.55), (.37,.60)
        ev.last_orbit = p,q,10
        self.assertTrue(ev.repeat_orbit((.251,.55),(.365,.61),11))
        self.assertFalse(ev.repeat_orbit((.30,.55),q,11))
        self.assertFalse(ev.repeat_orbit(p,(.4,.3),11))
        self.assertFalse(ev.repeat_orbit(p,q,12.5))
        ev.clicked(at(0),11,(2,True))
        self.assertFalse(ev.repeat_orbit(p,q,11.5))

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


class DraftBookTests(unittest.TestCase):
    def test_single_pixel_requires_calibration_and_full_frame(self):
        hsv = np.zeros((720,1280,3),np.uint8)
        def stripe(x):
            hsv[428:436,x]=(60,110,95)
            hsv[428:436,[x-2,x+70]]=(0,0,103)
            hsv[[424,438],x:x+69]=(0,0,103)
        def locate(h=56):
            return game.own_tactician(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),h)
        stripe(591)
        self.assertEqual(locate(),(625/1280,488/720))
        self.assertIsNone(locate(None))
        self.assertIsNone(locate(50))
        hsv[424]=0
        self.assertIsNone(locate())
        stripe(591)
        stripe(781)
        self.assertIsNone(locate())

    def test_board_merge_needs_same_tile_upgrade_and_one_lost_reserve(self):
        base = ({0,2,4},self.field,[])
        a,b = self.field
        drift = [(501,392),b]
        frames = [(self.field,self.bench(0,2),object()),(drift,self.bench(0,2),object())]
        def merged():
            return game.draft_merge_unit(base,{0:1,2:1,4:1},frames,BoardPlan.same_tile,
                                         field_stars={a:1,b:1})
        with patch.object(game,"draft_bench_stars",return_value={0:1,2:1}), \
                patch.object(game,"draft_field_stars") as field:
            field.side_effect=[{a:2,b:1},{drift[0]:2,b:1}]
            self.assertEqual(merged(),(True,drift[0]))
            for second in ({drift[0]:1,b:2},{drift[0]:2,b:2},{drift[0]:2,b:0}):
                field.side_effect=[{a:2,b:1},second]
                self.assertIsNone(merged())
            frames[1]=(drift,self.bench(0,4),object())
            field.side_effect=[{a:2,b:1},{drift[0]:2,b:1}]
            self.assertIsNone(merged())

    def test_last_purchase_silhouette_only_allows_name_check(self):
        self.book.unsettled="4-3"
        self.book.baseline=("4-3",(set(range(9)),self.field,[1]))
        img=np.zeros((1057,1920,3),np.uint8)
        rng=np.random.default_rng(7)
        for i in set(range(9))-{6}:
            x=408+121*i
            img[710:770,x-25:x+25]=rng.integers(0,255,(60,50,1),dtype=np.uint8)
        img[732:770,408+121*7-25:408+121*7+25]=0
        x=408+121*7
        for offset in (-16,-4,8,20):
            img[732:770,x+offset:x+offset+2]=190
        self.book.combat_bench("4-3",img)
        self.assertIsNone(self.book.freeze("4-4")[0])
        self.book.combat_bench("4-3",img)
        self.book.combat_bench("4-3",img.copy())
        self.assertEqual(self.book.freeze("4-4")[0], (set(range(9))-{6},(),None))

    def setUp(self):
        self.book = game.DraftBook()
        self.book.hue = 55
        self.field = [(500,400),(620,400)]
        self.plan = SimpleNamespace(same_tile=BoardPlan.same_tile, components=lambda img: img)

    @staticmethod
    def bench(*slots):
        return [(408+121*i,690) for i in slots]

    def observe(self, stage, slots, field=None, frame=None):
        self.book.observe(stage, [] if frame is None else frame,
                          self.field if field is None else field, self.bench(*slots),
                          self.plan, True, expected=2)

    def test_draft_merge_requires_one_removal_and_same_upgrade_in_both_frames(self):
        base = ({0,1,2},self.field,[])
        stars = {0:1,1:1,2:1}
        frames = [(self.field,self.bench(0,1),object()) for _ in range(2)]
        with patch.object(game,"draft_bench_stars",return_value={0:1,1:2}) as read:
            self.assertEqual(game.draft_merge_unit(base,stars,frames,BoardPlan.same_tile),
                             (False,self.bench(1)[0]))
            read.side_effect = [{0:1,1:2},{0:2,1:1}]
            self.assertIsNone(game.draft_merge_unit(base,stars,frames,BoardPlan.same_tile))
            self.assertIsNone(game.draft_merge_unit(base,{0:1,1:1},frames,BoardPlan.same_tile))
            self.assertIsNone(game.draft_merge_unit(base,stars,frames[:1],BoardPlan.same_tile))

    def test_sale_replaces_stale_bench_only_on_new_frame(self):
        for _ in range(2):
            self.observe("2-3", (0,1,8))
        image = []
        for _ in range(2):
            self.observe("2-3", (0,1), frame=image)
        self.assertEqual(self.book.baseline[1][0], {0,1,8})
        self.observe("2-3", (0,1))
        snapshot, source = self.book.freeze("2-4")
        self.assertEqual(snapshot[0], {0,1})
        self.assertIn("2-3", source)
        self.assertIsNone(self.book.freeze("3-4")[0])

    def test_partial_home_board_only_corroborates_bench(self):
        for _ in range(2):
            self.observe("3-2", (0,1))
        self.assertIsNone(self.book.freeze("3-4")[0])
        for _ in range(2):
            self.observe("3-3", (0,1), self.field[:1])
        base, _ = self.book.freeze("3-4")
        self.assertEqual(base, ({0,1}, (), None))
        returned = (self.field, self.bench(0,1,2), None)
        self.assertEqual(game.draft_new_unit(base,[returned]*2,BoardPlan.same_tile),
                         (False,self.bench(2)[0]))
        self.assertIsNone(game.draft_inventory_gain(base[2],[[1],[1]]))

    def test_unstable_inventory_and_occluded_return(self):
        self.observe("4-3", (0,), frame=[(1,None)])
        self.observe("4-3", (0,), frame=[(2,None)])
        base, _ = self.book.freeze("4-4")
        self.assertIsNone(base[2])
        small = (self.field[:1], self.bench(0,1), None)
        self.assertEqual(game.draft_new_unit(base,[small]*2,BoardPlan.same_tile),
                         (False,self.bench(1)[0]))
        self.assertIsNone(game.draft_new_unit(base,[small,(self.field,small[1],None)],BoardPlan.same_tile))
        self.assertFalse(game.draft_complete_field(base,[small]*2,False,BoardPlan.same_tile))
        changed = ([(900,400),(620,400)], small[1], None)
        self.assertFalse(game.draft_complete_field(base,[changed]*2,False,BoardPlan.same_tile))
        stable = (self.field, small[1], None)
        self.assertTrue(game.draft_complete_field(base,[stable]*2,False,BoardPlan.same_tile))

    def test_equipping_without_changing_slots_requires_second_inventory_read(self):
        for _ in range(2):
            self.observe("2-3",(0,),frame=[(1,None)])
        self.observe("2-3",(0,))
        self.assertTrue(self.book.needs_second("2-3",self.field,self.bench(0),BoardPlan.same_tile))
        self.observe("2-3",(0,))
        self.assertEqual(self.book.freeze("2-4")[0][2],[])

    def test_last_purchase_merge_during_combat_recovers_third_slot(self):
        old = (0,1,2,3,4,6,7,8)
        for _ in range(2):
            self.observe("5-3",old)
        frame = np.zeros((1057,1920,3),np.uint8)
        rng = np.random.default_rng(11)
        for i in set(old)-{2}:
            x=408+121*i
            frame[732:770,x-25:x+25]=rng.integers(0,255,(38,50,3),dtype=np.uint8)
        self.book.purchased("5-3",frame,self.plan,2)
        self.assertIsNone(self.book.fallback)
        self.book.observe("5-3",frame,[],[],self.plan,False)
        self.assertIsNone(self.book.fallback)
        self.book.observe("5-3",frame.copy(),[],[],self.plan,False)
        base,_ = self.book.freeze("5-4")
        self.assertEqual(base,(set(old)-{2},(),None))
        returned = (self.field,self.bench(*old),None)
        self.assertEqual(game.draft_new_unit(base,[returned]*2,BoardPlan.same_tile),
                         (False,self.bench(2)[0]))
        self.assertFalse(game.draft_complete_field(base,[returned]*2,False,BoardPlan.same_tile))

    def test_last_shop_receipts_require_stable_changed_bench_and_full_field(self):
        old = self.bench(0,1)
        new = self.bench(0,1,2)
        for earlier, latest, field, valid in [
                (new, new, self.field, True), (old, new, self.field, False),
                (old, old, self.field, False), (new, new, self.field[:1], False)]:
            with patch("tft_board.roster", side_effect=[(self.field,latest),
                       (self.field,old), (field,earlier)]):
                self.book.purchased("5-3", [], self.plan, 2, prior=[], before=[])
                snapshot, _ = self.book.freeze("5-4")
                self.assertEqual(snapshot is not None, valid)
                if valid:
                    self.assertEqual(snapshot[0], {0,1,2})

    def test_unsettled_purchase_invalidates_departure(self):
        for _ in range(2):
            self.observe("5-3",(0,1,2))
        frame = np.zeros((1057,1920,3),np.uint8)
        self.book.purchased("5-3",frame,self.plan,2)
        self.assertIsNone(self.book.freeze("5-4")[0])

    def test_low_hp_requires_known_hue_and_empty_framed_rail(self):
        hsv = np.zeros((720,1280,3),np.uint8)
        hsv[498:506,611:615] = (105,205,190)
        def img():
            return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        self.assertIsNone(game.own_tactician(img(),105))
        hsv[496:508,680:682] = (0,0,140)
        self.assertEqual(game.player_bars(img()),[])
        self.assertEqual(game.own_tactician(img(),105),(645/1280,558/720))
        self.assertIsNone(game.own_tactician(img(),98))
        hsv[498:506,620:660] = (0,0,140)
        self.assertIsNone(game.own_tactician(img(),105))

    def test_calibrate_yellow_without_following_green_or_ambiguous_players(self):
        def image(*stripes):
            hsv = np.zeros((720,1280,3), np.uint8)
            for x,h in stripes:
                hsv[200:208,x:x+53] = (h,215,205)
            return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        book = game.DraftBook()
        frame = image((390,24))
        for img in (frame, frame):
            book.observe("2-1",img,self.field,[],self.plan,True)
        self.assertIsNone(book.hue)
        book.observe("2-1",image((390,25)),self.field,[],self.plan,True)
        self.assertEqual(game.own_tactician(image((390,24),(710,56)),book.hue),
                         (424/1280,260/720))
        self.assertIsNone(game.own_tactician(image((390,24),(710,25)),book.hue))
        self.assertIsNone(game.own_tactician(image((710,56)),book.hue))


class DraftEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ev = game.DraftEvidence()
        self.item = (3,True)
        self.target = at(0)

    def test_late_stationary_entry_suppresses_chase_without_confirming_name(self):
        dest = (1575/2560,599/1440,.60)
        player = (794/1280,282/720)
        self.ev.clicked(dest,10,(5,True),approach=True)
        self.ev.observe_pair(at(1),player,11.9,.17,0,[at(1)])
        self.assertIsNone(self.ev.hold)
        self.ev.observe_pair(player,player,12.1,.17,0,[at(1)])
        self.assertEqual(self.ev.after_contact(player,12.1,[at(1)]),"wait")
        self.assertEqual(self.ev.after_contact(player,12.5,[at(1)]),"stop")
        self.assertIsNone(self.ev.reached)
        self.assertIsNone(self.ev.arrival)

    def test_unclassified_icon_gap_requires_reacquisition_before_click(self):
        panels = object()
        self.ev.probe = 6,0,10.,.4,panels
        with patch.object(game,"draft_marker",side_effect=[
                (-7,True,at(.12)),(-7,True,at(.184)),(6,True,at(.28))]):
            self.ev.track_pair(None,10.3,None,10.46,None)
            self.assertTrue(self.ev.probe_gap)
            self.assertFalse(self.ev.accepts_marker((6,True,at(.184)),10.46))
            self.ev.track_probe(None,10.7,None)
            self.assertTrue(self.ev.accepts_marker((6,True,at(.28)),10.7))
            self.ev.clicked(at(.28),10.7,(6,True),heading=.28)
            self.assertIs(self.ev.proposed,panels)

    def test_overlapping_contacts_hold_without_borrowing_identity(self):
        self.ev.clicked(self.target,10,self.item)
        self.ev.proposed = object()
        self.ev.arrive(self.target,10.3,0,[at(.01),at(-.01)])
        self.assertIsNotNone(self.ev.hold)
        self.assertIsNone(self.ev.reached)
        self.assertIn("重疊",self.ev.panel_state)

    def test_disappearing_target_stops_before_another_click(self):
        self.ev.clicked(self.target, 10, self.item)
        self.ev.arrive(self.target,10.3,0,[at(1)])
        self.assertEqual(self.ev.after_contact(self.target,10.3,[at(1)]),"wait")
        self.assertEqual(self.ev.after_contact(None,10.6,[at(1)]),"stop")
        self.assertEqual(self.ev.receipt_target(),self.item)

    def test_first_frame_contact_can_hold_but_cannot_confirm_pickup(self):
        self.ev.clicked(self.target,10,self.item)
        self.ev.proposed = object()
        self.ev.observe_pair(self.target,None,10.6,.16,0,[at(1)])
        self.assertEqual(self.ev.after_contact(None,10.6,[at(1)]),"wait")
        self.assertIsNone(self.ev.reached)
        self.assertEqual(self.ev.after_contact(None,10.9,[at(1)]),"stop")

    def test_two_intervals_of_following_before_retarget(self):
        def pt(x,y):
            return x/1280,y/720
        for end, delay, expected in [((560,267),.87,True), ((570,339),.87,False),
                                     ((560,267),1.6,False)]:
            ev = game.DraftEvidence()
            ev.clicked(self.target, 10, self.item)
            self.assertIsNone(ev.moving_follower(None,pt(579,317),10.1))
            with patch.object(game, "carousel_badges", side_effect=[
                    [(*pt(570,339),.8)], [(*pt(*end),.8)]]):
                self.assertIsNone(ev.moving_follower(None,pt(568,240),10.95))
                eye = ev.moving_follower(None,pt(561,195),10.95+delay)
                self.assertEqual(bool(eye),expected)

    def test_off_ring_follower_suppresses_retarget_without_inheriting_name(self):
        prior = (693/1280,351/720)
        player = (701/1280,321/720)
        follower = (681/1280,426/720,.6)
        with patch.object(game,"carousel_badges",return_value=[follower]):
            self.assertEqual(game.trailing_champion(None,prior,player),follower[:2])
            self.assertIsNone(game.trailing_champion(None,player,player))
            self.assertIsNone(game.trailing_champion(None,player,prior))
        with patch.object(game,"carousel_badges",return_value=[at(math.pi/2)]):
            self.assertIsNone(game.trailing_champion(None,prior,player))
        self.ev.clicked(self.target,10,self.item)
        self.ev.proposed=object()
        self.ev.hold_trailer(10.5,follower)
        self.assertIsNone(self.ev.reached)
        self.assertEqual(self.ev.receipt_target(),(None,False))
        self.assertEqual(self.ev.after_contact(player,10.7,[]),"wait")
        self.assertEqual(self.ev.after_contact(player,11.,[]),"stop")

    def test_reserve_second_probe_for_real_approach(self):
        self.ev.probes=1
        marker=(3,True,self.target)
        capture=Mock(return_value=np.zeros((720,1280,3),np.uint8))
        click=Mock(return_value=False)
        with (patch.object(game.time,"monotonic",return_value=10.2),
              patch.object(game,"carousel_visible",return_value=True),
              patch.object(game,"draft_marker",return_value=marker),
              patch.object(game,"own_tactician",return_value=(.55,.4))):
            game.draft_probe(self.ev,marker,10.,0,None,capture,click,lambda: True,24)
            click.assert_not_called()
            game.draft_probe(self.ev,marker,10.,0,None,capture,click,lambda: True,24,released=True)
            click.assert_called_once()

    def test_only_one_nearby_replacement_during_long_wait(self):
        marker = (2,True,(.571875,.5069444444,.6))
        self.ev.probes = 1
        self.ev.first_sent = 10.
        click = Mock(return_value=False)
        with (patch.object(game.time,"monotonic",return_value=23.1),
              patch.object(game,"carousel_visible",return_value=True),
              patch.object(game,"draft_marker",return_value=marker),
              patch.object(game,"own_tactician",side_effect=[(.5,.82),(.5328,.678)])):
            for _ in range(3):
                game.draft_probe(self.ev,marker,23.,0,None,lambda:np.zeros((720,1280,3),np.uint8),
                                 click,lambda:True,24)
        click.assert_called_once()
        self.assertFalse(self.ev.approach_probed)

    def test_rim_probe_and_last_frame_identity_guard(self):
        # 3-4 pair 27 was on the outer rim, short of the release threshold.
        player = (.60078125,.5694444444444444)
        self.assertTrue(game.on_ring(player))
        self.assertFalse(game.carousel_entered(None, player))
        marker = (8,True,(.601345,.466246,.6))
        self.ev.probes = 1
        click = Mock(return_value=False)
        with (patch.object(game.time,"monotonic",return_value=10.2),
              patch.object(game,"carousel_visible",return_value=True),
              patch.object(game,"draft_marker",return_value=marker),
              patch.object(game,"own_tactician",return_value=player)):
            game.draft_probe(self.ev,marker,10.,0,None,lambda:np.zeros((720,1280,3),np.uint8),
                             click,lambda:True,24,entering=True)
        click.assert_called_once()
        self.ev.probe = 8,game.angle(marker[2]),10.,.3,object()
        self.assertTrue(self.ev.accepts_marker(marker,10.2))
        for other in [None,(7,True,marker[2]),(8,False,marker[2]),(8,True,at(2.))]:
            self.assertFalse(self.ev.accepts_marker(other,10.2))
        self.assertFalse(self.ev.accepts_marker(marker,10.8))

    def test_truncated_mono_title_requires_two_matching_colour_reads_per_frame(self):
        old=np.zeros((780,530,3),np.uint8)
        panel=old.copy()
        panel[307:336,291:466]=(70,60,50)
        panel[339:354,303:379]=(0,200,0)
        plan=SimpleNamespace(stats={"達瑞文":{}},inspect_title_strip=Mock(return_value=None))
        frames=(old,panel,panel.copy())
        short=[("瑞文",None,1.)]
        full=[("達瑞文",None,.85)]
        with patch("tft_auto_queue.read_ocr",side_effect=[short,full,full]*2):
            self.assertEqual(game.draft_title(frames,plan,None),"達瑞文")
        for mismatch in (short, [("達瑞文",None,.78)], [("達瑞文",None,.95),("艾克",None,.91)]):
            with patch("tft_auto_queue.read_ocr",side_effect=[short,full,full,short,full,mismatch]):
                self.assertIsNone(game.draft_title(frames,plan,None))

    def test_low_confidence_glyph_requires_two_changed_purple_titles(self):
        old=np.zeros((780,530,3),np.uint8)
        panel=old.copy()
        panel[307:336,291:466]=(67,29,59)
        panel[339:354,303:379]=(0,200,0)
        plan=SimpleNamespace(stats={"歐羅拉":{}},inspect_title_strip=Mock(return_value=None))
        with patch("tft_auto_queue.read_ocr",return_value=[("欧罹拉",None,.70)]):
            self.assertEqual(game.draft_title((old,panel,panel.copy()),plan,None),"歐羅拉")
            self.assertIsNone(game.draft_title((old,panel,old),plan,None))
            panel[307:336,291:466]=(27,53,19)
            self.assertIsNone(game.draft_title((old,panel,panel.copy()),plan,None))

    def test_first_frame_bridges_occlusion_without_authorizing_blind_click(self):
        panels = object()
        self.ev.probe = 3,0,10.,.4,panels
        with patch.object(game,"draft_marker",side_effect=[
                (3,True,at(.12)),None,(3,True,at(.28)),None,
                (3,True,at(.44)),(3,True,at(.504))]):
            for start in (10.3,10.7):
                self.ev.track_pair(None,start,None,start+.16,None)
                self.assertTrue(self.ev.probe_gap)
                self.ev.clicked(at(.344),start+.16,self.item,heading=.344)
                self.assertIsNone(self.ev.proposed)
            self.ev.track_pair(None,11.1,None,11.26,None)
            self.ev.clicked(at(.504),11.26,self.item,heading=.504)
            self.assertIs(self.ev.proposed,panels)
            self.ev.arrive(at(.504),11.45,.504,[at(.504)])
            self.assertIn("OCR",self.ev.receipt_source(None))
            self.assertIn("雙幀",self.ev.receipt_source("汎"))
            self.assertIn("合星",self.ev.receipt_source("汎",merged=True))

    def test_conflicting_first_marker_rejects_even_matching_last_item(self):
        self.ev.probe = 3,0,10.,.4,object()
        with patch.object(game,"draft_marker",side_effect=[(3,False,at(.12)),(3,True,at(.184))]):
            self.assertIsNone(self.ev.track_pair(None,10.3,None,10.46,None))
            self.ev.clicked(at(.184),10.46,self.item,heading=.184)
            self.assertIsNone(self.ev.proposed)
            self.assertIn("衝突",self.ev.receipt_source(None))

    def test_brief_occlusion_cannot_transfer_name_to_unconfirmed_click(self):
        panels = object()
        self.ev.probe = 3,0,10.,.4,panels
        with patch.object(game,"draft_marker",side_effect=[None,(3,True,at(.28)),None,None]):
            self.assertAlmostEqual(self.ev.track_probe(None,10.4,None),.16)
            self.ev.clicked(at(.16),10.4,self.item,heading=.16)
            self.assertIsNone(self.ev.proposed)
            self.assertAlmostEqual(self.ev.track_probe(None,10.7,None),.28)
            self.ev.clicked(at(.28),10.7,self.item,heading=.28)
            self.assertIs(self.ev.proposed,panels)
            self.ev.track_probe(None,11.,None)
            self.assertIsNone(self.ev.track_probe(None,11.4,None))
            self.assertIsNone(self.ev.probe)

    def test_wrong_side_contact_prompts_recheck_only(self):
        self.ev.clicked((.534,.303,.8),10,self.item)
        self.assertTrue(self.ev.foreign_contact((.50,.536),10.5,[(.48,.53,.8)]))
        self.assertFalse(self.ev.foreign_contact((.53,.30),10.6,[(.53,.30,.8)]))
        self.assertIsNone(self.ev.arrival)
        self.assertIsNone(self.ev.reached)

    def test_separation_requires_reidentified_target(self):
        self.ev.clicked(self.target,10,self.item)
        self.ev.arrive(self.target,10.3,0,[self.target])
        self.assertEqual(self.ev.after_contact(self.target,10.3,[self.target]),"wait")
        self.assertEqual(self.ev.after_contact(at(1),11.2,[self.target],lambda *a: False),"wait")
        self.assertEqual(self.ev.after_contact(at(1),11.5,[self.target],lambda *a: True),"retry")
        self.assertIsNone(self.ev.hold)
        self.assertIsNone(self.ev.reached)

    def test_never_reuse_title_from_different_unit_with_same_component(self):
        for stamp, pos, unique in [(10.5,at(1),True),(13,at(0),True),(10.5,at(0),False)]:
            self.ev.probe = 3,0,10,0,object()
            self.ev.follow((3,unique,pos),stamp,0)
            self.assertIsNone(self.ev.probe)

    def test_pre_release_probe_and_double_title_on_return(self):
        before = np.zeros((1057,1920,3),np.uint8)
        opened = before.copy()
        opened[32:812,1390:] = 100
        opened[371:386,1693:1769] = (0,200,0)
        refs = np.zeros((9,108),np.float32)
        refs[3] = np.tile([10,100,200],36)
        opened[534:582,1707:1755] = (10,100,200)
        marker = (3,True,self.target)
        click = Mock(return_value=True)
        capture = Mock(side_effect=[before,opened,opened,opened])
        with (patch.object(game.time,"monotonic",return_value=10.3),
              patch.object(game.time,"sleep"),patch.object(game,"carousel_visible",return_value=True),
              patch.object(game,"draft_marker",return_value=marker),
              patch.object(game,"own_tactician",return_value=(.23,.569))):
            game.draft_probe(self.ev,marker,10.,0,refs,capture,click,lambda: True,24)
        self.assertEqual(click.call_count,2)
        self.ev.clicked(self.target,10.,self.item,heading=0.,approach=True)
        self.ev.arrive(self.target,11.,0.,[])
        plan = BoardPlan.__new__(BoardPlan)
        plan.stats = {"伊羅旖":{}, "派克":{}}
        with patch("tft_board.read_ocr",return_value=[("伊羅旖",None,.96)]):
            self.assertEqual(game.draft_title(self.ev.reached,plan,None),"伊羅旖")
        with patch("tft_board.read_ocr",side_effect=[[("伊羅旖",None,.96)],[("派克",None,.98)]]):
            self.assertIsNone(game.draft_title(self.ev.reached,plan,None))

    def test_reject_panel_for_neighbor_or_changed_item(self):
        refs = np.zeros((9,108),np.float32)
        refs[3] = np.tile([10,100,200],36)
        refs[4] = np.tile([210,90,10],36)
        a = np.zeros((780,530,3),np.uint8)
        b = a.copy()
        a[502:550,317:365] = (10,100,200)
        b[502:550,317:365] = (210,90,10)
        self.assertTrue(game.draft_panel_matches([a,a],3,refs,[]))
        self.assertFalse(game.draft_panel_matches([b,b],3,refs,[]))
        self.assertFalse(game.draft_panel_matches([a,b],3,refs,[]))
        self.assertFalse(game.draft_panel_matches([a,a],-1,refs,[]))

    def test_inspected_title_survives_three_seconds_between_clicks_only_with_continuity(self):
        panels = object()
        self.ev.probe = 3,0,10.,.4,panels
        for t in (11.,12.,13.):
            heading = (t-10.)*.4
            with patch.object(game,"draft_marker",return_value=(3,True,at(heading))):
                self.assertAlmostEqual(self.ev.track_probe(None,t,None),heading,places=2)
        self.ev.clicked(at(1.2),13.1,self.item,heading=1.24,omega=.4)
        self.assertIs(self.ev.proposed,panels)
        with patch.object(game,"draft_marker",return_value=(3,True,at(-1.))):
            self.assertIsNone(self.ev.track_probe(None,13.5,None))
        self.ev.clicked(at(-1.),13.6,self.item,heading=-1.,omega=.4)
        self.assertIsNone(self.ev.proposed)

    def test_icon_motion_takes_priority_over_stationary_boxes_and_wraps(self):
        self.assertAlmostEqual(game.draft_speed(3.1,-math.pi+.058407346410207,.25,0),.4)
        self.assertEqual(game.draft_speed(1.,2.,.2,.35),.35)
        self.assertEqual(game.draft_speed(1.,1.01,.035,.35),.35)
        self.ev.probe = 3,1.3,10.,.35,object()
        with patch.object(game,"draft_marker",return_value=(3,True,at(2.08))):
            self.ev.track_probe(None,12.,None)
            self.assertAlmostEqual(self.ev.probe[3],.39,places=2)
        self.ev.follow((3,True,at(2.12)),12.1,0.)
        self.assertAlmostEqual(self.ev.probe[3],.39,places=2)

    def test_eye_probe_cancels_on_release(self):
        click = Mock()
        with (patch.object(game.time,"monotonic",return_value=10.3),
              patch.object(game,"carousel_visible",return_value=True),
              patch.object(game,"own_tactician",return_value=self.target)):
            game.draft_probe(self.ev,(3,True,self.target),10.,0,None,Mock(),click,lambda: True,24)
        click.assert_not_called()

    def test_only_confirm_complete_receipt(self):
        proof = dict(target="伊羅旖", name="伊羅旖", item=3, gained=3, worn=None,
                     located=True, reached=True)
        self.assertEqual(game.draft_verdict(**proof),"指定棋子命中")
        self.assertEqual(game.draft_verdict(**(proof|dict(gained=None,worn=3))),"指定棋子命中")
        for bad in (dict(target=None),dict(name=None),dict(gained=None),dict(gained=2),
                    dict(worn=2),dict(located=False),dict(reached=False)):
            self.assertTrue(game.draft_verdict(**(proof|bad)).startswith("未確認"))
        self.assertTrue(game.draft_verdict(**(proof|dict(name="派克"))).startswith("未命中"))

    def test_finished_items_track_identity_without_claiming_component_gain(self):
        rng = np.random.default_rng(59)
        tile = rng.integers(0,255,(18,18,3),dtype=np.uint8)
        icons = []
        a = game.draft_icon_id(icons,tile)
        self.assertLess(a,0)
        self.assertEqual(a,game.draft_icon_id(icons,cv2.add(tile,3)))
        self.assertNotEqual(a,game.draft_icon_id(icons,tile[::-1].copy()))
        self.assertIsNone(game.draft_icon_id(icons,np.zeros_like(tile)))
        self.assertTrue(game.draft_verdict("婕莉","婕莉",a,1,None,
                                           located=True,reached=True).startswith("未確認"))


if __name__=="__main__":
    unittest.main()
