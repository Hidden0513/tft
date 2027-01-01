"""Regression tests for the fresh-shop turn between repeated loot inputs."""
import unittest
from unittest.mock import patch

import numpy as np

import pc_tft_fly_v3_yolo as game


class OrbSpaceTests(unittest.TestCase):
    def test_late_orb_gain_needs_independent_confirmation(self):
        from types import SimpleNamespace
        from tft_board import BoardPlan
        frames = [object() for _ in range(5)]
        slots = [[(408,690)]]*3 + [[(408,690),(529,690)]]*2
        plan = SimpleNamespace(components=lambda f: [], same_tile=BoardPlan.same_tile,
                               collapsed=lambda b: False)
        with patch("tft_board.preparation",return_value=True), \
             patch("tft_board.roster",side_effect=lambda f: ([(500,400)],slots[frames.index(f)])), \
             patch.object(game,"bench_anvil_slots",return_value=set()):
            for extra in (None, frames[3]):
                self.assertIsNone(game.orb_reward_delta(frames[:4], plan, lambda: extra))
            self.assertEqual(game.orb_reward_delta(frames[:4],plan,lambda: frames[4]),"候補新增第2格")
            slots[4] = slots[0]
            self.assertIsNone(game.orb_reward_delta(frames[:4],plan,lambda: frames[4]))

    def test_pve_reward_uses_stable_tray_not_missing_bench_bars(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tft_board import BoardPlan
        # 014937, 2-7, orb (744,388). Empty tray through the first
        # disappearance, then a rod in row 330 on two consecutive frames.
        images = [np.zeros((400,80,3),np.uint8) for _ in range(5)]
        for img in images[3:]:
            img[315:345,17:47] = (140,50,170)
        plan = SimpleNamespace(components=lambda f: [(5,(32,330))] if f[330,32,0] else [],
                               same_tile=BoardPlan.same_tile)
        check = Mock(return_value=images[4])
        def delta(stage="2-7"):
            return game.pve_orb_component(images[:4],plan,stage,check)
        with patch("tft_board.roster",return_value=([(1077,309),(831,581),(1093,585)],[])) as roster:
            self.assertIsNone(delta("2-6"))
            check.assert_not_called()
            self.assertEqual(delta(),"野怪雙幀散件新增=巨型魔棒")
            check.assert_called_once()
            for invalid in (None,images[3],images[2]):
                check.return_value=invalid
                self.assertIsNone(delta())
            check.return_value=images[4]
            images[4][315:345,17:47]=(100,190,50)
            self.assertIsNone(delta())
            images[4][:]=images[3]
            images[0][315:345,17:47]=(0,170,150)
            self.assertIsNone(delta())
            images[0][:]=0
            roster.return_value=([(1077,309)],[(530,690)])
            self.assertIsNone(delta())

    def test_only_target_disappeared_among_other_orbs(self):
        ball, other = (.4,.5,.91), (.6,.5,.87)
        scans = ([ball,other], [other,ball], [(.601,.5,.85)], [other])
        self.assertTrue(game.isolated_orb_change(ball,scans,.62))
        for after in ([],[ball],[other,other],[(.6,.5,.4)],[(.65,.5,.89)]):
            self.assertFalse(game.isolated_orb_change(ball,(*scans[:2],after,[other]),.62))

    def test_orb_terminal_evidence_drives_gate_once(self):
        from tft_live_bridge import LiveCommanderBridge
        bridge = LiveCommanderBridge.__new__(LiveCommanderBridge)
        bridge._recorded_event_ids = set()
        bridge.orb_unconfirmed_episodes = 0
        space = game.OrbSpace("2-7")
        ball, route = (.4,.5,.9), ((700,529),(836,529))
        space.located(ball)
        space.routed(ball,route)
        self.assertIsNone(space.finish_pickup(ball,1,True,bridge,"A"))
        space.blocked = ball
        self.assertIsNone(space.finish_pickup(ball,2,True,bridge,"A"))
        space.blocked = None
        self.assertEqual(space.finish_pickup(ball,2,True,bridge,"A"),"失敗")
        self.assertIsNone(space.finish_pickup(ball,2,True,bridge,"A"))
        space.disappeared(ball,same_stage=True,confirmed=True)
        self.assertEqual(space.finish_pickup(ball,1,False,bridge,"B"),"未確認")
        # 28 overnight disappearances after only the first crossing point.
        space.located(ball)
        space.routed(ball,route,1)
        space.disappeared(ball,same_stage=True,confirmed=True)
        space.reward(ball,"候補新增第2格")
        self.assertEqual(space.finish_pickup(ball,1,False,bridge,"C"),"成功")
        self.assertEqual(bridge.orb_unconfirmed_episodes,2)

    def test_orb_delta_needs_stable_before_and_after_and_no_anvil(self):
        from types import SimpleNamespace
        from tft_board import BoardPlan
        frames=[object() for _ in range(4)]
        slots=[[(408,690)]]*2+[[(408,690),(529,690)]]*2
        items=[[],[],[],[]]
        plan=SimpleNamespace(components=lambda f: items[frames.index(f)],same_tile=BoardPlan.same_tile,
                             collapsed=lambda b:False)
        with patch("tft_board.preparation",return_value=True), \
             patch("tft_board.roster",side_effect=lambda f: ([(500,400)],slots[frames.index(f)])), \
             patch.object(game,"bench_anvil_slots",return_value=set()) as anvil:
            self.assertEqual(game.orb_reward_delta(frames,plan),"候補新增第2格")
            anvil.return_value={1}
            self.assertIsNone(game.orb_reward_delta(frames,plan))
            slots[3]=slots[0]
            self.assertIsNone(game.orb_reward_delta(frames,plan))
            slots[2]=slots[0]
            items[2]=items[3]=[(7,(32,330))]
            self.assertEqual(game.orb_reward_delta(frames,plan),"散件新增=巨人腰帶")
            slots[2]=slots[3]=[(408,690),(529,690)]
            anvil.return_value=set()
            self.assertEqual(game.orb_reward_delta(frames,plan),"散件新增=巨人腰帶、候補新增第2格")
            items[0]=items[1]=[(1,(32,330))]
            self.assertIsNone(game.orb_reward_delta(frames,plan))
            items[0]=items[1]=[]
            slots[2]=slots[3]=slots[0]
            items[3]=[]
            self.assertIsNone(game.orb_reward_delta(frames,plan))
            self.assertIsNone(game.orb_reward_delta([frames[0]]*4,plan))

    def test_reprice_after_overflow_refill_precedes_optional_inspections(self):
        turns = game.ShopTurns()
        turns.observed()
        turns.pending = turns.refill_review = True
        self.assertTrue(turns.take(shop_open=True,home=True,board=True,bench=True,
                                    transferring=False,resumed=False))
        self.assertTrue(turns.defer_inspection("5-5",5,71,8,False))
        self.assertFalse(turns.defer_inspection("5-5",5,71,8,True))
        turns.observed()
        self.assertFalse(turns.defer_inspection("5-5",5,71,8,False))

    def test_bench_review_before_roll_is_bounded_and_resumes_fresh_shop(self):
        from types import SimpleNamespace
        turns = game.ShopTurns()
        rec = SimpleNamespace(act_code="D_REROLL",review_board=True)
        self.assertFalse(turns.before_refresh(rec, blocked=True))
        self.assertTrue(turns.before_refresh(rec, blocked=False))
        self.assertTrue(turns.check_deploy([],False,True))
        self.assertFalse(turns.check_deploy([],False,True))
        self.assertTrue(turns.take(shop_open=True,home=True,board=True,bench=True,
                                   transferring=False,resumed=False))
        self.assertFalse(turns.before_refresh(rec, blocked=False))

    def test_orb_evidence_requires_route_and_records_two_frame_result(self):
        key=self.space.located(self.ball,slots=set(range(8)),confidence=.83)
        self.assertEqual(self.space.evidence[key]["disappear"],0)
        self.space.routed(self.ball,((900,472),(1100,472)))
        self.assertTrue(self.space.disappeared(self.ball,same_stage=True,confirmed=True))
        self.assertTrue(self.space.reward(self.ball,True))
        evidence=self.space.evidence_summary(self.ball)
        self.assertEqual(evidence["route_points"],2)
        self.assertEqual(evidence["disappear"],2)
        self.assertTrue(evidence["disappear_confirmed"])

    def test_late_review_only_schedules_one_fresh_observation(self):
        turns = game.ShopTurns()
        self.assertFalse(turns.late_review("3-5",110,eligible=True))
        self.assertFalse(turns.late_review("4-1",70,eligible=True))
        self.assertTrue(game.ShopTurns().late_review("4-6",103,eligible=True))
        self.assertTrue(game.ShopTurns().late_review("6-2",19,level=10,eligible=True))
        self.assertFalse(turns.late_review("5-5",59,eligible=True))
        self.assertFalse(turns.late_review("6-1",118,eligible=False))
        self.assertTrue(turns.late_review("6-1",118,eligible=True))
        prep = dict(shop_open=True,home=True,board=[1],bench=[1],transferring=False,resumed=False)
        self.assertTrue(turns.take(**prep))
        self.assertFalse(turns.late_review("6-1",118,eligible=True))
        turns.observed()
        self.assertTrue(turns.continue_xp("6-1",5,4))
        self.assertTrue(turns.take(**prep))
        self.assertFalse(turns.continue_xp("6-1",1,1))
        self.assertFalse(turns.continue_xp("6-1",5,0))
        self.assertTrue(turns.continue_xp("6-1",8,4))
        self.assertTrue(turns.continue_xp("6-1",8,4))
        self.assertFalse(turns.continue_xp("6-1",8,4))

    def setUp(self):
        self.space = game.OrbSpace("5-3")
        self.ball = (908/1920, 472/1057, .709)
        self.other = (984/1920, 132/1057, .66)
        self.bars = [(408+121*i, 690) for i in range(9)]

    def test_shop_first_sale_requires_same_unserviced_ball_and_free_slot(self):
        detector = unittest.mock.Mock()
        for after,ignored,free,allowed in (([],[],True,False),([self.other],[],True,False),
                ([self.ball],[self.ball],True,False),([self.ball],[],False,False),
                ([self.ball],[],True,True)):
            detector.find.side_effect = [[self.ball],after]
            with patch("tft_board.roster",side_effect=[([],self.bars),([],self.bars[int(free):])]):
                self.assertEqual(self.space.sale_candidate(None,None,detector,ignored),allowed)
        self.space.released(game.ShopTurns(),review_shop_for="葛雷夫")
        self.assertEqual(self.space.take_retry([self.ball],self.bars[1:]),self.ball)
        self.assertIsNone(self.space.take_retry([self.ball],self.bars[1:]))

    def test_orb_vacancy_is_not_consumed_by_pending_purchase(self):
        turns = game.ShopTurns()
        turns.observed()
        self.assertTrue(self.space.observe_stuck(self.ball,self.bars,[self.ball]))
        self.space.released(turns,review_shop_for="葛雷夫")
        def shop():
            return turns.take(shop_open=True,home=True,board=True,bench=True,
                              transferring=False,resumed=False,orb_retry=self.space.retry)
        self.assertFalse(shop())
        self.assertEqual(turns.purchase_target,"葛雷夫")
        self.assertEqual(self.space.take_retry([self.ball],self.bars[1:]),self.ball)
        self.assertTrue(shop())
        self.assertFalse(shop())
        turns.observed()
        self.assertIsNone(turns.purchase_target)

    def test_sale_yields_to_original_ball_once_on_a_new_frame(self):
        turns = game.ShopTurns()
        turns.pending = True
        self.assertTrue(self.space.observe_stuck(self.ball, self.bars, [self.ball]))
        fresh = (914/1920, 470/1057, .724)
        detector = unittest.mock.Mock()
        detector.find.return_value = [self.other, fresh]
        self.assertTrue(self.space.still_blocked(None, self.bars, detector))
        self.space.released(turns)
        self.assertFalse(turns.pending)
        self.assertEqual(self.space.take_retry([self.other, fresh], self.bars[1:]), fresh)
        self.assertIsNone(self.space.take_retry([fresh], self.bars[1:]))
        self.assertFalse(self.space.observe_stuck(fresh, self.bars, [fresh]))
        self.assertTrue(self.space.observe_stuck(self.other, self.bars, [self.other]))

    def test_stale_bench_neighbor_and_weak_match_cannot_authorize_sale(self):
        detector = unittest.mock.Mock()
        for bars, found in ((self.bars[:8], [self.ball]), (self.bars[:8]+self.bars[:1], [self.ball]),
                            (self.bars, [self.other]), (self.bars, [(*self.ball[:2], .61)]),
                            (self.bars, [self.ball, (930/1920,472/1057,.8)])):
            self.assertFalse(self.space.observe_stuck(self.ball, bars, found))
            self.assertTrue(self.space.observe_stuck(self.ball, self.bars, [self.ball]))
            detector.find.return_value = found
            self.assertFalse(self.space.still_blocked(None, bars, detector))

    def test_refilled_or_missing_does_not_redirect_to_other_ball(self):
        for bars, found in ((self.bars, [self.ball]), (self.bars[1:], [self.other])):
            space = game.OrbSpace("5-3")
            self.assertTrue(space.observe_stuck(self.ball, self.bars, [self.ball]))
            space.released(game.ShopTurns())
            self.assertIsNone(space.take_retry(found, bars))

    def test_retry_waits_only_for_same_weak_target_and_expires(self):
        weak = (*self.ball[:2], .431)
        self.space.observe_stuck(self.ball,self.bars,[self.ball])
        self.space.released(game.ShopTurns())
        self.assertIsNone(self.space.take_retry([weak,self.other],self.bars[1:]))
        self.assertEqual(self.space.take_retry([self.ball,self.other],self.bars[1:]),self.ball)
        self.space.observe_stuck(self.other,self.bars,[self.other])
        self.space.released(game.ShopTurns())
        for _ in range(3):
            self.assertIsNone(self.space.take_retry([(*self.other[:2],.43)],self.bars[1:]))
        self.assertIsNone(self.space.retry)

    def test_merge_requires_same_free_slot_on_fresh_frame(self):
        self.space.observe_stuck(self.ball,self.bars,[self.ball])
        self.space.released(game.ShopTurns(),set(range(8)))
        self.assertIsNone(self.space.take_retry([self.ball],self.bars[1:]))
        self.assertIsNone(self.space.retry)

    def test_carousel_net_slot_requires_two_consistent_frames(self):
        receipt = game.carousel_receipt
        self.assertIn("淨增一格", receipt({0}, {0, 3}, {0, 3}))
        self.assertIn("滿席", receipt(set(range(9)), set(range(9)), set(range(9))))
        self.assertIn("不足", receipt({0}, {0}, {0, 1}))
        self.assertIn("不足", receipt(None, {0}, {0}))
        self.assertIn("未見", receipt({0}, {1, 2}, {1, 2}))


class ShopTurnTests(unittest.TestCase):
    def test_two_seven_expired_shop_does_not_replan_same_card(self):
        turns = game.ShopTurns()
        for seconds in (3,1,0):
            self.assertTrue(turns.shop_closed(seconds,True))
            self.assertFalse(turns.shop_closed(seconds,False))
        for seconds in (4,None):
            self.assertFalse(turns.shop_closed(seconds,True))

    def test_deadline_uses_capture_age_and_only_reserves_one_shop(self):
        turns = game.ShopTurns()
        with patch.object(game,"short_countdown",side_effect=[8,None,None,None,1]), \
             patch.object(game.time,"monotonic",side_effect=[12,13,13,20,30]):
            self.assertEqual(turns.seconds_left(None,"3-1",10),6)
            self.assertEqual(turns.seconds_left(None,"3-1"),5)
            self.assertIsNone(turns.seconds_left(None,"3-2"))
            self.assertIsNone(turns.seconds_left(None,"3-1"))
            self.assertEqual(turns.seconds_left(None,"3-1",26),0)
        for seconds in (None,9,3,0):
            self.assertFalse(turns.due_for_shop(seconds))
        self.assertTrue(turns.due_for_shop(8))
        self.assertTrue(turns.pending)
        self.assertFalse(turns.due_for_shop(6))
        turns = game.ShopTurns()
        turns.observed()
        self.assertFalse(turns.due_for_shop(4))

    def test_late_shop_keeps_time_for_a_fresh_read_after_board_veto(self):
        turns = game.ShopTurns()
        turns.observed()
        self.assertTrue(game.board_time_short(("SWAP",), 6))
        self.assertTrue(turns.reserve_shop_time(6))
        self.assertTrue(turns.reserve_shop_time(5))
        self.assertFalse(turns.reserve_shop_time(9))
        self.assertFalse(turns.reserve_shop_time(None))
        self.assertFalse(turns.reserve_shop_time(6, blocked_orb=True))
        self.assertFalse(turns.pending)

    def test_low_health_window_includes_post_deploy_and_xp(self):
        turns = game.ShopTurns()
        with patch.object(game.time, "monotonic", return_value=turns.started+17):
            self.assertEqual(turns.budget("5-3",17,69,None),8)
            self.assertEqual(turns.budget("5-3",17,69,4),4)
            self.assertIsNone(turns.budget("5-3",36,69,None))
        turns.observed()
        turns.deployed("5-5",1,18)
        self.assertTrue(turns.pending)
        turns.observed()
        turns.deployed("5-5",1,18)
        self.assertFalse(turns.pending)
        turns.review_purchase("凱爾")
        self.assertTrue(turns.defer_inspection("5-2",36,56,8,False))
        turns.observed()
        self.assertIsNone(turns.purchase_target)

    def test_four_six_at_seven_hp_does_not_spend_first_turn_inspecting(self):
        t = game.ShopTurns()
        self.assertTrue(t.late_review("4-6",11,hp=7,eligible=True))
        self.assertTrue(t.defer_inspection("4-6",7,19,7,False))
        self.assertFalse(t.defer_inspection("4-6",7,19,7,True))
        t.observed()
        self.assertFalse(t.defer_inspection("4-6",7,19,7,False))
        t.continue_xp("4-6",5,4)
        self.assertTrue(t.defer_inspection("4-6",7,4,7,False))

    def test_split_level_on_three_five_avoids_expiring_shop_read(self):
        t = game.ShopTurns()
        self.assertTrue(t.continue_xp("3-5",7,4))
        self.assertTrue(t.pending)
        self.assertTrue(game.burst_expired(1,5.21,7.97,before_read=True))
        self.assertFalse(game.burst_expired(1,5.21,7.97))
        self.assertFalse(game.burst_expired(1,1.,2.,before_read=True))

    def test_emergency_economy_on_four_seven(self):
        t = game.ShopTurns()
        self.assertFalse(t.late_review("4-7",65,hp=10,eligible=False))
        self.assertTrue(t.late_review("4-7",65,hp=10,eligible=True))
        self.assertFalse(t.late_review("4-7",65,hp=10,eligible=True))

    def test_upgrade_reviews_full_board_once_without_stealing_orb_retry(self):
        turns = game.ShopTurns()
        turns.after_purchase = True
        used = ["SHOP_2"]
        self.assertFalse(turns.check_deploy(used,False,False))
        self.assertTrue(turns.check_deploy(used,False,True))
        self.assertFalse(turns.check_deploy(used,False,True))

    def setUp(self):
        self.turns = game.ShopTurns()
        self.prep = dict(shop_open=True, home=True, board=[(800,385)], bench=[(408,680)],
                         transferring=False, resumed=False)

    def test_two_coins_then_orb_must_allow_shop_before_second_pickup(self):
        sequence = []
        for pickup in ("coin1", "coin2", "orb"):
            if self.turns.take(**self.prep):
                sequence.append("shop")
                self.turns.observed()
            sequence.append(pickup)
            self.turns.picked_up()
        self.assertEqual(sequence, ["coin1","shop","coin2","orb"])
        self.assertFalse(self.turns.take(**self.prep))

    def test_does_not_steal_turn_after_normal_observation(self):
        self.turns.observed()
        self.turns.picked_up()
        self.assertFalse(self.turns.take(**self.prep))

    def test_board_actions_yield_one_fresh_shop_without_replaying_clicks(self):
        self.turns.request_observation()
        self.assertFalse(self.turns.take(**dict(self.prep, transferring=True)))
        self.assertFalse(self.turns.take(**dict(self.prep, home=False)))
        self.assertTrue(self.turns.take(**self.prep))
        self.assertFalse(self.turns.take(**self.prep))
        self.turns.observed()
        self.turns.request_observation()
        self.assertFalse(self.turns.take(**self.prep))

    def test_missing_preparation_does_not_consume_pending_turn(self):
        self.turns.picked_up()
        for key, value in (("shop_open",False),("home",False),("board",[]),("bench",[]),
                           ("transferring",True),("resumed",True)):
            self.assertFalse(self.turns.take(**dict(self.prep, **{key:value})))
        self.assertTrue(self.turns.take(**self.prep))
        self.assertFalse(self.turns.take(**self.prep))
        self.turns.picked_up()
        self.assertTrue(self.turns.take(**self.prep))

    def test_new_plan_once_only_no_replay(self):
        self.turns.observed()
        self.assertTrue(self.turns.replan("覆核期間畫面變動(商店按鈕)"))
        self.assertTrue(self.turns.take(**self.prep))
        self.turns.observed()
        self.assertFalse(self.turns.replan("商店未確認"))
        self.assertFalse(self.turns.take(**self.prep))
        self.assertFalse(game.ShopTurns().take(**self.prep))

    def test_changed_identity_or_control_does_not_trigger_retry(self):
        for reason in ("目標格卡圖不符","目標格牌名不符","覆核期間畫面變動(金幣、卡圖)",
                       "覆核期間畫面變動(牌名)","畫面已過期","回合已變","金幣已變",
                       "視窗或控制狀態已變","通過"):
            self.assertFalse(self.turns.replan(reason))
            self.assertFalse(self.turns.take(**self.prep))

    def test_fifth_slot_still_requires_matching_portrait(self):
        frame = np.random.default_rng(33).integers(0,256,size=(720,1280,3),dtype=np.uint8)
        changed = frame.copy()
        changed[615:690,865:985] = 0
        with patch.object(game.time,"sleep"):
            result = game.verify_shop_purchase(frame,4,"希格斯",62,"3-6",None,
                                               lambda: changed,game.time.monotonic()+5)
        self.assertEqual(result,"目標格卡圖不符")
        self.assertFalse(self.turns.replan(result))
