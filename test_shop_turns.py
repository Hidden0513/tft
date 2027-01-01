"""Regression tests for the fresh-shop turn between repeated loot inputs."""
import unittest
from unittest.mock import patch

import numpy as np

import pc_tft_fly_v3_yolo as game


class OrbSpaceTests(unittest.TestCase):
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
