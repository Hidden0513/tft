"""Regression tests for the fresh-shop turn between repeated loot inputs."""
import unittest
from unittest.mock import patch

import numpy as np

import pc_tft_fly_v3_yolo as game


class ShopTurnTests(unittest.TestCase):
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
