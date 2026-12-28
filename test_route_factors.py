"""Regression tests for the 24576 formation / economic decision boundary."""
import unittest
from dataclasses import replace
import numpy as np
import torch

from eval_route_factors import configure
from tft_combat_augments import Context, resolve
from tft_evaluator import GameState, UnitState
from tft_ppo_env import Shared, N_ACTIONS, A_END, A_BUY
from tft_sim_trainer import objective_combat_power
from tft_think_engine import ThinkEngine


class Dummy:
    total_neurons = 24576

    def __call__(self, obs, mask):
        return torch.zeros_like(mask,dtype=torch.float32),torch.zeros(1)

    def activity_ui(self, obs):
        return []


class TestRouteFactors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Shared()

    def setUp(self):
        self.e = ThinkEngine(self.s.catalog,ppo_brain=Dummy(),ppo_shared=self.s,
                             autonomous=True,device="cpu",align_ppo_power=True,
                             require_route_evidence=True)
        self.e.enable_five_routes()
        self.c = self.e.five
        self.mask = np.zeros(N_ACTIONS,dtype=bool)
        self.mask[A_END] = True

    def test_same_battle_value_no_match_leak(self):
        other = ThinkEngine(self.s.catalog,ppo_brain=Dummy(),ppo_shared=self.s,
                            autonomous=True,device="cpu")
        self.assertIs(self.e.ppo_shared.catalog,self.e.catalog)
        self.assertIsNot(self.e.ppo_shared,self.s)
        self.assertFalse(self.s.catalog.combat_v2)
        u = UnitState("汎",2,1,(6,3),("死神之刃",))
        state = GameState(4,26,board=(u,),stage="2-1",hp=82)
        powers = []
        for cards in [(),(resolve("保鑣訓練"),)]:
            self.e.catalog.combat_context = Context(cards,level=4,hp=82)
            self.e._ppo_priors(state,(),self.mask)
            power = self.e._last_obs_np[25]*100.
            self.assertAlmostEqual(power,objective_combat_power(state.board,self.e.catalog),places=4)
            powers.append(power)
        self.assertNotEqual(*powers)
        self.assertIsNone(other.catalog.combat_context)

    def test_shop_only_cannot_protect_or_add_speculative_reserves(self):
        r = self.c.routes[0]
        main = r["carry"]
        state = GameState(3,34,board=(UnitState("汎",2),UnitState("莉莉亞",2),
                                       UnitState("古拉格斯",2)),shop=(main,),stage="2-2",hp=90)
        self.e.update_comp_routes(state)
        self.assertFalse(self.c.committed)
        self.assertTrue(self.e.top_routes)
        for key in self.c.primary["core"]:
            self.assertEqual(self.e.unit_route_weight(key),(0.,False))
        self.mask[A_BUY]=True
        rec,_=self.e.deliberate_economy(state,(),self.mask)
        self.assertEqual(rec.ppo_action,A_END)

    def test_owned_route_still_can_rank_and_select(self):
        r=self.c.routes[1]
        state=GameState(8,50,board=tuple(UnitState(n) for n in r["lineups"]["8"]),stage="4-2",hp=61)
        self.e.update_comp_routes(state)
        self.assertTrue(self.c.committed)
        self.assertEqual(self.c.primary["name"],r["name"])
        self.assertTrue(self.e.unit_route_weight(r["carry"])[1])
        configure(self.e,"011")
        self.assertEqual(self.e.unit_route_weight(r["carry"]),(0.,False))
        self.assertFalse(self.c.xp_allowed(replace(state,level=7),8))

    def test_control_flags_are_independent(self):
        for same in (True,False):
            for evidence in (True,False):
                engine = ThinkEngine(self.s.catalog,ppo_brain=Dummy(),ppo_shared=self.s,
                                     autonomous=True,device="cpu",align_ppo_power=same,
                                     require_route_evidence=evidence)
                engine.enable_five_routes()
                engine.update_comp_routes(GameState(3,20,shop=("姬亞娜",),stage="2-2",hp=90))
                self.assertFalse(engine.five.committed)
                self.assertEqual(engine.ppo_shared.catalog is engine.catalog,same)
                self.assertEqual(engine.unit_route_weight(engine.five.primary["carry"])[0]==0,evidence)
                self.assertFalse(self.s.catalog.combat_v2)

    def test_unlock_pool_observation_and_owned_copies(self):
        from tft_unlocks import UnlockTracker
        e=self.e
        tracker=e.shop_tracker=UnlockTracker(e.catalog)
        s=GameState(10,40)
        initial=e.shop_odds(s)
        self.assertAlmostEqual(sum(initial.values()),1.)
        self.assertTrue(set(initial).isdisjoint(tracker.lookup))
        name=next(iter(tracker.prices))
        self.assertIn(name,e.shop_odds(replace(s,shop=(name,))))
        self.assertNotIn(name,e.shop_odds(s))
        tracker.observed_shop([name])
        tracker.observed_shop([name])
        before=e.shop_odds(s)
        self.assertGreater(before[name],0.)
        self.assertLess(e.shop_odds(replace(s,bench=(UnitState(name,2),)))[name],before[name])
        self.assertNotIn(name,e.shop_odds(replace(s,board=(UnitState(name,3),))))
        self.assertFalse(tracker.opened)
        e.reset_match()
        self.assertIsNone(e.shop_tracker)

    def test_legendary_price_and_affordable_roll_gain(self):
        from tft_unlocks import UnlockTracker
        e=self.e
        tracker=e.shop_tracker=UnlockTracker(e.catalog)
        for name,cost in tracker.prices.items():
            tracker.opened.add(tracker.lookup[name])
            s=GameState(10,6,shop=(name,),stage="6-2",hp=51)
            self.assertEqual(e.catalog.get(name).cost,5)
            self.assertEqual(e.shop_price(e.catalog.get(name)),cost)
            self.assertEqual(cost,7)
            self.assertIn(name,e.shop_odds(s))
            self.assertEqual(e._roll_power_gain(s,(),(),6,.5,odds={name:1.}),0.)
            self.mask[A_BUY]=True
            rec,_=e.deliberate_economy(s,(),self.mask)
            self.assertEqual(rec.ppo_action,A_END)
            rec,_=e.deliberate_economy(replace(s,gold=7),(),self.mask)
            self.assertEqual(rec.ppo_action,A_BUY)
            self.assertEqual(rec.expected_gold,0)

    def test_neutral_swap_respects_raw_combat_floor(self):
        configure(self.e,"110")
        self.assertIsNone(self.c.swap_score("汎","莉莉亞",-.1,True))
        self.assertIsNone(self.c.swap_score("汎","莉莉亞",.49,False))
        self.assertEqual(self.c.swap_score("汎","莉莉亞",.5,False),.5)
        self.assertTrue(self.c.swap_score("汎","莉莉亞",0.,True)>0)
