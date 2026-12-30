"""Isolated checks for the offline tactical curriculum."""
from dataclasses import replace
import unittest

import numpy as np

from tft_ppo_env import Shared, A_END, A_SELL_BENCH, TFTEnv, UnitState, STAGES
from tft_tactical_env import (TacticalEnv, APPRENTICES, CARDS, GLOVES, ITEMS, PICKS, PART,
                              offers, resources, gear_plan, layout, objective_combat_power)
from train_tactical_24576 import compare, POLICY, FIVE, DEV


class TacticalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()

    def setUp(self):
        self.e = TacticalEnv(self.shared, 128, hide_guide=True)

    def test_gear_and_reset_are_local(self):
        e = self.e
        self.assertFalse(self.shared.catalog.combat_v2)
        self.assertIsNot(self.shared.catalog,e.S.catalog)
        self.assertIs(e.cat,e.S.catalog)
        first = e.obs()
        e.board = (UnitState("汎"),)
        e.augment_inventory = ["暴風之劍"]*2
        e._auto_fill()
        self.assertEqual(e.board[0].item_names,("死神之刃",))
        self.assertEqual(e.augment_inventory,[])
        e.acquire_augment("避險基金")
        self.assertTrue(np.array_equal(first,e.reset(128)))
        self.assertFalse(e.cat.combat_context.cards or e.picks or e.augment_inventory)
        self.assertIsNone(resources()[0].pending)
        self.assertEqual(first.shape,TFTEnv(self.shared).obs().shape)

    def test_recipes_and_slots(self):
        policy,recipes,_ = resources()
        self.assertEqual(len(recipes),36)
        self.assertEqual(set(recipes.values()),set(ITEMS))
        self.assertTrue(policy.inference_only)
        for cost,item in recipes.items():
            i,u,parts,_ = gear_plan((UnitState("卡桑帝"),),cost,self.e.cat)
            self.assertEqual((i,u.item_names,parts),(0,(item,),cost))
            self.assertEqual(u.items,3 if item==GLOVES else 1)
        self.assertIsNone(gear_plan((UnitState("汎",items=1),),[GLOVES],self.e.cat))
        self.assertIsNone(gear_plan((UnitState("汎",items=3),),list(PART),self.e.cat))

    def test_proximity_gear_waits_for_melee_in_crafts_and_returns(self):
        ranged = UnitState("達瑞文", 2)
        melee = UnitState("卡桑帝")
        for inv in (["鎖子甲","巨人腰帶"], ["日炎斗篷"], ["離子星火"], ["均等法衣"]):
            self.assertIsNone(gear_plan((ranged,),inv,self.e.cat))
            plan = gear_plan((ranged,melee),inv,self.e.cat)
            self.assertEqual(plan[0],1)
            self.assertIsNone(gear_plan((ranged,plan[1]),inv,self.e.cat))

    def test_unlock_vest_does_not_force_sunfire_on_draven(self):
        e = self.e
        e.board = (UnitState("達瑞文",items=1,component="鎖子甲"),)
        e.unlocks.opened.add("Alistar")
        e.augment_inventory = ["巨人腰帶"]
        e._auto_fill()
        self.assertEqual(e.augment_inventory,["巨人腰帶"])
        self.assertEqual(e.board[0].component,"鎖子甲")
        e.augment_inventory.append("暴風之劍")
        e._auto_fill()
        self.assertEqual(e.augment_inventory,["巨人腰帶"])
        self.assertIsNone(e.board[0].component)
        self.assertNotIn("日炎斗篷",e.board[0].item_names)

    def test_sale_and_overflow(self):
        e = self.e
        e.board = (UnitState("汎",items=3,item_names=(GLOVES,)),)
        e.bench = (UnitState("汎",items=1,item_names=("死神之刃",)),)
        self.assertTrue(e._add("汎"))
        self.assertEqual(e.board[0].star,2)
        self.assertEqual(e.board[0].item_names,(GLOVES,))
        self.assertEqual(e.augment_inventory,["死神之刃"])
        e.bench = (UnitState("莉莉亞",items=1,item_names=("死亡之帽",)),)
        self.assertTrue(e.mask()[A_SELL_BENCH])
        e.step(A_SELL_BENCH)
        self.assertEqual(e.augment_inventory,["死神之刃","死亡之帽"])
        e._auto_fill()
        self.assertEqual(len(e.augment_inventory),2)

    def test_formation_affects_combat_and_event_positions(self):
        e = self.e
        e.board = (UnitState("汎"),UnitState("古拉格斯"))
        e._auto_fill()
        rear,front = e.board
        self.assertGreaterEqual(rear.slot_key[1],2)
        self.assertLess(front.slot_key[1],2)
        bad = (replace(rear,slot_key=front.slot_key),replace(front,slot_key=rear.slot_key))
        self.assertGreater(objective_combat_power(e.board,e.cat),objective_combat_power(bad,e.cat))
        fighters,*_ = e.event_sim.forecast(e.board,2,True)
        self.assertEqual([f.cell for f in fighters],[u.slot_key[::-1] for u in e.board])
        e.acquire_augment("雙生守衛")
        placed = layout((front,)*9+(rear,),e.cat)
        self.assertEqual(len(set(u.slot_key for u in placed)),10)
        self.assertEqual(sum(u.slot_key[1]==0 for u in placed),2)
        self.assertTrue(all(0<=x<7 and 0<=y<4 for x,y in (u.slot_key for u in placed)))

    def test_offers_and_delayed_rewards(self):
        e = self.e
        all_seen = set()
        for seed in range(200):
            m = offers(seed)
            self.assertEqual(tuple(m),PICKS)
            self.assertEqual(len(set(c for g in m.values() for c in g)),9)
            for g in m.values():
                all_seen.update(g)
        self.assertEqual(all_seen,set(CARDS+APPRENTICES))
        e.menu["2-1"] = APPRENTICES[:3]
        while STAGES[e.s_idx]!="2-1":
            e.step(A_END)
        self.assertIn(e.picks["2-1"],APPRENTICES[:3])
        self.assertEqual(len(e.augment_inventory),2)
        for _ in range(3):
            e.step(A_END)
        self.assertEqual(e.pvp,3)
        self.assertEqual(len(e.augment_inventory),3)  # deferred part and two carousel parts
        self.assertEqual(e.stats["picks"],1)

    def test_paired_checks(self):
        self.assertEqual(len(set(POLICY)|set(DEV)|set(FIVE)),len(POLICY)+len(DEV)+len(FIVE))
        sample = dict(seed=1,rank=5,scale=1.36,menu=offers(1),drops=[[1,2]])
        self.assertEqual(compare([sample],[dict(sample,rank=4)])["gained"],1)
        with self.assertRaises(ValueError):
            compare([sample,sample],[sample,sample])
        for other in [dict(rank=0),dict(seed=2),dict(menu={}),dict(drops=[[2,3]])]:
            with self.assertRaises(ValueError):
                compare([sample],[dict(sample,**other)])
