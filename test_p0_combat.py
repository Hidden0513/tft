"""Offline replay of bar geometry, verified actions and fixed S19 duels."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np

from tft_board import BoardPlan
from tft_unit_memory import Evidence, badge
from tft_evaluator import Catalog, GameState, UnitState, simulate_add_unit, unit_base_power
from tft_combat import ITEMS, MODS, PROFILES, SPELLS, fight, stats, tile

F, B, C = (700,418), (408,698), (529,697)
AD, AP = "死神之刃", "死亡之帽"


def state(plan, field=(F,), bench=(B,)):
    return GameState.from_board_plan(plan, board_positions=field, bench_positions=bench,
                                     shop_names=[], gold=25, level=4)


class Tracking(unittest.TestCase):
    def setUp(self):
        self.plan = BoardPlan(0)

    def test_sparse_bar_needs_rank_corroboration(self):
        from tft_board import roster
        frame = np.zeros((1057,1920,3),np.uint8)
        frame[560:565,664:728] = (0,220,0)
        frame[558:566,684:690] = (0,220,0)
        self.assertEqual(roster(frame)[0],[])
        with patch("tft_board.badge",return_value=1):
            self.assertEqual(roster(frame)[0],[(696,562)])

    def test_badges_require_structure_and_confirmation(self):
        image = np.zeros((22,23,3), np.uint8)
        image[:] = (50,25,10)
        self.assertEqual(badge(image),0)
        for r,c in ((8,11),(12,7),(12,15),(6,16),(11,20)):
            image[r,c] = (240,180,130)
        self.assertEqual(badge(image),2)
        m = Evidence().seen(badge(image))
        self.assertEqual(m.star,0)
        self.assertEqual(m.seen(0).seen(2).star,0)
        self.assertEqual(m.seen(2).star,2)
        image[:] = (5,25,45)
        for col in (14,20):
            image[10:13,col:col+2] = (80,120,170)
        self.assertEqual(badge(image),1)
        self.assertEqual(badge(image[:11]),0)

    @patch("tft_board.roster", return_value=([F],[B]))
    @patch("tft_unit_memory.badge", side_effect=[2,1,2,1,0,0])
    def test_same_name_different_star_repeat_and_dropout(self, *_):
        p = self.plan
        p.remember_unit(F,"汎",field=True)
        p.remember_unit(B,"汎")
        p.observe(object())
        self.assertEqual(state(p).board[0].star_source,"unknown")
        p.observe(object())
        p.observe(object())
        u,v = state(p).board[0],state(p).bench[0]
        self.assertEqual((u.star,v.star,u.star_source),(2,1,"badge"))
        self.assertGreater(u.star_time,0)

    @patch("tft_board.roster", side_effect=lambda frame: frame)
    @patch("tft_board.preparation",return_value=True)
    def test_verified_buy_and_sale_do_not_reuse_gear(self,*_):
        p = self.plan
        p._restore_unit(B,False,Evidence("汎",2,"badge",gear=(AD,)))
        p.remember_unit(B,None)
        p.bought(([F],[C]),([F],[C,B]),"汎")
        u = state(p).bench[0]
        self.assertEqual((u.star,u.items,u.star_source),(1,0,"purchase"))
        p.bought(([F],[C,B]),([F],[C,B]),"汎")
        self.assertEqual(state(p).bench[0],u)

    @patch("tft_board.roster", side_effect=lambda frame: frame)
    @patch("tft_board.preparation",return_value=True)
    def test_merge_chain_requires_exact_disappearance(self,*_):
        p = self.plan
        D,E = (650,695),(771,695)
        p._restore_unit(F,True,Evidence("汎",2,"badge",gear=(AD,)))
        for pos,rank in ((B,1),(C,1),(D,2)):
            p._restore_unit(pos,False,Evidence("汎",rank,"badge"))
        pre,post = ([F],[B,C,D,E]),([F],[E])
        p.capacity = 4
        p.bought(pre,post,"汎")
        u = state(p).board[0]
        self.assertEqual((u.star,u.star_source,u.item_names),(3,"merge",(AD,)))
        p.bought(pre,post,"汎")
        self.assertEqual(state(p).board[0],u)

    def test_unknown_star_or_wrong_identity_does_not_force_merge(self):
        p = self.plan
        p._restore_unit(F,True,Evidence("汎",1,"badge"))
        for other in (Evidence("汎"),Evidence("燼",1,"purchase"),Evidence(None,1,"badge")):
            p.memory.put(B,False,other)
            self.assertIsNone(p.memory.merge(p,"汎",([F],[B]),([F],[])))
        v = replace(UnitState("汎"),star_source="unknown")
        self.assertEqual(simulate_add_unit((v,),(v,),UnitState("汎"))[2],0)

    @patch("tft_board.roster", side_effect=lambda frame: frame)
    def test_drift_move_swap_and_deploy(self,*_):
        p = self.plan
        p._restore_unit(F,True,Evidence("汎",2,"badge"))
        p._restore_unit(B,False,Evidence("燼",1,"purchase"))
        p.record_completed_item(F,AD)
        p.record_completed_item(F,AD)
        drift = (708,427)
        p.observe(([drift],[B]))
        target = (920,550)
        p._move_position_cache([drift],drift,target)
        self.assertEqual(state(p,(target,)).board[0].items,2)
        swap = ("SWAP",B,target,(target, B[0],"燼","汎"))
        pair = ([target],[B])
        self.assertTrue(p.verify_swap_frames(swap,[pair,pair],
                          lambda *a,field=False,**k:"燼" if field else "汎",lambda:pair))
        snapshot = state(p,(target,))
        self.assertEqual(snapshot.board[0].items,0)
        self.assertEqual(snapshot.bench[0].item_names,(AD,AD))
        self.assertEqual(snapshot.bench[0].star,2)
        after = ([target,F],[])
        self.assertTrue(p.verify_bench_frames(("BENCH",B,(700,466),1),pair,[after,after]))
        u = state(p,(F,target),()).board[0]
        self.assertEqual((u.star,u.item_names,u.items),(2,(AD,AD),2))
        self.assertGreater(u.gear_time,0)
        p.remember_unit(F,"凱爾",field=True)
        self.assertEqual(state(p).board[0].items,0)

    def test_gloves_and_feature_indices(self):
        from tft_equipment_learning import EquipmentPolicy
        p = self.plan
        p.remember_unit(F,"汎",field=True)
        p.record_completed_item(F,AD)
        policy = EquipmentPolicy.__new__(EquipmentPolicy)
        policy.defaults, policy.rows = {"Vayne":0}, {}
        policy.items = {"Deathblade":1,"InfinityEdge":2}
        candidate = ("EQUIP",None,(700,466),(None,None,None,"無盡之刃"))
        r = policy._candidate(p,candidate,np.zeros(8))
        self.assertAlmostEqual(r[-1][10],1/3)
        p.remember_unit(F,"凱爾",field=True)
        p.record_completed_item(F,"竊賊手套")
        self.assertTrue(p.equipment_full(F))
        self.assertEqual(state(p).board[0].item_names,("竊賊手套",))

    def test_panel_rank_needs_changed_box_and_exact_name(self):
        p = self.plan
        before = np.zeros((1057,1920,3),np.uint8)
        row = ("汎★★★",np.array([[10,20],[100,20],[100,40],[10,40]]),.98)
        with patch("tft_board.read_ocr",return_value=[row]):
            self.assertEqual(p.inspect_name(before,255-before,None),"汎")
            p.remember_panel(B,"汎")
            self.assertEqual(state(p).bench[0].star,3)
            self.assertIsNone(p.inspect_name(before,before,None))
            p.remember_panel(C,"汎")
            self.assertEqual(state(p,bench=(C,)).bench[0].star_source,"unknown")

    def test_component_follows_holder_then_is_replaced(self):
        p = self.plan
        p.remember_unit(F,"汎",field=True)
        p.record_component(F,4,True)
        self.assertEqual(state(p).board[0].component,"暴風之劍")
        p.record_completed_item(F,AD)
        u = state(p).board[0]
        self.assertEqual((u.component,u.items,u.item_names),(None,1,(AD,)))

    @patch("tft_board.roster",side_effect=lambda f:f)
    @patch("tft_board.has_space",return_value=False)
    def test_empty_bench_requires_verified_merge(self,*_):
        p = self.plan
        for pos,field in ((F,True),(B,False)):
            p._restore_unit(pos,field,Evidence("汎",1,"purchase"))
        p.bought(([F],[B]),([F],[]),"汎")
        self.assertEqual(state(p).board[0].star,2)
        self.assertFalse(p.known)

    def test_simulated_merge_retains_equipment(self):
        u = UnitState("汎",items=1,item_names=(AD,))
        board,bench,count = simulate_add_unit((u,),(u,),UnitState("汎"))
        self.assertEqual((board[0].star,board[0].item_names,bench,count),(2,(AD,AD),(),1))


class Combat(unittest.TestCase):
    def setUp(self):
        self.cat = Catalog.from_source_file()
        self.cat.combat_v2 = True
        self.carry = UnitState("汎",slot_key=(3,3))
        self.tank = UnitState("札克",slot_key=(2,0))
        self.right = (UnitState("凱爾"), UnitState("約瑞科"))

    def duel(self, u):
        return fight((u,self.tank),self.right,self.cat)

    def test_profiles_and_item_coverage(self):
        self.assertEqual(set(ITEMS.values()),set(MODS))
        self.assertEqual({i.key for i in self.cat.champs.values()},set(PROFILES))
        self.assertEqual(len(SPELLS),10)
        for key in SPELLS:
            for star in (1,2,3):
                self.assertGreater(stats(key,star,()).hp,0)
        self.assertEqual(self.cat.profile("札克")["role"],"Magic Tank")
        self.assertEqual(self.cat.profile("汎")["reach"],5)
        with self.assertRaises(ValueError):
            self.duel(UnitState(None))

    def test_stars_positions_and_item_identity(self):
        u = self.carry
        base = self.duel(u)
        higher = self.duel(replace(u,star=2))
        self.assertGreater(higher.winner,base.winner)
        ad,ap = [replace(u,item_names=(g,),items=1) for g in (AD,AP)]
        self.assertGreater(unit_base_power(ad,self.cat),unit_base_power(ap,self.cat))
        self.assertGreater(self.duel(ad).winner,self.duel(ap).winner)
        self.assertGreater(base.left[0].survived,self.duel(replace(u,slot_key=(3,0))).left[0].survived)
        self.assertEqual(tile(replace(u,slot_key=(957,507)),0,5)[1],2)
        self.assertGreater(base.left[1].healed,0)
        self.assertGreater(base.right[0].casts,0)

    def test_activated_traits_and_duplicates(self):
        j,t = UnitState("燼"),UnitState("瑟雷西")
        self.assertEqual(fight((j,j),self.right,self.cat).left[0].trait_bonus,0)
        self.assertGreater(fight((j,t),self.right,self.cat).left[0].trait_bonus,0)

    def test_kda_counts_highest_star_per_unique_unit(self):
        from tft_evaluator import combat_traits
        a,b = UnitState("莉莉亞"), UnitState("古拉格斯")
        self.assertEqual(combat_traits((a,a,b),self.cat)["KDA"],2)
        team = (a,replace(a,star=2),b)
        self.assertEqual(combat_traits(team,self.cat)["KDA"],3)
        self.assertGreater(fight(team,self.right,self.cat).left[0].trait_bonus,0)

    def test_deterministic_and_symmetric(self):
        first = self.duel(self.carry)
        other = fight(self.right,(self.carry,self.tank),self.cat)
        self.assertEqual(first,self.duel(self.carry))
        self.assertEqual(first.left,other.right)
        self.assertEqual(first.winner,-other.winner)
        self.assertEqual(fight(self.right,self.right,self.cat).winner,0)

    def test_env_with_actual_opponent_and_no_shared_mutation(self):
        from tft_ppo_env import Shared,TFTEnv,A_END
        shared = Shared()
        env = TFTEnv(shared,seed=37,opponent_board=lambda stage,opp:self.right)
        self.assertFalse(shared.catalog.combat_v2)
        env._equipment_drop(frozenset())
        self.assertTrue(env.board[0].item_names)
        for _ in range(10):
            env.step(A_END)
            if env.last_battle:
                break
        self.assertIsNotNone(env.last_battle)
        self.assertEqual([u.key for u in env.last_battle.right],["Kayle","Yorick"])
        self.assertEqual(env.wins,int(env.last_battle.winner>0))


if __name__ == "__main__":
    unittest.main()
