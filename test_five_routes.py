import json
import unittest
from dataclasses import replace

import numpy as np

from tft_board import BoardPlan
from tft_evaluator import GameState, UnitState
from tft_five_routes import BOOK, ROUTES, equipment_fit
from tft_ppo_env import Shared, N_ACTIONS, A_END, A_BUY, A_REROLL
from tft_think_engine import ThinkEngine
from train_five_routes import fit


def units(names):
    return tuple(UnitState(n) for n in names)


class FiveRoutesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Shared().catalog

    def setUp(self):
        self.engine = ThinkEngine(self.cat, autonomous=True)
        self.engine.power_search = True
        self.engine.enable_five_routes()
        self.coach = self.engine.five
        self.kda, self.vayne, self.jhin, self.kayle, self.rabbit = self.coach.routes

    def decide(self, state, *actions, used=()):
        mask = np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_END,*actions]] = True
        rec,_ = self.engine.deliberate_economy(state,used,mask)
        self.assertTrue(mask[rec.ppo_action])
        return rec

    def test_data_scope_and_reconstruction(self):
        book = json.loads(BOOK.read_text(encoding="utf8"))
        self.assertEqual(tuple(r["name"] for r in book["routes"]),ROUTES)
        self.assertEqual(sum(r["games"] for r in book["routes"]),281)
        for route in self.coach.routes:
            for lv,row in route["levels"].items():
                self.assertEqual(fit(row["examples"],route["prior"]),row["weights"])
                self.assertEqual(row["estimated"],route == self.rabbit and lv in ("5","6"))
            for lv,line in route["lineups"].items():
                self.assertLessEqual(len(line),int(lv))
                self.assertTrue(all(self.cat.get(n) for n in line))

    def test_each_final_line_is_selectable_and_guides_equipment(self):
        for r in self.coach.routes:
            self.engine.reset_match()
            lv = r["target"]
            state = GameState(lv,50,board=units(r["lineups"][str(lv)]),stage="4-2")
            routes = self.engine.update_comp_routes(state)
            self.assertEqual(routes[0].name,r["name"])
            self.assertEqual(set(self.engine.dynamic_target_sets()[0]),set(r["core"]))
            b = BoardPlan(0)
            self.coach.bind(b)
            self.assertEqual(b.guide.comp["name"],r["name"])
            self.assertTrue(b.guide.recommended)
            self.assertIn(r["name"],self.engine.build_ui_summary()["reason"])

    def test_opening_and_pivot(self):
        opening = self.kda["levels"]["4"]["examples"][0]["units"]
        state = GameState(4,12,board=units(n for n,_ in opening),stage="2-1")
        self.assertEqual(self.engine.update_comp_routes(state)[0].name, ROUTES[0])
        for _ in range(5):
            self.engine.update_comp_routes(state)
        self.assertEqual(self.engine.memory.pivot_count,0)
        later = GameState(8,25,board=units(self.rabbit["lineups"]["8"]),stage="4-3")
        self.assertEqual(self.engine.update_comp_routes(later)[0].name,ROUTES[4])
        self.assertEqual(self.engine.memory.pivot_count,1)

    def test_component_cannot_be_used_twice(self):
        self.assertLess(equipment_fit([4],[[4,4]]),equipment_fit([4,4],[[4,4]]))
        self.assertEqual(equipment_fit([4,4],[[4,4],[4,4]]),equipment_fit([4,4],[[4,4]]))

    def test_verified_copy_floor_merge_sale_and_reset(self):
        c = self.coach
        main = self.kda["carry"]
        state = GameState(6,40,board=(UnitState(main,2),),stage="3-2")
        c.rank(state,())
        c.bought(main)
        for _ in range(3):
            c.rank(replace(state,bench=(UnitState(main),)),())
        self.assertEqual(c.copies[main],4)
        c.sold(main)
        c.rank(state,())
        self.assertEqual(c.copies[main],3)
        self.engine.reset_match()
        self.assertFalse(c.copies)
        self.assertFalse(c.primary)

    def test_reroll_at_six_only_with_evidence(self):
        c = self.coach
        main,tank = self.kda["carry"],self.kda["tank"]
        field = (UnitState(main,2),UnitState(tank,2)) + units(self.kda["lineups"]["6"][:2])
        state = GameState(6,62,board=field,stage="3-2",hp=70)
        c.rank(state,())
        self.assertFalse(c.chasing)
        state = replace(state,bench=units([main]))
        c.rank(state,())
        self.assertTrue(c.chasing)
        self.assertFalse(c.xp_allowed(state,55))
        self.assertTrue(c.can_roll(state,c.budget(state,0),[]))
        self.assertFalse(c.can_roll(replace(state,gold=51),50,[]))
        self.assertFalse(c.can_roll(state,50,["D_REROLL"]*4))
        c.rank(replace(state,board=(UnitState(main,3),UnitState(tank,2)),bench=()),())
        self.assertFalse(c.chasing)
        self.assertTrue(c.xp_allowed(state,30))

    def test_fast_eight_cash_and_stabilization(self):
        c = self.coach
        a,b = self.vayne["carry"],self.vayne["tank"]
        state = GameState(7,90,board=units([a,b]),stage="4-1",hp=72)
        c.rank(state,())
        self.assertFalse(c.xp_allowed(state,39))
        self.assertTrue(c.xp_allowed(state,40))
        self.assertFalse(c.can_roll(state,10,[]))
        state = replace(state,level=8,board=(UnitState(a,2,3),UnitState(b,2,2)))
        c.rank(state,())
        self.assertTrue(c.stable)
        self.assertFalse(c.can_roll(state,0,[]))
        self.assertEqual(self.decide(state,A_REROLL).act_code,"WAIT")

    def test_can_buy_core_while_not_cheating_mask(self):
        r = self.jhin
        state = GameState(8,42,board=units([n for n in r["lineups"]["8"] if n != r["carry"]]),
                          shop=(r["carry"],),hp=70,stage="4-2")
        self.assertEqual(self.decide(state,A_BUY,A_REROLL).act_code,"SHOP_1")
        self.assertEqual(self.decide(state).act_code,"WAIT")
        self.assertIn("五選一",self.engine.economy_trace)

    def test_background_cannot_vote_for_a_route(self):
        state = GameState(5,20,board=units(["古拉格斯","姬亞娜"]),stage="2-5")
        self.engine.update_comp_routes(state)
        before = self.coach.copies.copy(),self.coach.summary
        self.engine.background_deliberate(force=True)
        self.assertEqual((self.coach.copies,self.coach.summary),before)

    def test_shop_only_does_not_commit_economy(self):
        state = GameState(7,60,shop=(self.vayne["carry"],self.vayne["tank"]),stage="4-1",hp=72)
        self.engine.update_comp_routes(state)
        self.assertFalse(self.coach.committed)
        self.assertTrue(self.coach.xp_allowed(state,20))
        self.assertEqual(self.coach.roll_value(state,.7,False),.7)

    def test_equipment_changes_opening_selection(self):
        state = GameState(4,10,stage="2-1")
        for r in self.coach.routes:
            self.engine.reset_match()
            parts = [k for pair in r["recipes"] for k in pair]
            self.engine.update_comp_routes(state,component_ids=parts)
            self.assertIn(r["name"],[r.name for r in self.engine.top_routes])

    def test_unrelated_visible_upgrade_can_still_merge(self):
        core = self.vayne["carry"],self.vayne["tank"]
        other = next(n for n in self.cat.champs if self.cat.get(n).cost == 2
                     and n not in self.vayne["lineups"]["8"])
        lineup = [n for n in self.vayne["lineups"]["8"] if n not in core]
        state=GameState(8,38,board=units([*core,other,*lineup[:5]]),bench=units([other]),
                        shop=(other,),stage="4-2",hp=30)
        self.assertEqual(self.decide(state,A_BUY,A_REROLL).act_code,"SHOP_1")

    def test_verified_item_counts_live(self):
        from tft_live_bridge import LiveCommanderBridge
        b = BoardPlan(0)
        b.equipment_slots = {(607,441):3,(722,441):2}
        state=GameState(8,42,board=(
            UnitState(self.jhin["carry"],2,1,(608,441)),
            UnitState(self.jhin["tank"],2,1,(722,441))),stage="5-1",hp=55)
        bridge = LiveCommanderBridge.__new__(LiveCommanderBridge)
        bridge.think_engine=self.engine
        enriched = bridge._with_equipment(state,b)
        self.engine.update_comp_routes(enriched)
        self.assertTrue(self.coach.stable)
        self.assertEqual(state.board[0].items,1)
