import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from tft_board import BoardPlan
from tft_evaluator import GameState, UnitState
from tft_live_bridge import LiveCommanderBridge
from tft_ppo_brain import PPOBrain
from tft_ppo_env import A_BUY, A_END, A_LEVEL, A_REROLL, Shared, N_ACTIONS
from tft_position_learning import correction, empty_tile, examples, fit, probability


class FormationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shared = Shared()
        with tempfile.TemporaryDirectory() as folder:
            cls.bridge = LiveCommanderBridge(ppo_brain=PPOBrain(shared.obs_dim, N_ACTIONS),
                                            ppo_path=Path(folder)/"isolated.pt",
                                            autonomous=True, device="cpu", think_mode=True)

    def setUp(self):
        self.bridge.reset_match()
        self.engine = self.bridge.think_engine
        self.board = b = BoardPlan(0)
        self.model = self.bridge.position_model
        self.front = next(k for k in b.stats if probability(self.model,b,k)<.2)
        self.back = next(k for k in b.stats if probability(self.model,b,k)>.8)
        self.frame = np.zeros((8,8,3), np.uint8)

    def plan(self, level, space):
        b = self.board
        return self.bridge.choose_board_plan(
            b, self.frame, level, [], board_positions=list(b.roles),
            bench_positions=[(x,690) for x in b.known], has_open_space=space,
            stage="3-1", hp=60, gold=20, allow_equip=False)

    def test_model_is_fit_from_samples(self):
        champs = {"x":{"range":2}}
        self.assertLess(fit(champs, [("x",0,1)]*10)["x"],.5)
        self.assertGreater(fit(champs, [("x",3,1)]*10)["x"],.5)
        data = {"gamedata":{"champions":[{"key":"x"}]},
                "comps":[{"boards":{"a":{"status":"ok","units":[{"key":"x","pos":[3,2]}]}}}]*2}
        self.assertEqual(len(examples(data)[1]),1)

    def test_correction_both_directions(self):
        for name,y in ((self.front,587),(self.back,362)):
            self.board.roles = {(607,y):name}
            self.board.known = {408:name}
            plan = self.plan(1,False)
            self.assertEqual(plan[0],"POSITION")
            self.assertEqual(plan[2][1]>520,name==self.back)

    def test_conflicts_skip_pending_unknown_and_occupied(self):
        b = self.board
        b.roles = {(607,587):self.front}
        b.pending_pair = (1,(607,587),"pending")
        self.assertIsNone(correction(self.model,b,list(b.roles),[]))
        b.pending_pair = None
        self.assertIsNone(correction(self.model,b,list(b.roles),["POSITION"]*2))
        self.assertIsNone(correction(self.model,b,[(705,587)],[]))
        self.assertNotEqual(empty_tile([(957,362)],False),(957,410))

    def test_unique_deployment_over_duplicate(self):
        b = self.board
        b.roles = {(607,362):self.front}
        b.known = {408:self.front,529:self.back}
        plan = self.plan(2,True)
        self.assertEqual(plan[:2],("BENCH",(529,737)))
        self.assertGreater(plan[2][1],520)
        self.assertEqual(plan,self.plan(2,True))

    def test_only_duplicate_can_fill_empty_slot(self):
        self.board.roles = {(607,362):self.front}
        self.board.known = {408:self.front}
        self.assertEqual(self.plan(2,True)[0],"BENCH")

    def test_simulated_deploy_respects_unique_choice(self):
        a, b = UnitState(name=self.front), UnitState(name=self.back)
        board, _ = self.engine._simulate_best_board_fill((a,),(a,b),2)
        self.assertEqual({u.name for u in board},{a.name,b.name})

    def decide(self, state, actions):
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[A_END]+actions] = True
        original = mask.copy()
        plan,_ = self.engine.deliberate_economy(state, [], mask)
        np.testing.assert_array_equal(mask, original)
        return plan

    def test_empty_level_is_not_counted_as_strength(self):
        state = GameState(level=3,stage="2-1",gold=80,hp=40,board=(UnitState(name=self.front),),
                          bench=(),shop=(None,)*5)
        self.assertEqual(self.decide(state,[A_LEVEL]).act_code,"WAIT")
        self.assertIn("未增加可上陣戰力",self.engine.economy_trace)

    def test_affordable_level_with_followup_never_charges_shop_to_xp(self):
        names = list(self.board.stats)
        state = GameState(level=3,stage="2-1",gold=80,hp=40,
                          board=tuple(UnitState(name=x) for x in names[:3]),
                          bench=(),shop=(names[5],None,None,None,None))
        plan = self.decide(state,[A_LEVEL,A_BUY])
        self.assertIn("F_LEVEL=",self.engine.economy_trace)
        if plan.act_code=="F_LEVEL":
            self.assertEqual(80-plan.expected_gold,4*((self.engine.catalog.xp_needed(3)+3)//4))
            self.assertIn("商店補位",plan.reason)

    def test_reroll_must_allow_purchase_and_compete_with_visible_upgrades(self):
        state = GameState(level=3,stage="2-1",gold=2,hp=40,board=(UnitState(name=self.front),),
                          bench=(),shop=(None,)*5)
        self.assertEqual(self.decide(state,[A_REROLL]).act_code,"WAIT")
        state = GameState(level=3,stage="2-1",gold=30,hp=40,
                          board=(UnitState(name=self.front),),bench=(),
                          shop=(self.back,None,None,None,None))
        self.decide(state,[A_REROLL,A_BUY])
        self.assertIn("SHOP_1=",self.engine.economy_trace)
        self.assertIn("五格預期",self.engine.economy_trace)

    def names(self, cost):
        return [u.name for u in self.engine.catalog.by_cost[cost]
                if u.name in self.board.stats and u.slots == 1]

    def economy(self, shop, *, gold=8, level=6, used=(), bench=None, space=False):
        b = self.board
        return self.bridge.decide_economy(
            b, None, shop, gold, level, used, stage="3-2", hp=45,
            board_positions=list(b.roles), board_full_ui=not space,
            bench_positions=bench if bench is not None else [(x, 690) for x in b.known])

    def test_level_reopens_deploy_after_two_earlier_drops(self):
        a, b, c = self.names(1)[:3]
        self.board.roles = {(607,441):a, (722,441):b}
        self.board.known = {408:a, 529:c}
        move = self.bridge.choose_board_plan(
            self.board, None, 3, ["BENCH","BENCH","F_LEVEL"],
            board_positions=list(self.board.roles), bench_positions=[(408,690),(529,690)],
            has_open_space=True, stage="2-2", allow_equip=False)
        self.assertEqual(move[:2], ("BENCH",(529,737)))

    def test_deploy_does_not_depend_on_stale_board_population_prompt(self):
        """A missed blue population hint must not suppress a valid bench move."""
        a, b = self.names(1)[:2]
        self.board.roles = {(607,441): a}
        self.board.known = {408: b}
        move = self.bridge.choose_board_plan(
            self.board, None, 2, [],
            board_positions=list(self.board.roles),
            bench_positions=[(408,690)],
            has_open_space=False, stage="2-2", allow_equip=False)
        self.assertIsNotNone(move)
        self.assertEqual(move[:2], ("BENCH", (408,737)))

    def test_affordable_empty_slot_precedes_more_xp_or_roll(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:5])}
        plan = self.economy([names[0],names[5]], gold=51, space=True)
        self.assertEqual(plan.act_code, "SHOP_2")
        self.assertIn("優先補足空位", self.bridge.economy_trace)
        self.assertNotIn(names[5], self.bridge.just_bought_this_stage)
        self.bridge.confirmed_purchase(names[5])
        self.assertIn(names[5], self.bridge.just_bought_this_stage)

    def test_fix_duplicate_before_position_without_touching_items(self):
        dup = self.names(1)[0]
        self.board.roles = {(607,441):dup, (722,441):dup}
        self.board.itemized = {(607,441)}
        self.board.known = {408:self.names(4)[0]}
        move = self.plan(2,False)
        self.assertEqual(move[0],"SWAP")
        self.assertEqual(move[3][0], (722,441))
        self.board.swap_failed.add((0,round(722/40),round(441/40)))
        retry = self.plan(2,False)
        self.assertTrue(retry is None or retry[0] != "SWAP")

    def test_dont_simulate_swapping_unidentified_or_itemized_units(self):
        board = (UnitState(None), UnitState(self.names(1)[0], items=1))
        reserve = (UnitState(self.names(5)[0]),)
        self.assertEqual(self.engine._simulate_best_board_fill(board,reserve,2), (board,reserve))

    def test_buy_visible_early_upgrade_and_swap_it_in(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:3])}
        upgrade = self.names(3)[0]
        decision = self.economy([upgrade], gold=3, level=3)
        self.assertEqual(decision.act_code, "SHOP_1")
        self.board.known = {408:upgrade}
        move = self.plan(3,False)
        self.assertEqual(move[0], "SWAP")
        self.assertEqual(move[3][2], upgrade)

    def test_full_bench_protected_only_reinspect_and_replan(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:6])}
        bars = [(408+121*i,690) for i in range(9)]
        self.board.known = {408:names[6]}
        self.board.blocked = True
        protected = self.bridge.just_bought_this_stage
        protected.add(names[6])
        shop = [self.names(4)[0]]
        self.assertIsNone(self.economy(shop,bench=bars).sell_target)
        used = []
        for i in (1,2):
            probe = self.board.pressure_inspection(bars,"3-2",used,protected)
            self.assertEqual(probe,bars[i])
            used.append("FULL_INSPECT")
            self.board.remember_unit(probe,names[6+i])
        self.assertIsNone(self.board.pressure_inspection(bars,"3-2",used,protected))
        decision = self.economy(shop,bench=bars,used=used)
        self.assertEqual(decision.act_code,"SELL")
        self.assertIn(decision.sell_target[2],names[7:9])

    def test_pressure_reads_bounded_and_skip_failed_or_ghost_slots(self):
        bars = [(408+121*i,690) for i in range(9)]
        self.board.ghost_bench_slots.add(0)
        self.assertIsNone(self.board.pressure_inspection(bars[:-1],"4-1",[]))
        self.assertEqual(self.board.pressure_inspection(bars,"4-1",[],failed={1}),bars[2])
        self.assertIsNone(self.board.pressure_inspection(bars,"4-1",["FULL_INSPECT"]*2))
        self.assertIsNone(self.board.pressure_inspection(bars,"4-1",["SELL_MISS"]*2))

    def test_overflow_blocks_xp_before_scoring_and_recovers(self):
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(self.names(1)[:6])}
        self.board.known = {408:self.names(2)[0]}
        shop = [self.names(3)[0]]
        self.assertNotEqual(self.economy(shop, gold=39, level=5).act_code, "F_LEVEL")
        self.assertIn("升等可用=False", self.bridge.economy_trace)
        self.assertIn("衝突=True", self.bridge.economy_trace)
        self.economy(shop, gold=39, level=6)
        self.assertIn("升等可用=True", self.bridge.economy_trace)

    def test_full_bench_with_four_known_still_reads_one_more(self):
        bars = [(408+121*i,690) for i in range(9)]
        self.board.known = {x:n for (x,y),n in zip(bars,self.names(1)[:4])}
        self.assertEqual(self.board.pressure_inspection(bars,"7-2",[]),bars[4])
        self.assertIsNone(self.board.pressure_inspection(bars,"7-2",["FULL_INSPECT"]))

    def test_no_sale_of_pair_or_equipment_to_free_slot(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:6])}
        self.board.known = {408:names[0],529:names[6]}
        self.board.held[names[6]] = ("component",)
        bars = [(408+121*i,690) for i in range(9)]
        self.assertIsNone(self.economy([self.names(3)[0]],bench=bars).sell_target)

    def test_first_purchase_on_full_board_requires_stable_field(self):
        unit = self.names(1)[0]
        before = np.zeros((8,8,3),np.uint8)
        after = before.copy()
        for end_pos, expected in [((609,442), {408:unit}), ((722,441), {})]:
            with self.subTest(end_pos=end_pos):
                plan = BoardPlan(0)
                def bars(frame):
                    return ([(607,441)], []) if frame is before else ([end_pos], [(408,690)])
                with patch("tft_board.roster",side_effect=bars):
                    plan.bought(before,after,unit)
                self.assertEqual(plan.known,expected)

    def test_unique_fill_over_expensive_duplicate(self):
        expensive = self.names(5)[0]
        cheap = self.names(1)[0]
        state = GameState(level=2,stage="2-1",gold=10,hp=85,
                          board=(UnitState(expensive),),shop=(expensive,cheap))
        self.assertEqual(self.decide(state,[A_BUY,A_BUY+1]).act_code,"SHOP_2")
