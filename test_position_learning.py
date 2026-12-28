import tempfile
import unittest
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
