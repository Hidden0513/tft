"""Check the boundaries between one paid shop, its purchases and the next round."""
import unittest
from types import SimpleNamespace
import numpy as np

from eval_roll_audit import Audit, route_probes
from tft_ppo_env import A_REROLL,A_END,A_BUY,Shared,N_ACTIONS,UnitState
from tft_think_engine import ThinkEngine


class RollAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared=Shared()

    def setup_game(self):
        e=Audit(self.shared,148,hide_guide=True)
        e.gold=50
        e.engine=ThinkEngine(self.shared.catalog,autonomous=True)
        e.engine.power_search=True
        e.engine.enable_five_routes()
        e.engine.economy_trace=""
        e.engine.update_comp_routes(e.to_game_state())
        return e

    def test_roll_boundaries_and_reset(self):
        e=self.setup_game()
        e.free_rolls=1
        e.step(A_REROLL)
        e.step(A_REROLL)
        e.step(A_END)
        self.assertEqual([x["paid"] for x in e.events],[0,2])
        self.assertTrue(all(not x["buys"] and not x["delta"] for x in e.events))
        self.assertIsNone(e.current)
        e.reset(148)
        self.assertFalse(e.events or e.rounds)

    def test_merging_unit_is_fielded_once(self):
        e=self.setup_game()
        u=UnitState("古拉格斯")
        e.board=(u,)
        e.bench=(UnitState(u.name),)
        e.step(A_REROLL)
        e.shop=(u.name,None,None,None,None)
        e.step(A_BUY)
        e.step(A_REROLL)
        first=e.events[0]
        self.assertEqual(first["on_field"],[u.name])
        self.assertTrue(first["buys"][0]["merge"])
        self.assertEqual(first["buys"][0]["star"],2)
        self.assertGreater(first["delta"],0)
        self.assertFalse(e.current["buys"])

    def test_no_credit_for_reserve_only(self):
        e=self.setup_game()
        e.board=(UnitState("古拉格斯"),)
        e.bench=()
        e.step(A_REROLL)
        e.shop=("姬亞娜",None,None,None,None)
        e.step(A_BUY)
        e.step(A_END)
        self.assertEqual(e.events[0]["delta"],0)
        self.assertFalse(e.events[0]["on_field"])
        self.assertFalse(e.events[0]["buys"][0]["merge"])

    def test_gap_only_penalizes_uncertain_spending(self):
        logp=np.zeros(N_ACTIONS)
        fn=ThinkEngine._roll_risk
        logp[A_END]=-6
        logp[A_REROLL]=-12
        self.assertAlmostEqual(fn(logp,.2,.25),.6)
        self.assertEqual(fn(logp,.2,1.),0)
        logp[A_REROLL]=-3
        self.assertEqual(fn(logp,.2,.25),0)

    def test_reference_routes_and_missing_tank(self):
        result=route_probes()
        self.assertEqual(len(result),5)
        self.assertTrue(all(x['final'] and x["missing_tank"] for x in result.values()))
        self.assertTrue(all(x['switch']==[4,4] for x in result.values()))
        self.assertEqual(sum(x['transition'][1] for x in result.values()),47)
