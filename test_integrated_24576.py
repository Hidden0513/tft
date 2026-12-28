"""Regression coverage for the 6d58033 integration. No live input or weight writes."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from tft_augment_policy import passive_estimate, CARDS
from tft_board import BoardPlan
from tft_unit_memory import Evidence
from tft_evaluator import Catalog, GameState, UnitState
from tft_unlocks import UnlockTracker
from tft_unlock_models import UnlockModels
from tft_ppo_env import A_SWAP, A_END
from eval_integrated_24576 import compare


class Integrated(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Catalog.from_source_file()
        cls.cat.combat_v2 = True
        cls.names = {info.key:info.name for info in cls.cat.champs.values()}

    def test_verified_star_and_gear_must_be_on_same_copy(self):
        name = self.names["Ziggs"]
        p = BoardPlan(0)
        a,b=(600,410),(720,410)
        p._restore_unit(a,True,Evidence(name,2,"merge"))
        p._restore_unit(b,True,Evidence(name,1,"badge"))
        p.record_completed_item(b,"死神之刃")
        t = UnlockTracker(self.cat)
        for pos,expected in [(None,False),(a,True)]:
            if pos:
                p.record_completed_item(pos,"死亡之帽")
            state = GameState.from_board_plan(p,board_positions=[a,b],bench_positions=[],
                                               shop_names=[],gold=10,level=2)
            t.board(state.board,2,partial=True)
            self.assertEqual("Kobuko" in t.opened,expected)
        self.assertIn("Kobuko",t.lower_bounds)

    def test_star_evidence_bounds_an_unlock_hint(self):
        models=UnlockModels()
        u=UnitState(self.names["Neeko"],1,star_source="badge")
        v=UnitState(self.names["Lillia"],3,star_source="merge")
        state=GameState(1,10,board=(u,),bench=(v,))
        def predict(s):
            return models.conservative_swap("AkaliKDA",self.cat,s,[A_SWAP])
        self.assertEqual(predict(state),A_SWAP)
        self.assertEqual(predict(replace(state,bench=(replace(v,star_source="unknown"),))),A_END)

    def test_augment_estimate_keeps_the_equipped_unit(self):
        u=UnitState(self.names["Vayne"],2,1,(720,565),("死神之刃",),"badge",gear_source="verified")
        state=GameState(1,10,board=(u,),stage="2-1")
        with patch("tft_augment_policy.objective_combat_power",return_value=10) as power:
            self.assertIn(passive_estimate(state,self.cat,CARDS[:3],"2-1",97,10,12),CARDS)
        self.assertIs(power.call_args_list[0].args[0][0],u)

    def test_pairing_requires_matching_conditions(self):
        snap=dict(board=[dict(name="汎",star=1,item_names=[])],level=1,hp=100,cards=[])
        run=dict(hash="a",scale=1.18,choices=[],boards={"2-1":snap},rank=2)
        a={1:run}
        self.assertEqual(compare(a,a,[(1,1.18)])["results"]["all"]["duel_local_draw_friend"],[0,1,0])
        for other in [{},{1:dict(run,choices=["飛昇"])},{1:dict(run,scale=1.5)}]:
            with self.assertRaises(ValueError):
                compare(a,other,[(1,1.18)])
