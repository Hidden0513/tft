import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from tft_board import BoardPlan
from tft_evaluator import GameState, UnitState
from tft_live_bridge import LiveCommanderBridge
from tft_ppo_brain import PPOBrain
from tft_ppo_env import A_BUY, A_END, A_LEVEL, A_REROLL, A_SELL_BENCH, Shared, N_ACTIONS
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

    def test_guide_position_must_be_empty_and_consistent_with_learned_role(self):
        from types import SimpleNamespace
        from tft_position_learning import placement
        b = self.board
        b.formation_coach = SimpleNamespace(primary={"name":"test"})
        b.formation_level = 6
        with patch.object(b.guide,"position",return_value=(3,0)):
            self.assertEqual(placement(self.model,b,[],self.back),(607,635))
            self.assertNotEqual(placement(self.model,b,[(607,587)],self.back),(607,635))
            self.assertLess(placement(self.model,b,[],self.front)[1],500)

    def test_finish_item_before_nonessential_swap(self):
        a, b = self.names(1)[:2]
        self.board.roles = {(607,441):a,(722,441):b}
        self.board.known = {408:self.names(5)[0]}
        self.board.pending_pair = (3,(607,441),"刺藤胸甲")
        self.board.components = lambda frame: [(3,(32,277))]
        result = self.bridge.choose_board_plan(
            self.board,self.frame,2,["EQUIP"],board_positions=list(self.board.roles),
            bench_positions=[(408,690)],has_open_space=False,stage="2-1",hp=80,gold=20)
        self.assertEqual(result[:3],("EQUIP",(32,277),(607,489)))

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

    def economy(self, shop, *, gold=8, level=6, used=(), bench=None, space=False, blocked_orb=False):
        b = self.board
        return self.bridge.decide_economy(
            b, None, shop, gold, level, used, stage="3-2", hp=45,
            board_positions=list(b.roles), board_full_ui=not space, blocked_orb=blocked_orb,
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

    def test_verified_empty_slot_completes_active_unlock_without_granting_it(self):
        from tft_unlocks import UnlockTracker
        self.addCleanup(setattr,self.engine,"five",self.engine.five)
        self.addCleanup(setattr,self.bridge,"unlocks",getattr(self.bridge,"unlocks",None))
        self.engine.enable_five_routes()
        self.bridge.unlocks=UnlockTracker(self.engine.catalog)
        b=self.board
        b.roles={(663,324):"斯溫",(901,327):"納瑟斯",(1263,353):"卡桑帝",(1141,361):"維爾戈",
                 (966,425):"約瑞科",(1098,542):"馬爾札哈",(564,551):"賽特",(1223,582):"希格斯"}
        b.known={402:"蒙多醫生",649:"歐拉夫",772:"歐拉夫"}
        plan=self.bridge.choose_board_plan(
            b,self.frame,9,[],board_positions=list(b.roles),
            bench_positions=[(x,690) for x in b.known],has_open_space=True,
            stage="5-6",hp=57,gold=70,allow_equip=False)
        self.assertEqual(plan[0],"BENCH")
        self.assertEqual(b.known[plan[1][0]],"歐拉夫",self.engine.five.summary)
        self.assertFalse(self.bridge.unlocks.allowed("凱爾"))

    def test_deploy_does_not_depend_on_stale_board_population_prompt(self):
        """An offline planner without a live HUD can rely on its supplied roster."""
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

    def test_live_missed_field_bar_cannot_authorize_a_deploy(self):
        a,b = self.names(1)[:2]
        self.board.roles = {(607,441):a}
        self.board.known = {408:b}
        action = self.plan(2,False)
        self.assertFalse(action and action[0]=="BENCH")
        self.assertEqual(self.plan(2,True)[0],"BENCH")

    def test_two_anvils_force_clearance_before_buying_non_merge(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:6])}
        self.board.anvil_slots = {0,6}
        bars = [(408+121*i,690) for i in (1,2,3,4,5,7,8)]
        self.assertEqual(self.board.pressure_inspection(bars,"5-3",[]),bars[0])
        self.board.known = {x:n for (x,_),n in zip(bars,names[6:9])}
        decision = self.economy([self.names(4)[0]],bench=bars)
        self.assertIn("推演席位=7/7 判滿=True",self.bridge.economy_trace)
        self.assertEqual(decision.act_code,"SELL")
        self.assertIn(decision.sell_target[2],names[6:9])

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

    def test_late_verified_equipped_transition_can_yield_to_kayle(self):
        from tft_unit_memory import Evidence
        from tft_unlocks import UnlockTracker
        self.addCleanup(setattr,self.engine,"five",self.engine.five)
        self.addCleanup(setattr,self.bridge,"unlocks",getattr(self.bridge,"unlocks",None))
        self.engine.enable_five_routes()
        self.bridge.unlocks=UnlockTracker(self.engine.catalog)
        b=self.board
        for i,n in enumerate(("約瑞科","歐拉夫","吶兒","莉莉亞","古拉格斯","艾克","塔里克","逆命")):
            p=(607+119*(i%4),435 if i<4 else 562)
            b._restore_unit(p,True,Evidence(n,2,"badge",gear=("日炎斗篷","好戰者鎧甲"),gear_source="verified"))
        def choose(source):
            b._restore_unit((408,690),False,Evidence("凱爾",2,source))
            return self.bridge.choose_board_plan(
                b,self.frame,8,[],board_positions=list(b.roles),bench_positions=[(408,690)],
                has_open_space=False,stage="5-1",hp=69,gold=20,allow_equip=False)
        unknown=choose("unknown")
        self.assertTrue(not unknown or unknown[0]!="SWAP")
        plan=choose("badge")
        self.assertEqual(plan[0],"SWAP")
        self.assertEqual(plan[3][2],"凱爾")
        self.assertNotIn(plan[3][3],self.engine.five.primary["core"])
        self.assertEqual(b.memory.lookup(plan[3][0],True,plan[3][3]).completed,2)
        self.assertFalse(self.engine.five.ready)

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

    def test_short_clock_can_buy_but_cannot_refresh_away_a_merge(self):
        from tft_unit_memory import Evidence
        name = "卡桑帝"
        self.board.roles = {(607,441):name}
        self.board.known = {408:name}
        self.board.memory.put((607,441),True,Evidence(name,1,"badge"))
        self.board.memory.put((408,690),False,Evidence(name,1,"badge"))
        result = self.bridge.decide_economy(
            self.board,None,[name,None,None,None,None],23,10,[],stage="6-1",hp=43,
            board_positions=list(self.board.roles),bench_positions=[(408,690)],
            board_full_ui=True,allow_reroll=False)
        self.assertIn("刷新=倒數不足以刷後買入",self.bridge.economy_trace)
        self.assertIn("卡桑帝=合星",self.bridge.economy_trace)
        self.assertEqual(result.act_code,"SHOP_1",self.bridge.economy_trace)

    def test_overflow_blocks_xp_before_scoring_and_recovers(self):
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(self.names(1)[:6])}
        self.board.known = {408:self.names(2)[0]}
        shop = [self.names(3)[0]]
        self.assertNotEqual(self.economy(shop, gold=39, level=5).act_code, "F_LEVEL")
        self.assertIn("升等可用=False", self.bridge.economy_trace)
        self.assertIn("刷新=上場數超過等級", self.bridge.economy_trace)
        self.assertIn("衝突=True", self.bridge.economy_trace)
        self.economy(shop, gold=39, level=6)
        self.assertIn("升等可用=True", self.bridge.economy_trace)

    def test_pinata_frees_xp_without_confusing_a_carousel_extra_or_open_tile(self):
        b = self.board
        field = [(550+115*i,440) for i in range(8)]
        b.roles = dict(zip(field,["姬亞娜","葛雷夫","伊芙琳","古拉格斯","賽特","安妮"]))
        b.known = {408:"凱能"}
        def decide(bars):
            return self.bridge.decide_economy(
                b,None,["柔依"],138,6,[],stage="4-6",hp=76,board_full_ui=True,
                board_positions=bars,bench_positions=[(408,690)])
        decide(field[:7])
        self.assertIn("衝突=True",self.bridge.economy_trace)
        b.pinata = True
        d = decide(field[:7])
        self.assertIn("升等可用=True",self.bridge.economy_trace)
        self.assertIn("刷新=開放",self.bridge.economy_trace)
        self.assertIn("已辨人口=6 皮納塔扣除=1",self.bridge.economy_trace)
        self.assertEqual(d.act_code,"F_LEVEL",self.bridge.economy_trace)
        decide(field)
        self.assertIn("衝突=True",self.bridge.economy_trace)
        self.assertIn("刷新=上場數超過等級",self.bridge.economy_trace)
        for gap in (True,False):
            move = self.bridge.choose_board_plan(
                b,self.frame,7,[],board_positions=field[:7],bench_positions=[(408,690)],
                has_open_space=gap,stage="5-5",hp=32,gold=213,allow_equip=False)
            if gap:
                self.assertEqual((move[0],move[3]),("BENCH",7))
            else:
                self.assertTrue(not move or move[0] != "BENCH")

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

    def test_orb_does_not_force_sale_of_pair_gear_core_or_fresh_purchase(self):
        names = self.names(1)
        self.board.roles = {(607+i*115,441):n for i,n in enumerate(names[:6])}
        bars = [(408+121*i,690) for i in range(9)]
        self.board.known = {408:names[0],529:names[6],650:names[7],771:names[8]}
        self.board.held[names[6]] = ("component",)
        self.bridge.just_bought_this_stage.add(names[7])
        def route(name):
            return (1., True) if name == names[8] else (0., False)
        with patch.object(self.engine, "unit_route_weight", side_effect=route):
            self.assertIsNone(self.economy([names[10]],bench=bars,blocked_orb=True).sell_target)
            self.board.known[892] = names[9]
            result = self.economy([names[10]],bench=bars,blocked_orb=True)
            self.assertEqual(result.sell_target[2], names[9])

    def test_solo_leveling_constrains_simulation_until_two_seven(self):
        self.board.solo_start = "2-1"
        self.board.roles = {(620,441):self.names(1)[0]}
        self.board.known = {408:self.names(1)[1],529:self.names(1)[2]}
        self.bridge.last_level = 4
        def review(stage):
            return self.bridge.decide_economy(
                self.board,None,[self.names(1)[3]],40,4,[],stage=stage,hp=85,
                board_positions=list(self.board.roles),board_full_ui=True,
                bench_positions=[(408,690),(529,690)])
        with patch.object(self.engine,"_simulate_best_board_fill",
                          wraps=self.engine._simulate_best_board_fill) as fill:
            for stage in ("2-1","2-3","2-6"):
                self.assertNotEqual(review(stage).act_code,"F_LEVEL")
                self.assertIn("單人限制=True",self.bridge.economy_trace)
                self.assertTrue(fill.called)
                self.assertEqual({c.args[2] for c in fill.call_args_list},{1})
                self.assertEqual(self.bridge.last_level,4)
                fill.reset_mock()
            review("2-7")
            self.assertIn("升等可用=True",self.bridge.economy_trace)
            self.assertEqual(fill.call_args_list[0].args[2],4)

    def test_low_health_full_bench_uses_funded_upgrade_before_sale(self):
        bars = [(408+121*i,690) for i in range(9)]
        self.board.roles = {(500+i*115,441):n for i,n in enumerate(self.names(4)[:7])}
        self.board.known = {408:self.names(1)[0],529:self.names(1)[1]}
        self.bridge.last_level = 7
        self.bridge.live_xp = self.bridge.catalog.xp_needed(7)-44
        def plan(seconds=None, blocked=False):
            return self.bridge.decide_economy(
                self.board,None,[self.names(1)[3]],93,7,[],stage="5-1",hp=10,
                board_positions=list(self.board.roles),board_full_ui=True,bench_positions=bars,
                prep_seconds=seconds,blocked_orb=blocked)
        with patch.object(self.engine,"unit_route_weight",return_value=(0.,False)):
            result = plan()
            self.assertEqual(result.act_code,"F_LEVEL",self.bridge.economy_trace)
            self.assertEqual(result.level_clicks,11)
            self.assertNotEqual(plan(19).act_code,"F_LEVEL")
            self.assertEqual(plan(24).act_code,"F_LEVEL")
            self.assertNotEqual(plan(6).act_code,"F_LEVEL")
            self.assertEqual(plan(blocked=True).act_code,"SELL")

    def test_clear_one_reserve_before_multi_burst_xp_without_chain_selling(self):
        bars = [(408+121*i,690) for i in range(9)]
        self.board.roles = {(500+i*115,441):n for i,n in enumerate(self.names(4)[:7])}
        self.board.known = {408:self.names(1)[0],529:self.names(1)[1]}
        self.bridge.last_level = 7
        self.bridge.live_xp = 0
        with patch.object(self.engine, "unit_route_weight", return_value=(0.,False)):
            result = self.economy([self.names(1)[3]],gold=98,level=7,bench=bars)
            self.assertIn("F_LEVEL=", self.engine.economy_trace)
            self.assertEqual(result.act_code, "SELL", self.engine.economy_trace)
            failed = self.economy([self.names(1)[3]],gold=98,level=7,bench=bars,used=["SELL","SELL_UNCONFIRMED"])
            self.assertIsNone(failed.sell_target)
            self.assertIn("前次空位未確認",self.bridge.economy_trace)
            ready = self.economy([self.names(1)[3]],gold=98,level=7,bench=bars[:-1],used=["SELL"])
            self.assertIsNone(ready.sell_target)
            self.assertIn("已騰位",self.bridge.economy_trace)

    def test_stage_3_5_full_bench_with_pair_and_two_star_reserve(self):
        # 3-5 second decision. Reconstruct the visible state and legal actions.
        def unit(name, star=1, gear=()):
            return UnitState(name, star, len(gear), item_names=gear, star_source="badge")
        state = GameState(
            stage="3-5", hp=91, gold=81, level=6, xp=max(0,self.engine.catalog.xp_needed(6)-32),
            board=(unit("古拉格斯",gear=("海妖之怒","離子星火","石像鬼磐核")),
                   unit("歐拉夫",gear=("均等法衣",)),unit("卡桑帝"),unit("卡特蓮娜"),
                   unit("馬爾札哈"),unit("睿娜妲．格萊斯克")),
            bench=(unit("古拉格斯"),unit("賈克斯"),unit(None),unit(None),unit("尤娜拉",2))
                  + (unit(None),)*4,
            shop=("法洛士","卡特蓮娜","姍娜","莉莉亞","阿姆姆"))
        result = self.decide(state, [A_LEVEL,A_REROLL,A_SELL_BENCH,A_SELL_BENCH+1])
        self.assertNotEqual(result.act_code, "SELL")
        self.assertIn("保留賈克斯",self.engine.economy_trace)
        bars = [(408+121*i,690) for i in range(9)]
        self.board.roles = {(500+i*115,441):u.name for i,u in enumerate(state.board)}
        self.board.known = {408:"古拉格斯",529:"賈克斯"}
        self.board.panel_star = ("尤娜拉",2)
        self.board.remember_panel(bars[4],"尤娜拉")
        self.assertEqual(self.board.pressure_inspection(bars,"3-5",["FULL_INSPECT"]),bars[2])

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
