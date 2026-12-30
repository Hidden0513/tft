"""Offline regression cases for S19 lineup transitions and real unlock evidence."""
import unittest

from tft_equipment_learning import competitive_gear
from tft_evaluator import GameState, UnitState as U
from tft_ppo_env import Shared, A_SELL_BENCH, A_BUY, A_END
from tft_route_learning import profiles, unlock_support
from tft_tactical_env import TacticalEnv
from tft_think_engine import ThinkEngine


class FormationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared=Shared()

    def setUp(self):
        self.e=e=TacticalEnv(self.shared,128,hide_guide=True)
        self.engine=e.engine=ThinkEngine(e.cat,autonomous=True)
        self.engine.power_search=True
        self.engine.enable_five_routes()
        self.engine.shop_tracker=e.unlocks
        self.c=self.engine.five

    def test_checkout_only_normalizes_line_endings(self):
        from tft_route_learning import book_digest
        self.assertEqual(book_digest(b"a\r\nb"),book_digest(b"a\nb"))
        self.assertNotEqual(book_digest(b"a\nb"),book_digest(b"a\nc"))

    def test_each_line_can_buy_and_deploy_the_final_flex(self):
        from dataclasses import replace
        from tft_sim_trainer import objective_combat_power
        from tft_ppo_env import N_ACTIONS
        import numpy as np
        mask=np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_BUY,A_END]]=True
        for route in self.c.routes:
            with self.subTest(route=route["name"]):
                self.c.reset()
                lv=route["target"]
                target=route["lineups"][str(lv)]
                flex=max((n for n in target if n not in route["core"] and n!=route["tank"]),
                         key=lambda n:self.e.cat.get(n).cost)
                board=tuple(U(n,2) if n!=flex else U("柔依") for n in target)
                s=GameState(lv,65,stage="4-3" if lv>=8 else "2-6",hp=65,
                            board=board,shop=(flex,None,None,None,None))
                rec,_=self.engine.deliberate_economy(s,(),mask)
                self.assertEqual(self.c.primary["name"],route["name"])
                self.assertEqual(self.c.lineup_gaps,{flex})
                self.assertEqual(rec.ppo_action,A_BUY)
                owned=replace(s,shop=(),bench=(U(flex),),gold=rec.expected_gold)
                self.engine.update_comp_routes(owned)
                field,reserve=self.engine._simulate_best_board_fill(board,owned.bench,lv)
                self.assertCountEqual([u.name for u in field],target)
                self.assertEqual(reserve,(U("柔依"),))
                self.assertGreaterEqual(objective_combat_power(field,self.e.cat),
                                        objective_combat_power(board,self.e.cat))

    def test_kda_base_completion_keeps_level_seven_goal_and_equipment(self):
        from dataclasses import replace
        holder=U("莉莉亞",2,1,item_names=("最後耳語",),star_source="panel",gear_source="verified")
        incoming=U("凱能",2,star_source="badge")
        board=(U("伊芙琳"),U("葛雷夫",1,2),holder,U("艾克",1,1),
               U("姬亞娜",2),U("古拉格斯"),U("卡桑帝"))
        s=GameState(7,18,stage="3-3",hp=90,board=board,bench=(incoming,))
        self.engine.update_comp_routes(s)
        self.assertEqual(self.c.lineup_gaps,{"雷歐娜"})
        field,reserve=self.engine._simulate_best_board_fill(board,s.bench,7)
        self.assertEqual(reserve,(holder,))
        self.assertEqual(reserve[0].item_names,("最後耳語",))
        self.assertIn(("TrueDamage",3),self.engine.active_tiers(field))
        self.assertNotIn(("KDA",3),self.engine.active_tiers(field))
        self.assertGreaterEqual(self.engine.tier_coverage(field),self.engine.tier_coverage(board))
        self.assertFalse(self.engine.safe_lineup_trade(board,field,-2.))
        self.assertIsNone(self.engine.equipped_swap_floor(replace(incoming,star_source="unknown"),holder,live=True))
        self.engine.update_comp_routes(replace(s,hp=20))
        self.assertIsNone(self.engine.equipped_swap_floor(incoming,holder,live=True))

    def test_pair_planner_requires_a_real_second_activation(self):
        from tft_sim_trainer import objective_combat_power
        from dataclasses import replace
        board=tuple(U(n,2) for n in ("凱爾","約瑞科","歐拉夫","洛克","希格斯","斯溫"))+(U("柔依"),U("卡特蓮娜"))
        bench=(U("巴德",2),U("加里歐",2))
        state=GameState(8,55,board=board,bench=bench,stage="4-2",hp=80)
        self.engine.update_comp_routes(state)
        pairs=self.engine.lineup_pair_scores
        self.assertTrue(pairs(board,bench))
        self.assertFalse(pairs(board,bench,live=True))
        self.assertFalse(pairs(board,(bench[0],bench[0])))
        self.assertFalse(pairs(board[:-1]+(replace(board[-1],items=2),),bench))
        mid,reserves=self.engine._simulate_best_board_fill(board,bench,8,plan_pair=True)
        self.assertGreaterEqual(objective_combat_power(mid,self.e.cat),objective_combat_power(board,self.e.cat))
        self.engine.update_comp_routes(replace(state,board=mid,bench=reserves))
        end,_=self.engine._simulate_best_board_fill(mid,reserves,8)
        self.assertTrue(self.c.lineup_goals[0].issubset(u.name for u in end))
        self.assertGreater(self.engine.tier_coverage(end),self.engine.tier_coverage(board))

    def test_last_flex_can_replace_a_fourth_copy_but_not_a_pair(self):
        from dataclasses import replace
        from tft_ppo_env import N_ACTIONS
        import numpy as np
        mask=np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_BUY,A_END,A_SELL_BENCH]]=True
        board=tuple(U(n,2) for n in ("凱爾","巴德","斯溫","加里歐","賈克斯","阿璃","銳兒","雷歐娜"))
        bench=tuple(U(n) for n in ("加里歐","希格斯","歐拉夫","約瑞科","吶兒","賽特","尤娜拉","尤娜拉"))
        s=GameState(8,58,board=board,bench=bench,shop=("洛克",),stage="4-6",hp=75)
        def action(state,blocked=False):
            return self.engine.deliberate_economy(state,["SWAP","SWAP"],mask,blocked_orb=blocked)[0].ppo_action
        self.assertEqual(action(s),A_SELL_BENCH)
        self.assertEqual(action(replace(s,bench=bench[1:])),A_BUY)
        self.assertNotEqual(action(s,True),A_SELL_BENCH)
        self.assertNotEqual(action(replace(s,bench=bench[:-1]+(U("加里歐"),))),A_SELL_BENCH)
        self.assertNotEqual(action(replace(s,bench=(U("加里歐",star_source="unknown"),)+bench[1:])),A_SELL_BENCH)

    def test_graves_pyke_budget_requires_a_nearby_lineup_and_real_lock(self):
        from dataclasses import replace
        route=self.c.routes[1]
        board=tuple(U(n,2) for n in route["lineups"]["8"] if n!="派克")+(U("柔依"),)
        state=GameState(8,70,stage="4-6",board=board,hp=70)
        self.engine.update_comp_routes(state)
        self.assertEqual(self.c.lineup_gaps,{"派克"})
        self.assertEqual(self.c.close_to_unlock(state),85)
        self.assertFalse(self.c.close_to_unlock(replace(state,hp=30)))
        self.assertFalse(self.c.close_to_unlock(replace(state,shop=("派克",))))
        self.e.unlocks.opened.add("Pyke")
        self.assertFalse(self.c.close_to_unlock(state))

    def test_pyke_funded_graves_pair_can_defer_xp_but_not_a_missing_core(self):
        from dataclasses import replace
        field=tuple(U(n) for n in ("葛雷夫","札克","蓋倫","安妮","卡桑帝","梅爾","阿姆姆","納瑟斯"))
        s=GameState(8,63,board=field,bench=(U("塔里克",2),),stage="5-2",hp=78)
        self.engine.update_comp_routes(s)
        self.assertEqual(self.c.primary["name"],"葛汎")
        self.assertGreater(len(self.c.lineup_gaps),3)
        self.assertEqual(self.c.close_to_unlock(s),85)
        self.assertFalse(self.c.can_roll(s,85,()))
        self.assertFalse(self.c.xp_allowed(s,15))
        for other in (replace(s,stage="4-2"),replace(s,gold=49),
                      replace(s,hp=45),replace(s,shop=("汎",)),replace(s,shop=("派克",))):
            self.assertEqual(self.c.close_to_unlock(other),0)
        self.assertEqual(self.c.close_to_unlock(replace(s,gold=84,hp=52)),85)
        self.assertNotIn("Pyke",self.e.unlocks.opened)
        self.e.unlocks.event("end",8,gold=85)
        self.assertEqual(self.c.close_to_unlock(s),0)

    def test_smeech_swap_counts_distinct_non_unique_traits_not_tiers(self):
        from dataclasses import replace
        board=tuple(U(n,2) for n in ("納瑟斯","悠咪","卡特蓮娜","燼","維爾戈",
                                      "卡桑帝","瑟雷西","奈德麗","梅爾","布郎姆"))
        reserve=U("安妮",2)
        s=GameState(10,22,stage="6-3",board=board,bench=(reserve,),hp=84)
        self.engine.update_comp_routes(s)
        self.assertEqual(self.c.primary["name"],"古典")
        self.assertEqual(self.c.smeech_count(board),8)
        self.assertEqual(self.c.smeech_count((*board,board[1])),8)
        self.assertFalse(self.c.smeech_finish(board,board))
        field=(reserve,)+board[1:]
        self.assertTrue(self.c.smeech_finish(board,field))
        score=self.engine.transition_score
        self.assertGreater(score(board,field,"安妮","納瑟斯",-1.,False),0.)
        self.assertIsNone(score(board,field,"安妮","納瑟斯",-10.,False))
        self.assertIsNone(score(field,board,"納瑟斯","安妮",1.,False))
        self.assertFalse(self.e.unlocks.allowed("斯米奇"))
        self.engine.update_comp_routes(replace(s,hp=20))
        self.assertFalse(self.c.smeech_finish(board,field))
        self.e.unlocks.board(field,10)
        self.engine.update_comp_routes(s)
        self.assertTrue(self.e.unlocks.allowed("斯米奇"))
        self.assertEqual(self.c.smeech_goal,0)

    def test_gear_priority_only_breaks_close_calls_on_a_proven_line(self):
        from dataclasses import replace
        s=GameState(8,56,stage="4-5",hp=80,board=tuple(U(n,2) for n in
                    ("燼","瑟雷西","弗拉迪米爾","梅爾","卡桑帝","納瑟斯","菲艾","安妮")))
        self.engine.update_comp_routes(s)
        self.assertIn("梅爾",self.c.gear_targets)
        items=["精進之矛","精進之矛"]
        self.assertEqual(competitive_gear(self.c,[("梅爾",9.),("菲艾",10.)],items),[0])
        self.assertEqual(competitive_gear(self.c,[("梅爾",6.),("菲艾",10.)],items),[1])
        self.assertEqual(competitive_gear(self.c,[("梅爾",9.),("菲艾",10.)],["日炎斗篷"]*2),[0,1])
        self.engine.update_comp_routes(replace(s,hp=22))
        self.assertFalse(self.c.gear_targets)
        self.assertEqual(competitive_gear(self.c,[("梅爾",9.),("菲艾",10.)],items),[0,1])

    def test_early_hold_is_distinct_and_recomputed_after_a_pivot(self):
        from dataclasses import replace
        board=tuple(U(n,2) for n in ("凱爾","約瑞科","洛克","斯溫","柔依","安妮","塔里克"))
        s=GameState(7,54,board=board,stage="3-7",hp=76)
        self.engine.update_comp_routes(s)
        self.assertIn("巴德",self.c.early_holds)
        self.assertNotIn("斯溫",self.c.early_holds)
        self.assertEqual(self.c.reserve_role("巴德",7),"預留羈絆搭檔")
        self.engine.update_comp_routes(replace(s,level=8,board=tuple(U(n,2)
            for n in self.c.routes[2]["lineups"]["8"])))
        self.assertEqual(self.c.primary["name"],"古典")
        self.assertNotIn("巴德",self.c.early_holds)

    def test_graves_preserves_space_for_a_visible_third_core_after_two_swaps(self):
        from dataclasses import replace
        from tft_ppo_env import N_ACTIONS
        import numpy as np
        board=(U("布郎姆",2,3),U("塔里克",2,2),U("札克",2),U("奈德麗",1,3),U("安妮",2,1),
               U("逆命"),U("銳兒"),U("葛雷夫",2,3),U("派克"),U("菲艾"))
        bench=(U("古拉格斯"),U("姬亞娜",2),U("古拉格斯"),U("賽特",2),
               U("悠咪",1,1),U("伊羅旖",2),U("約瑞科"),U("凱莎",2))
        s=GameState(10,64,stage="6-4",hp=41,shop=("汎",),board=board,bench=bench)
        mask=np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_BUY,A_END,A_SELL_BENCH]]=True
        def plan(state):
            return self.engine.deliberate_economy(state,["SWAP","SWAP"],mask)[0]
        self.assertEqual(plan(s).ppo_action,A_SELL_BENCH)
        self.assertEqual(plan(replace(s,bench=bench[1:])).ppo_action,A_BUY)
        uncertain=(replace(bench[0],star_source="unknown"),)+bench[1:]
        self.assertNotEqual(plan(replace(s,bench=uncertain)).ppo_action,A_SELL_BENCH)
        self.assertNotEqual(plan(replace(s,shop=(None,))).ppo_action,A_SELL_BENCH)
        # With nine occupied slots the spare pair is still preferable to
        # sacrificing Gnar, the only copy of a listed trait partner.
        full=replace(s,bench=bench+(U("吶兒"),))
        mask[A_BUY]=False
        mask[A_SELL_BENCH+8]=True
        self.assertEqual(plan(replace(full,hp=70)).ppo_action,A_SELL_BENCH)
        self.assertEqual(plan(full).ppo_action,A_SELL_BENCH+8)

    def test_classical_ninth_member_needs_a_real_extra_trait_first(self):
        from dataclasses import replace
        route=self.c.routes[2]
        base=tuple(U(n,2) for n in route["lineups"]["8"])
        tracker=self.e.unlocks
        tracker.board(base,9)
        self.assertEqual(tracker.progress["Smeech"][1],8)
        self.assertFalse(tracker.allowed("斯米奇"))
        s=GameState(9,62,stage="5-2",hp=65,board=base,bench=(U("姍娜"),))
        self.engine.update_comp_routes(s)
        field,reserve=self.engine._simulate_best_board_fill(base,s.bench,9)
        self.assertFalse(reserve)
        self.assertIn(("Hitmaker",2),self.engine.active_tiers(field))
        self.assertFalse(tracker.allowed("斯米奇"))
        tracker.board(field,9)
        self.assertTrue(tracker.allowed("斯米奇"))
        owned=replace(s,board=field,bench=(U("斯米奇",2),))
        self.engine.update_comp_routes(owned)
        end,_=self.engine._simulate_best_board_fill(field,owned.bench,9)
        self.assertCountEqual([u.name for u in end],route["lineups"]["9"])

    def test_five_transitions_each_missing_core(self):
        self.assertEqual(set(profiles()),{r["name"] for r in self.c.routes})
        for r in self.c.routes:
            for missing in r["core"]:
                with self.subTest(route=r["name"],missing=missing):
                    self.c.reset()
                    lv=r["target"]
                    b=tuple(U(m,2) if m!=missing else U("柔依") for m in r["lineups"][str(lv)])
                    # Controlled endgame: a visible third copy, no other offers.
                    # The policy can buy it or pass. Apply the real merge before swapping.
                    e=self.e
                    e.reset(128)
                    self.engine.shop_tracker=e.unlocks
                    e.level,e.gold,e.board,e.bench=lv,50,b,(U(missing),U(missing))
                    e.shop=(missing,None,None,None,None)
                    before=GameState(lv,50,board=b,bench=e.bench,shop=e.shop,stage="4-2",hp=70)
                    self.engine.update_comp_routes(before)
                    mask=e.mask()
                    self.assertTrue(mask[A_BUY] and mask[A_END])
                    mask[:]=False
                    mask[[A_BUY,A_END]]=True
                    rec,_=self.engine.deliberate_economy(before,(),mask)
                    self.assertEqual(rec.ppo_action,A_BUY)
                    e.step(rec.ppo_action)
                    self.assertLess(e.gold,50)
                    self.assertEqual([(u.name,u.star) for u in e.bench],[(missing,2)])
                    state=GameState(lv,e.gold,board=e.board,bench=e.bench,stage="4-2",hp=70)
                    self.engine.update_comp_routes(state)
                    self.assertTrue(self.c.learning)
                    self.assertEqual(self.c.primary["name"],r["name"])
                    fill,bench=self.engine._simulate_best_board_fill(b,state.bench,lv,allow_swap=True)
                    self.assertTrue(set(r["core"])<={u.name for u in fill})
                    self.assertCountEqual(b+state.bench,fill+bench)

    def test_unique_and_stars_need_legal_board(self):
        for key,lv,units in [
            ("Evelynn",3,[U("姬亞娜"),U("古拉格斯"),U("莉莉亞")]),
            ("Kayle",7,[U(n) for n in ("歐拉夫","吶兒","希格斯","巴德")]),
            ("Zac",7,[U(n) for n in ("塔里克","歐拉夫","古拉格斯","葛雷夫","約瑞科")]),
            ("Vayne",7,[U("歐拉夫",2),U("吶兒",2),U("斯溫")])]:
            with self.subTest(key=key):
                self.e.reset(128)
                tracker=self.e.unlocks
                tracker.board(units[:-1]+[units[0]],lv)
                self.assertNotIn(key,tracker.opened)
                if lv==7:
                    tracker.board(units,lv-1)
                    self.assertNotIn(key,tracker.opened)
                tracker.board(units,lv)
                self.assertIn(key,tracker.opened)

    def test_adaptive_requires_two_different_affordable_anchors(self):
        e=self.engine
        for gold,shop,active in [(0,"古拉格斯",False),(50,"姬亞娜",False),(50,"古拉格斯",True)]:
            state=GameState(6,gold,board=(U("姬亞娜",2),),shop=(shop,None,None,None,None),
                            stage="3-2",hp=70)
            e.update_comp_routes(state)
            self.assertEqual(self.c.learning,active)
            self.assertTrue(self.c.gear_impact)
        self.c.formation_mode="gear"
        e.update_comp_routes(state)
        self.assertFalse(self.c.learning or self.c.bonus or self.c.missing)
        self.assertTrue(self.c.gear_impact)

    def test_support_does_not_unlock(self):
        t=self.e.unlocks
        route=self.c.routes[1]
        owned={"塔里克","歐拉夫","古拉格斯","葛雷夫"}
        missing,helpers=unlock_support(route,t,owned,owned)
        self.assertIn("札克",missing)
        self.assertGreater(helpers["約瑞科"],0)
        self.assertFalse(t.allowed("札克"))
        self.assertTrue(helpers["札克"]==0)

    def test_pyke_cash_only_near_unlock_and_healthy(self):
        t=self.e.unlocks
        self.c.missing=["派克"]
        self.assertEqual(self.c.budget(GameState(8,70,hp=65),20),85)
        self.assertEqual(self.c.budget(GameState(8,70,hp=40),20),20)
        t.event("a",7,gold=84)
        self.assertFalse(t.allowed("派克"))
        t.event("b",7,gold=85)
        self.assertTrue(t.allowed("派克"))

    def test_classical_seconds_are_not_replayed(self):
        t=self.e.unlocks
        for i in range(11):
            t.event(i,8,captivated_seconds=25)
            t.event(i,8,captivated_seconds=25)
            self.assertEqual(t.allowed("瑟雷西"),i==10)

    def test_actual_front_and_vest(self):
        e=self.e
        e.level=8
        e.board=(U("歐羅拉"),U("古拉格斯"),U("巴德"))
        self.c.learning=True
        self.c.primary=self.c.routes[-1]
        self.c.missing=["亞歷斯塔","弗拉迪米爾"]
        e._auto_fill()
        self.assertFalse(any(u.component for u in e.board))
        e.augment_inventory=["鎖子甲"]
        e._auto_fill()
        self.assertFalse(e.augment_inventory)
        self.assertEqual(sum(u.component=="鎖子甲" for u in e.board),1)
        self.assertFalse(e.unlocks.allowed("亞歷斯塔"))
        fighters,_,_,_=e.event_sim.forecast(e.board,8,True)
        e.event_sim.apply(e.unlocks,"fight",8,fighters,pvp=True,won=True,gold=20)
        self.assertTrue(e.unlocks.allowed("亞歷斯塔"))
        self.assertTrue(e.unlocks.allowed("弗拉迪米爾"))
        e.augment_inventory=["暴風之劍"]
        e._auto_fill()
        self.assertEqual(sum(u.items for u in e.board),1)
        self.assertEqual(sum(len(u.item_names) for u in e.board),1)
        self.assertFalse(e.augment_inventory)

    def test_component_returns_on_sale(self):
        e=self.e
        e.bench=(U("歐羅拉",items=1,component="鎖子甲"),)
        e.step(A_SELL_BENCH)
        self.assertEqual(e.augment_inventory,["鎖子甲"])

    def test_live_power_requires_verified_star(self):
        from tft_equipment_learning import live_gear_options
        from tft_board import BoardPlan
        from tft_unit_memory import Evidence
        self.c.primary=self.c.routes[0]
        self.c.learning=True
        self.c.gear_impact=True
        plan=BoardPlan(0)
        self.c.bind(plan)
        p=(710,415)
        plan._restore_unit(p,True,Evidence("姬亞娜",2,"badge"))
        options=[(("EQUIP",(2,4),(710,463),(1,1,2,n)),"姬亞娜")
                 for n in ("死神之刃","死亡之帽","竊賊手套")]
        keep=live_gear_options(plan,options)
        self.assertTrue(0<len(keep)<len(options))
        unknown=(("EQUIP",(2,4),(850,463),(1,1,2,"死亡之帽")),"柔依")
        self.assertEqual(live_gear_options(plan,[unknown,*options]),keep)
        plan.memory.put(p,True,Evidence("姬亞娜",1,"unknown"))
        self.assertIs(live_gear_options(plan,options),options)

    def test_single_locked_carry_can_use_existing_reserves(self):
        c=self.c
        c.tracker=self.e.unlocks
        c.primary=next(r for r in c.routes if r["name"]=="迅捷凱爾")
        field=tuple(U(n,2) for n in ("約瑞科","維爾戈","希格斯","安妮","艾克","柔依","雷歐娜","莉莉亞"))
        state=GameState(8,40,board=field,bench=(U("婕莉"),),stage="4-2",hp=60)
        c.rank(state,())
        self.assertTrue(c.learning)
        self.assertIn("婕莉",c.unlock_finishers)
        self.assertNotIn("Kayle",c.tracker.opened)

    def test_access_cost_requires_distinct_helper_and_free_population(self):
        from dataclasses import replace
        c=self.c
        c.tracker=self.e.unlocks
        route=next(r for r in c.routes if r["name"]=="迅捷凱爾")
        board=tuple(U(n) for n in ("歐拉夫","吶兒","希格斯"))
        state=GameState(7,20,board=board,bench=(U("巴德"),),stage="4-1",hp=60)
        possible=c._access_cost(state,route,set())
        duplicate=c._access_cost(replace(state,bench=(U("歐拉夫"),)),route,set())
        full=c._access_cost(replace(state,board=board+(U(None),)*4),route,set())
        self.assertLess(possible,duplicate)
        self.assertEqual(full,duplicate)
        self.assertNotIn("Kayle",c.tracker.opened)

    def test_graves_dual_gate_needs_two_real_slots_and_actual_offers(self):
        from collections import Counter
        from dataclasses import replace
        from random import Random
        from tft_evaluator import simulate_add_unit
        from tft_ppo_env import N_ACTIONS,A_REROLL
        import numpy as np
        field=tuple(U(n,2) for n in ("葛雷夫","塔里克","古拉格斯","歐拉夫","吶兒"))
        s=GameState(7,65,board=field,bench=(U("約瑞科",2),U("凱莎",2)),stage="4-2",hp=75)
        self.engine.update_comp_routes(s)
        self.assertTrue(self.c.dual_access(s))
        self.assertFalse(self.c.dual_access(replace(s,board=field+(U("莉莉亞"),))))
        self.assertFalse(self.c.dual_access(replace(s,bench=(U("約瑞科",2),U("約瑞科",2)))))
        self.assertEqual(self.c.primary["name"],"葛汎")
        field,bench=self.engine._simulate_best_board_fill(s.board,s.bench,7)
        tracker=self.e.unlocks
        self.assertFalse(tracker.opened)
        self.assertTrue({"Vayne","Zac"}<=tracker.board(field,7))
        rng=Random(25)
        # The simulated shop reserves just one slot per new unlock. Restrict
        # these probes to that slot, a reroll and ending the round.
        while tracker.pending:
            owned=Counter()
            for u in field+bench:
                owned[u.name]+=3**(u.star-1)
            shop=tracker.shop(7,owned,rng)
            if shop[-1] not in ("汎","札克"):
                continue
            s=replace(s,board=field,bench=bench,shop=shop)
            mask=np.zeros(N_ACTIONS,dtype=bool)
            mask[[A_END,A_REROLL,A_BUY+4]]=True
            rec,_=self.engine.deliberate_economy(s,(),mask)
            self.assertEqual(rec.ppo_action,A_BUY+4)
            field,bench,_=simulate_add_unit(field,bench,U(shop[-1]),s.max_bench)
            s=replace(s,board=field,bench=bench,gold=rec.expected_gold)
            self.engine.update_comp_routes(s)
            field,bench=self.engine._simulate_best_board_fill(field,bench,7)
        self.assertTrue({"葛雷夫","汎","札克"}<={u.name for u in field})

    def test_unlock_then_buy_and_deploy_visible_carry(self):
        import numpy as np
        from dataclasses import replace
        from tft_ppo_env import N_ACTIONS,A_REROLL
        from tft_unlocks import UnlockTracker
        from tft_evaluator import simulate_add_unit
        for route,names,helper,carry,key in (
                ("葛汎","葛雷夫 札克 歐拉夫 吶兒 伊莉絲 柔依 塔里克 莉莉亞","斯溫","汎","Vayne"),
                ("迅捷凱爾","約瑞科 歐拉夫 吶兒 艾克 伊莉絲 柔依 塔里克 莉莉亞","婕莉","凱爾","Kayle")):
            with self.subTest(route=route):
                self.c.reset()
                tracker=self.engine.shop_tracker=UnlockTracker(self.e.cat)
                b=tuple(U(n,2 if j<4 else 1) for j,n in enumerate(names.split()))
                s=GameState(8,55,stage="5-2",board=b,bench=(U(helper,2),),hp=68)
                self.engine.update_comp_routes(s)
                self.assertEqual(self.c.primary["name"],route)
                field,bench=self.engine._simulate_best_board_fill(b,s.bench,8)
                self.assertNotIn(key,tracker.opened)
                self.assertIn(key,tracker.board(field,8))
                s=replace(s,board=field,bench=bench,shop=(carry,None,None,None,None))
                mask=np.zeros(N_ACTIONS,dtype=bool)
                mask[[A_BUY,A_END,A_REROLL]]=True
                rec,_=self.engine.deliberate_economy(s,(),mask)
                self.assertEqual(rec.ppo_action,A_BUY)
                self.assertTrue(rec.review_board)
                field,bench,_=simulate_add_unit(field,bench,U(carry),s.max_bench)
                field,_=self.engine._simulate_best_board_fill(field,bench,8)
                self.assertTrue(set(self.c.primary["core"])<={u.name for u in field})

    def test_vayne_two_swaps_keep_progress_until_observed(self):
        from dataclasses import replace
        state=GameState(8,64,stage="4-2",hp=75,
            board=tuple(U(n,2) for n in ("葛雷夫","札克","柔依","莉莉亞"))+
                  tuple(U(n) for n in ("古拉格斯","艾克","塔里克","逆命")),
            bench=(U("歐拉夫",2),U("凱莎",2)))
        for step in (1,2):
            self.engine.update_comp_routes(state)
            self.assertEqual(self.c.primary["name"],"葛汎")
            self.assertIn("汎",self.c.missing)
            spec=next(s for s in self.c.unlock_goals if s[2])
            field,bench=self.engine._simulate_best_board_fill(state.board,state.bench,8)
            self.assertEqual(self.c.measure(field,spec),1+2*step)
            self.assertCountEqual(field+bench,state.board+state.bench)
            state=replace(state,board=field,bench=bench)
        self.engine.update_comp_routes(state)
        self.assertNotIn("Vayne",self.e.unlocks.opened)
        self.assertTrue(self.c.pending_goals)
        j=next(j for j,u in enumerate(field) if u.name=="逆命")
        trial=field[:j]+(U("莉莉亞"),)+field[j+1:]
        self.assertIsNone(self.engine.transition_score(field,trial,"莉莉亞","逆命",1.,False))
        self.e.unlocks.board(field,8)
        self.assertIn("Vayne",self.e.unlocks.opened)
        self.engine.update_comp_routes(state)
        self.assertNotIn("汎",self.c.missing)

    def test_last_helper_is_not_worth_a_loss_at_low_health(self):
        from dataclasses import replace
        b=tuple(U(n,2) for n in ("葛雷夫","札克","歐拉夫","吶兒","伊莉絲","柔依","塔里克","莉莉亞"))
        s=GameState(8,55,stage="5-7",board=b,bench=(U("斯溫"),),hp=68)
        trial=(*b[:-1],s.bench[0])
        self.engine.update_comp_routes(s)
        score=self.engine.transition_score
        self.assertIsNotNone(score(b,trial,"斯溫","莉莉亞",-3.,False))
        self.assertIsNone(score(b,trial,"斯溫","莉莉亞",-13.,False))
        self.engine.update_comp_routes(replace(s,hp=16))
        self.assertIsNone(score(b,trial,"斯溫","莉莉亞",-.1,False))
        self.assertFalse(self.e.unlocks.allowed("汎"))

    def test_last_star_purchase_is_a_real_swap_not_an_unlock(self):
        import numpy as np
        from tft_ppo_env import N_ACTIONS,A_REROLL
        b=tuple(U(n,2,1,item_names=("石像鬼磐核",)) for n in
                ("葛雷夫","札克","歐拉夫","吶兒","布郎姆","安妮","蓋倫"))+(U("古拉格斯",2),)
        s=GameState(8,60,stage="5-1",board=b,shop=("法洛士",None,None,None,None),hp=80)
        mask=np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_BUY,A_END,A_REROLL]]=True
        rec,_=self.engine.deliberate_economy(s,(),mask)
        self.assertEqual(rec.ppo_action,A_BUY)
        self.assertTrue(rec.review_board)
        self.assertIn("汎解鎖補異名星數",self.engine.economy_trace)
        field,_=self.engine._simulate_best_board_fill(b,(U("法洛士"),),8)
        self.assertTrue(self.c.completes(b,field))
        self.assertNotIn("Vayne",self.e.unlocks.opened)
        mask[A_BUY]=False
        rec,_=self.engine.deliberate_economy(s,(),mask)
        self.assertNotEqual(rec.ppo_action,A_BUY)

    def test_ready_needs_upgraded_carry_and_tank_on_field(self):
        from dataclasses import replace
        s=GameState(8,65,stage="5-2",board=(U("汎",1),U("葛雷夫",2),U("札克",2)),
                    bench=(U("汎"),U("汎")),hp=68)
        self.engine.update_comp_routes(s)
        self.assertFalse(self.c.ready)
        self.engine.update_comp_routes(replace(s,board=(U("汎",2),*s.board[1:]),bench=()))
        self.assertTrue(self.c.ready)

    def test_equipped_swap_requires_complete_evidence_and_keeps_items_on_reserve(self):
        from dataclasses import replace
        gear=("日炎斗篷","好戰者鎧甲")
        board=tuple(U(n,2,2,item_names=gear,gear_source="verified",star_source="badge")
                    for n in ("約瑞科","歐拉夫","吶兒","莉莉亞","古拉格斯","艾克","塔里克","逆命"))
        carry=U("凱爾",2,star_source="panel")
        state=GameState(8,60,stage="5-2",hp=65,board=board,bench=(carry,))
        self.engine.update_comp_routes(state)
        field,bench=self.engine._simulate_best_board_fill(board,state.bench,8)
        self.assertIn(carry,field)
        self.assertEqual(bench[0].item_names,gear)
        self.assertCountEqual(field+bench,board+(carry,))
        floor=self.engine.equipped_swap_floor
        self.assertIsNotNone(floor(carry,board[-1],live=True))
        for blocked in (board[0],replace(board[-1],gear_source="unknown"),
                        replace(board[-1],items=3),replace(board[-1],component="巨人腰帶"),
                        replace(board[-1],star=3)):
            self.assertIsNone(floor(carry,blocked,live=True))

    def test_final_vayne_star_can_bench_one_verified_item_temporarily(self):
        from dataclasses import replace
        holder=U("悠咪",1,1,item_names=("日炎斗篷",),star_source="panel",gear_source="verified")
        helper=U("吶兒",star_source="badge")
        field=(U("布郎姆",2,3),U("塔里克",2,2),U("札克",2),U("奈德麗",1,3),
               U("安妮",2,1),U("逆命",1),holder,U("葛雷夫",2,1),U("凱莎",2),U("洛克"))
        s=GameState(10,30,stage="5-7",hp=69,board=field,bench=(helper,))
        self.e.unlocks.opened.add("Zac")
        self.engine.update_comp_routes(s)
        floor=self.engine.equipped_swap_floor
        self.assertIn("吶兒",self.c.unlock_finishers)
        self.assertEqual(floor(helper,holder,live=True),-self.c.finish_margin)
        for item in [replace(holder,gear_source="unknown"),replace(holder,star=2),
                     replace(holder,items=2,item_names=("好戰者鎧甲","日炎斗篷")),
                     replace(holder,name="札克"),replace(holder,name="逆命")]:
            self.assertIsNone(floor(helper,item,live=True))
        self.assertIsNone(floor(replace(helper,star_source="unknown"),holder,live=True))
        self.assertIsNone(floor(helper,holder,board=field[:-1]))
        after,reserve=self.engine._simulate_best_board_fill(field,(helper,),10)
        self.assertTrue(self.c.completes(field,after))
        self.assertIn(holder,reserve)
        self.assertNotIn("Vayne",self.e.unlocks.opened)
        self.engine.update_comp_routes(replace(s,hp=20))
        self.assertIsNone(floor(helper,holder,live=True))
        self.assertIn("Vayne",self.e.unlocks.board(after,10))
        self.engine.update_comp_routes(s)
        self.assertIsNone(floor(helper,holder,live=True))

    def test_only_profitable_verified_unlock_return_can_bypass_pair_cooldown(self):
        from tft_live_bridge import LiveCommanderBridge
        bridge=LiveCommanderBridge.__new__(LiveCommanderBridge)
        bridge.think_engine=self.engine
        bridge.unlocks=self.e.unlocks
        bridge.swap_pair_cooldown={}
        bridge.vayne_returns={}
        field=tuple(U(n) for n in ("札克","葛雷夫","逆命","凱莎","洛克","斯溫","悠咪","安妮"))
        self.engine.update_comp_routes(GameState(8,48,hp=70,stage="5-7",board=field,bench=(U("吶兒"),)))
        bridge.record_swap("吶兒","悠咪","5-7")
        bridge.record_swap("艾克","安妮","5-7")
        restore=bridge.can_restore_after_vayne
        self.assertTrue(bridge.is_swap_on_cooldown("悠咪","吶兒","6-1"))
        self.assertFalse(restore("悠咪","吶兒","6-1",2.))
        bridge.unlocks.board((*field[:6],U("吶兒"),field[-1]),8)
        self.assertFalse(restore("悠咪","吶兒","5-7",2.))
        self.assertFalse(restore("吶兒","悠咪","6-1",2.))
        self.assertFalse(restore("安妮","艾克","6-1",2.))
        self.assertFalse(restore("悠咪","吶兒","6-1",-.5))
        self.assertTrue(restore("悠咪","吶兒","6-1",2.))
        bridge.record_swap("悠咪","吶兒","6-1")
        self.assertFalse(restore("悠咪","吶兒","6-2",2.))

    def test_low_health_review_from_5_1_snapshot(self):
        from dataclasses import replace
        import numpy as np
        from tft_ppo_env import A_REROLL,N_ACTIONS
        board=(U("卡桑帝",2,1,item_names=("均等法衣",)),U("亞歷斯塔"),
               U("維爾戈",2,1,item_names=("離子星火",)),U("達瑞文",1,1,item_names=("日炎斗篷",)),
               U("睿娜妲．格萊斯克",1,1,item_names=("紅Buff",)),U("馬爾札哈"),U("奈德麗"),U(None))
        state=GameState(8,34,stage="5-1",hp=7,board=board,
            bench=(U("歐拉夫"),U("柔依",2),U("尤娜拉"),U("尤娜拉"),U("歐拉夫"),U(None),U("婕莉"),U("歐拉夫")),
            shop=("希瓦娜","伊羅旖","睿娜妲．格萊斯克","古拉格斯","約瑞科"))
        mask=np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_END,A_REROLL]]=True
        mask[A_BUY:A_BUY+5]=True
        rec,_=self.engine.deliberate_economy(state,["SELL"],mask)
        self.assertTrue(rec.review_board)
        self.assertIn("先覆核候補上場=['婕莉']",self.engine.economy_trace)
        self.assertNotIn("Kayle",self.e.unlocks.opened)
        rec,_=self.engine.deliberate_economy(state,["SWAP","SWAP"],mask)
        self.assertFalse(rec.review_board)
        # Without Zeri there is a real shop gain, even without a legal XP action.
        state=replace(state,bench=state.bench[:6]+(U("歐拉夫"),U("卡桑帝")),
                      shop=("約瑞科",None,None,None,None))
        rec,_=self.engine.deliberate_economy(state,(),mask)
        self.assertEqual(rec.ppo_action,A_BUY)
        self.assertTrue(rec.review_board)
        self.assertIn("低血先比較",self.engine.economy_trace)

    def test_second_core_and_unlock_progress_respect_survival(self):
        c=self.c
        c.primary=next(r for r in c.routes if r["name"]=="迅捷凱爾")
        c.learning=True
        c.unlock_goals=[({"歐拉夫","婕莉","尤娜拉","維爾戈"},4,False)]
        evaluate=self.engine.transition_score
        before=(U("歐拉夫"),U("柔依"))
        for name in ("約瑞科","婕莉"):
            after=(before[0],U(name))
            self.assertGreater(evaluate(before,after,name,"柔依",0.,False),0.)
            c.panic=True
            self.assertIsNone(evaluate(before,after,name,"柔依",-.1,False))
            c.panic=False
        full=tuple(U(n) for n in c.primary["core"])
        c.bonus={"婕莉":3.}
        self.assertIsNone(evaluate(full,(*full[:2],U("婕莉")),"婕莉",full[2].name,1.,False))

    def test_power_floor_and_panic(self):
        self.c.primary=self.c.routes[0]
        self.assertEqual(competitive_gear(self.c,[("姬亞娜",1.),("妮可",5.),("古拉格斯",4.)]),[1,2])
        self.c.learning=True
        self.c.bonus={"姬亞娜":3.}
        self.assertIsNone(self.c.swap_score("姬亞娜","妮可",-2.,False))
        self.assertIsNotNone(self.c.swap_score("姬亞娜","妮可",-1.,False))
        self.c.panic=True
        self.assertIsNone(self.c.swap_score("姬亞娜","妮可",-1.,False))
