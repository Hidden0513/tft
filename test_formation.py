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
        plan.memory.put(p,True,Evidence("姬亞娜",1,"unknown"))
        self.assertIs(live_gear_options(plan,options),options)

    def test_power_floor_and_panic(self):
        self.c.primary=self.c.routes[0]
        self.assertEqual(competitive_gear(self.c,[("姬亞娜",1.),("妮可",5.),("古拉格斯",4.)]),[1,2])
        self.c.learning=True
        self.c.bonus={"姬亞娜":3.}
        self.assertIsNone(self.c.swap_score("姬亞娜","妮可",-2.,False))
        self.assertIsNotNone(self.c.swap_score("姬亞娜","妮可",-1.,False))
        self.c.panic=True
        self.assertIsNone(self.c.swap_score("姬亞娜","妮可",-1.,False))
