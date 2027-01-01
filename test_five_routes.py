import json
import unittest
from dataclasses import replace

import numpy as np

from tft_board import BoardPlan
from tft_evaluator import GameState, UnitState
from tft_five_routes import BOOK, ROUTES, equipment_fit
from tft_ppo_env import Shared, N_ACTIONS, A_END, A_BUY, A_REROLL, A_LEVEL, A_SELL_BENCH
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

    def test_five_two_reprice_after_selling_senna(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker = UnlockTracker(self.cat)
        def unit(n, stars=1, *items):
            return UnitState(n, stars, len(items), item_names=items, star_source="badge")
        state = GameState(8,56,hp=36,stage="5-2",
            board=(unit("斯溫",2,"石像鬼磐核"),unit("賽特",2,"日炎斗篷","死神之刃"),
                   unit("葛雷夫",1,"死神之刃"),unit("歐拉夫",2,"死神之刃","無盡之刃"),
                   *units(["洛克","梅爾","賈克斯",""])),
            bench=(unit("納瑟斯",2),unit("伊莉絲",1,"死亡之帽"),unit("路西恩"),
                   unit("卡爾瑟斯",2),unit("希格斯",1,"海克斯科技槍刃"),
                   unit("雷尼克頓",2),unit("路西恩"),unit("巴德")),
            shop=("","巴德","","凱爾",""))
        rec = self.decide(state,A_BUY+1,A_BUY+3,A_REROLL,A_LEVEL,used=["SELL"])
        self.assertEqual(rec.shop_slot,3,self.engine.economy_trace)
        self.assertTrue(rec.review_board)
        self.assertIn("補缺核=凱爾",self.engine.economy_trace)
        self.assertIsNone(self.decide(replace(state,shop=()),A_REROLL,A_LEVEL).shop_slot)

    def test_pivot_requires_distinct_owned_anchors_and_deployment(self):
        evidence = self.coach.late_anchors
        self.assertTrue(evidence(self.kayle,{"歐拉夫","約瑞科"},{"歐拉夫"},{"凱爾"}))
        self.assertFalse(evidence(self.kayle,{"歐拉夫"},{"歐拉夫"},{"約瑞科","凱爾"}))
        self.assertFalse(evidence(self.kayle,{"歐拉夫","約瑞科"},set(),{"凱爾"}))
        self.assertFalse(evidence(self.kayle,{"歐拉夫","約瑞科"},{"歐拉夫"},{"約瑞科"}))

    def test_level_six_graves_reserve_to_real_dual_unlock_and_pivot(self):
        from tft_unlocks import UnlockTracker
        from tft_evaluator import simulate_add_unit
        tracker = self.engine.shop_tracker = UnlockTracker(self.cat)
        field = tuple(UnitState(n,2) for n in ("塔里克","古拉格斯","歐拉夫","吶兒","約瑞科","凱莎"))
        s = GameState(6,62,hp=75,stage="3-5",board=field,shop=("葛雷夫",))
        self.assertEqual(self.decide(replace(s,gold=50),A_BUY).ppo_action,A_END)
        self.assertEqual(self.decide(s,A_BUY).ppo_action,A_BUY)
        self.assertEqual(self.coach.graves_progress,(5,4))
        s = replace(s,bench=units(["葛雷夫"]),shop=(),gold=62-self.cat.get("葛雷夫").cost)
        self.assertEqual(self.decide(s,A_SELL_BENCH).ppo_action,A_END)
        self.assertIn("葛雷夫",self.coach.mid_holds)
        self.assertFalse(tracker.opened)
        s = replace(s,level=7,stage="4-1",gold=56)
        self.engine.update_comp_routes(s)
        field,bench = self.engine._simulate_best_board_fill(s.board,s.bench,7)
        self.assertTrue({"Vayne","Zac"} <= tracker.board(field,7))
        for name in ("汎","札克"):
            s = replace(s,board=field,bench=bench,shop=(name,))
            self.assertEqual(self.decide(s,A_BUY,A_REROLL).ppo_action,A_BUY)
            field,bench,_ = simulate_add_unit(field,bench,UnitState(name),s.max_bench)
            s = replace(s,board=field,bench=bench,shop=(),gold=s.gold-self.engine.shop_price(self.cat.get(name)))
            self.engine.update_comp_routes(s)
            field,bench = self.engine._simulate_best_board_fill(field,bench,7)
        self.assertIs(self.coach.primary,self.vayne)
        self.assertTrue(set(self.vayne["core"]) <= {u.name for u in field})
        self.engine.update_comp_routes(replace(s,level=8))
        self.assertFalse(self.coach.mid_entries or self.coach.mid_holds)

    def test_graves_last_slot_needs_a_safe_sale(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker = UnlockTracker(self.cat)
        def roster(text):
            return tuple(UnitState(n[:-1],int(n[-1])) for n in text.split())
        s = GameState(7,18,hp=46,stage="4-4",shop=("葛雷夫",),
                      board=roster("約瑞科1 安妮2 布蕾爾1 斯溫2 菲艾1 希瓦娜1 布郎姆2"),
                      bench=roster("布蕾爾1 塔里克2 卡特蓮娜2 拉克絲2 希瓦娜1 慨影2 達瑞文1 歐拉夫2"))
        sales = [A_SELL_BENCH+i for i in range(len(s.bench))]
        self.assertEqual(self.decide(s,A_BUY,*sales).ppo_action,A_END)
        self.assertEqual(self.coach.graves_progress,(5,5))
        self.assertIn("達瑞文",self.coach.mid_holds)
        self.assertFalse(self.engine.shop_tracker.opened)
        safe = replace(s,bench=units(["莉莉亞"])+s.bench[1:])
        self.assertEqual(self.decide(safe,A_BUY,*sales).ppo_action,A_BUY)
        self.engine.update_comp_routes(replace(s,hp=24))
        self.assertFalse(self.coach.mid_entries or self.coach.mid_holds)

    def test_late_offer_rechecks_helpers_and_tracker_each_frame(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker = UnlockTracker(self.cat)
        field = tuple(UnitState(n,2) for n in ("葛雷夫","塔里克","古拉格斯","歐拉夫","吶兒"))
        s = GameState(7,62,hp=75,stage="4-1",board=field,bench=units(["約瑞科","凱莎"]))
        self.engine.update_comp_routes(s)
        self.assertEqual(self.coach.graves_progress,(5,5))
        offer = replace(s,level=8,shop=("札克",))
        self.engine.update_comp_routes(offer)
        self.assertEqual(self.coach.mid_entries,{"札克":"葛汎"})
        self.engine.update_comp_routes(replace(offer,board=field[:3],bench=()))
        self.assertFalse(self.coach.mid_entries or self.coach.graves_progress)
        self.engine.update_comp_routes(offer)
        self.assertEqual(self.coach.mid_entries,{"札克":"葛汎"})
        self.engine.shop_tracker=None
        self.engine.update_comp_routes(offer)
        self.assertFalse(self.coach.mid_entries or self.coach.graves_progress)

    def test_buy_visible_last_core_before_xp_consumes_its_budget(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker = UnlockTracker(self.cat)
        self.engine.shop_tracker.opened.update(("Zac","Vayne"))
        board = (UnitState("札克"),UnitState("斯溫",2,1),UnitState("雷尼克頓",2),
                 UnitState("卡爾瑟斯",1,2),UnitState("歐羅拉",2,3),UnitState("努努和威朗普"),
                 UnitState("葛雷夫",1,2),UnitState("布郎姆",2))
        bench = (UnitState("妮可",2),UnitState("賽特",2),UnitState("卡蜜兒"),UnitState("歐拉夫",2),
                 *units(["達瑞文","卡蜜兒","達瑞文"]))
        s = GameState(8,55,hp=47,stage="5-2",xp=self.cat.xp_needed(8)-44,
                      board=board,bench=bench,shop=("汎",))
        rec = self.decide(s,A_LEVEL,A_BUY,A_REROLL)
        self.assertEqual(rec.ppo_action,A_BUY)
        self.assertGreaterEqual(rec.expected_gold,44)
        self.assertIn("先買後重算",self.engine.economy_trace)
        self.assertNotEqual(self.decide(s,A_LEVEL,A_REROLL).ppo_action,A_BUY)

    def test_unreachable_stars_cannot_undo_zac_progress(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker = UnlockTracker(self.cat)
        field = (UnitState("雷尼克頓",2),UnitState("斯溫",2),UnitState("布郎姆",2),
                 *units(["卡爾瑟斯","歐羅拉","星朵拉","葛雷夫"]))
        bench = units(["妮可","賽特","妮可","歐拉夫","歐拉夫","達瑞文","納瑟斯","達瑞文"])
        s = GameState(7,23,hp=78,stage="3-5",board=field,bench=bench,shop=("卡蜜兒",))
        self.coach.primary = self.vayne
        self.engine.update_comp_routes(s)
        self.assertEqual(self.coach.graves_progress,(4,5))
        trial = (*field[:5],bench[5],field[6])
        self.assertIsNone(self.engine.transition_score(field,trial,"達瑞文","星朵拉",.5,False))
        self.assertEqual(self.decide(s,A_BUY,A_SELL_BENCH+6,A_REROLL).ppo_action,A_BUY)
        self.assertFalse(self.engine.shop_tracker.opened)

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

    def test_formation_trace_excludes_duplicates_and_shop_offers(self):
        a,b,c = self.kayle["core"]
        state = GameState(level=8,gold=149,board=units([a,a,None]),bench=units([b]),shop=(c,))
        trace = self.coach.formation_trace(state)
        self.assertIn(f"迅捷凱爾=1/3 候補={b} 未見={c}",trace)
        self.assertIn("未知場上=1",trace)
        self.assertIn("迅捷凱爾=3/3", self.coach.formation_trace(replace(state,board=units([a,b,c]))))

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

    def test_full_bench_late_xp_competes_across_verified_chunks(self):
        # 6-1, 118 gold, 20 XP remaining. The old one-burst filter removed F.
        board = (UnitState("伊芙琳",2,3),UnitState("古拉格斯",2,1),UnitState("雷歐娜"),
                 UnitState(None),UnitState("塔里克",1,2),UnitState("姬亞娜",1,3),
                 UnitState("梅爾",2,2),UnitState("逆命",1,1))
        bench = units(["伊澤瑞爾",None,"星朵拉"]) + (UnitState("妮可",2),) + units(
            ["伊澤瑞爾",None,"好運姐","塔里克","約瑞科"])
        state = GameState(8,118,stage="6-1",hp=77,board=board,bench=bench,
                          xp=self.cat.xp_needed(8)-20,shop=("布蕾爾","巴德","馬爾札哈","蓋倫","布蕾爾"))
        mask = np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_END,A_LEVEL,A_REROLL,A_SELL_BENCH+2,A_SELL_BENCH+6,A_SELL_BENCH+8]] = True
        plan,_ = self.engine.deliberate_economy(state,[],mask)
        self.assertEqual(plan.act_code,"F_LEVEL",self.engine.economy_trace)
        self.assertEqual(plan.expected_gold,98)
        blocked,_ = self.engine.deliberate_economy(state,[],mask,blocked_orb=True)
        self.assertEqual(blocked.act_code,"SELL",self.engine.economy_trace)
        after = replace(state,gold=102,xp=state.xp+16)
        finish,_ = self.engine.deliberate_economy(after,["F_LEVEL"]*4,mask)
        self.assertEqual((finish.act_code,finish.expected_gold),("F_LEVEL",98))

    def test_full_bench_level_seven_can_fund_level_eight(self):
        board = (UnitState("斯溫",1,1),UnitState("納瑟斯",1,3),UnitState("卡桑帝"),
                 UnitState("維爾戈"),UnitState("馬爾札哈",1,3),UnitState(None),UnitState("希格斯",2,1))
        bench = units(["姬亞娜","伊莉絲","歐拉夫","歐拉夫","伊莉絲","卡桑帝",None,"納瑟斯","星朵拉"])
        state = GameState(7,103,stage="4-6",hp=85,board=board,bench=bench,xp=10,
                          shop=("柯布柯","達瑞文","睿娜妲．格萊斯克","菲艾","派克"))
        mask = np.zeros(N_ACTIONS,dtype=bool)
        mask[[A_END,A_LEVEL,A_REROLL,A_SELL_BENCH,A_SELL_BENCH+8]] = True
        for spent in (0,16,32,48):
            current = replace(state,gold=103-spent,xp=10+spent)
            plan,_ = self.engine.deliberate_economy(current,["F_LEVEL"]*(spent//4),mask)
            self.assertEqual((plan.act_code,plan.expected_gold),("F_LEVEL",51),self.engine.economy_trace)

    def test_late_buy_visible_third_copy_before_four_xp_bursts(self):
        from tft_evaluator import simulate_add_unit
        board = (UnitState("斯溫",1,1),UnitState("納瑟斯",1,3),UnitState("卡桑帝"),
                 UnitState("維爾戈"),UnitState("約瑞科"),UnitState("馬爾札哈",1,3),
                 UnitState(None),UnitState("希格斯",2,1))
        bench = units([None,"伊莉絲",None,"歐拉夫","伊莉絲","卡桑帝","納瑟斯","星朵拉"])
        state = GameState(8,124,stage="5-5",hp=70,board=board,bench=bench,
                          xp=self.cat.xp_needed(8)-64,shop=("悠咪","卡桑帝",None,"尤娜拉","阿姆姆"))
        plan = self.decide(state,A_BUY+1,A_LEVEL,A_REROLL)
        self.assertEqual(plan.act_code,"SHOP_2",self.engine.economy_trace)
        board,bench,merges = simulate_add_unit(board,bench,UnitState("卡桑帝"))
        self.assertEqual(merges,1)
        after = replace(state,board=board,bench=bench,gold=121,shop=(None,)*5)
        xp = self.decide(after,A_LEVEL,A_REROLL)
        self.assertEqual((xp.act_code,xp.expected_gold),("F_LEVEL",57),self.engine.economy_trace)

    def test_multi_burst_level_ten_keeps_shop_budget_for_visible_strength(self):
        board = (UnitState("斯溫",1,1),UnitState("納瑟斯",1,3),UnitState("卡桑帝"),
                 UnitState("維爾戈"),UnitState("蒙多醫生"),UnitState("約瑞科"),
                 UnitState("馬爾札哈",1,3),UnitState(None),UnitState("希格斯",2,1))
        state = GameState(9,70,stage="5-6",hp=57,board=board,
                          bench=units(["伊莉絲","歐拉夫","歐拉夫","伊莉絲","卡桑帝","納瑟斯","星朵拉"]),
                          xp=self.cat.xp_needed(9)-68,shop=("希瓦娜","逆命",None,"法洛士","逆命"))
        plan = self.decide(state,A_BUY,A_BUY+1,A_BUY+3,A_BUY+4,A_LEVEL,A_REROLL)
        self.assertTrue(plan.act_code.startswith("SHOP_"),self.engine.economy_trace)
        self.assertGreaterEqual(plan.expected_gold,self.engine.memory.reserve_gold)

    def test_locked_carry_can_free_one_duplicate_helper_but_keep_a_visible_merge(self):
        from tft_unlocks import UnlockTracker
        self.engine.shop_tracker=UnlockTracker(self.cat)
        field=units(["斯溫","納瑟斯","好運姐","卡桑帝","蒙多醫生","約瑞科",
                     "馬爾札哈","賽特","希格斯","加里歐"])
        bench=units([None,"伊莉絲","歐拉夫","歐拉夫","伊莉絲","卡桑帝","維爾戈","納瑟斯",None])
        state=GameState(10,54,stage="6-6",hp=43,board=field,bench=bench,shop=(None,)*5)
        plan=self.decide(state,A_SELL_BENCH+2)
        self.assertEqual(self.coach.primary["name"],"迅捷凱爾")
        self.assertIn("凱爾",self.coach.missing)
        self.assertEqual(self.coach.unlock_finishers,set())
        near = replace(state,board=field[:-1]+(UnitState("維爾戈"),))
        names,trace = self.coach.unlock_progress(near)
        self.assertEqual(names,{"歐拉夫"})
        self.assertIn("異名上場=3/4",trace)
        self.assertNotIn("Kayle",self.engine.shop_tracker.opened)
        self.assertEqual(plan.act_code,"SELL",self.engine.economy_trace)
        self.assertEqual(plan.sell_bench_idx,2)
        self.assertIsNone(self.coach.spare_helper(replace(state,bench=bench[:2]+bench[3:])))
        self.assertIsNone(self.coach.spare_helper(replace(state,shop=("歐拉夫",))))
        self.assertIsNone(self.coach.spare_helper(replace(state,bench=bench[:2]+(UnitState("歐拉夫",2),)+bench[3:])))
        visible=replace(state,shop=("卡桑帝",None,None,None,None))
        self.assertEqual(self.decide(visible,A_BUY,A_SELL_BENCH+2).act_code,"SHOP_1",self.engine.economy_trace)

    def test_five_three_does_not_lock_last_slot_on_speculative_pair(self):
        # 20270101-123115: sold Nasus, 14 HP, 76 gold, one vacancy.
        field = (UnitState("卡桑帝",1,2),UnitState("阿姆姆",1,1),UnitState("馬爾札哈",1,3),
                 UnitState("布蕾爾",1,2))+units(["葛雷夫","奈德麗",None,"艾克"])
        reserves = units(["梅爾","拉克絲","拉克絲"])+(UnitState("希格斯",2),)+units([None]*4)
        state = GameState(8,76,stage="5-3",hp=14,board=field,bench=reserves,
                          shop=(None,"賈克斯","柔依","馬爾札哈","巴德"))
        self.assertEqual(self.decide(state,A_BUY+3,A_REROLL).act_code,"D_REROLL")
        self.assertIn("低血保留最後空位",self.engine.economy_trace)
        self.assertNotEqual(self.decide(state,A_BUY+3).act_code,"D_REROLL")
        upgrade = replace(state,bench=reserves[:-1]+units(["馬爾札哈"]))
        self.assertEqual(self.decide(upgrade,A_BUY+3,A_REROLL).act_code,"SHOP_4")

    def test_late_roll_considers_real_pairs_before_max_level(self):
        a,b = self.vayne["carry"],self.vayne["tank"]
        board = (UnitState(a,2,3),UnitState(b,2,2)) + units(
            ["塔里克","妮可","伊芙琳","逆命","姬亞娜","好運姐"])
        state = GameState(8,115,stage="6-2",hp=75,board=board,
                          bench=units(["塔里克"]),shop=(None,)*5)
        result = self.decide(state,A_REROLL)
        self.assertEqual(result.act_code,"D_REROLL",self.engine.economy_trace)
        self.assertIn("場上一星追對預期",self.engine.economy_trace)
        self.assertFalse(self.coach.can_roll(state,50,["D_REROLL"]*5))
        self.assertEqual(self.decide(state,A_REROLL,used=["D_REROLL"]*5).act_code,"WAIT")
        visible = replace(state,shop=("塔里克",None,None,None,None))
        self.assertEqual(self.decide(visible,A_REROLL,A_BUY).act_code,"SHOP_1")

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

    def test_no_off_route_pair_if_two_stars_still_cannot_play(self):
        board = tuple(UnitState(n,2) for n in self.jhin["lineups"]["8"])
        state = GameState(8,83,board=board,bench=units(["塔里克"]),
                          shop=("塔里克",),stage="4-5",hp=86)
        self.assertEqual(self.decide(state,A_BUY).act_code,"WAIT")
        self.assertIn("略過塔里克",self.engine.economy_trace)
        full = replace(state,bench=units(["塔里克"]*2+[None]*7),shop=())
        self.assertEqual(self.decide(full,A_SELL_BENCH).act_code,"SELL")
        for pair in (units(["燼"]*2), (UnitState("塔里克",items=1),UnitState("塔里克")),
                     (UnitState("塔里克",star_source="unknown"),UnitState("塔里克"))):
            self.assertEqual(self.decide(replace(full,bench=pair+full.bench[2:]),A_SELL_BENCH).act_code,"WAIT")

    def test_stage_5_1_keep_transition_when_other_safe_discards_exist(self):
        self.coach.primary = self.jhin
        u = UnitState
        state = GameState(7,73,stage="5-1",hp=97,
            board=(u("李星"),u("塔里克",2,2),u(None),u("馬爾札哈",1,2),
                   u("睿娜妲．格萊斯克",2,3),u("剎雅",1,2),u("奈德麗")),
            bench=(u("雷尼克頓"),u("約瑞科"),u("希格斯",2),u("馬爾札哈"),u("雷尼克頓"),
                   u("洛克"),u(None,2),u("卡桑帝"),u("加里歐")),
            shop=("凱莎","達瑞文","卡桑帝","姬亞娜","拉克絲"))
        result = self.decide(state,A_LEVEL,A_REROLL,*(A_SELL_BENCH+i for i in (0,1,3,4,5,7,8)))
        self.assertEqual(self.coach.primary["name"],"古典")
        self.assertIn(result.sell_bench_idx,(1,5),self.engine.economy_trace)
        self.assertIn("優先出售陣外牌",self.engine.economy_trace)

    def test_immediate_merge_beats_reroll_and_schedules_review(self):
        state = GameState(4,26,board=units(["賽特","歐拉夫","塔里克","尤娜拉"]),
                          bench=units(["歐拉夫"]),shop=("歐拉夫",),stage="2-2")
        rec = self.decide(state,A_BUY,A_LEVEL,A_REROLL)
        self.assertEqual(rec.act_code,"SHOP_1")
        self.assertIn("三合一",rec.reason)
        self.assertTrue(rec.review_board)

    def test_breakpoint_purchase_triggers_full_board_review(self):
        s = GameState(3,22,board=units(["伊莉絲","歐拉夫","吶兒"]),
                      shop=("塔里克",),stage="2-2",hp=90)
        rec = self.decide(s,A_BUY)
        self.assertEqual(rec.act_code,"SHOP_1")
        self.assertIn("Juggernaut×2",rec.reason)
        self.assertTrue(rec.review_board)

    def test_defensive_recipe_uses_known_melee_even_when_rows_are_reversed(self):
        plan = BoardPlan(0)
        self.coach.primary = self.jhin
        self.coach.bind(plan)
        plan.guide.fit = lambda *args: 0
        plan.roles = {(715,400):"燼",(920,600):"卡桑帝"}
        plan.components = lambda frame: [(3,(32,277)),(3,(32,330))]
        result = plan.equip(None,list(plan.roles))
        self.assertEqual(result[2],(920,648))
