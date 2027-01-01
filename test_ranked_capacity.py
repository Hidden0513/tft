"""Offline regressions from 20261230-001323. No user input or game windows."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

import pc_tft_fly_v3_yolo as game
import tft_board as board
from tft_evaluator import UnitState, unit_slots


class RankedCapacityTests(unittest.TestCase):
    def test_prepare_eighth_slot_once_without_selling_blind(self):
        bars = [(408+121*i,690) for i in range(8)]
        inspect = self.plan.pressure_inspection
        self.assertIsNone(inspect(bars,"4-1",[]))
        self.assertEqual(inspect(bars,"4-1",[],proactive=True), bars[0])
        self.assertIsNone(inspect(bars,"4-1",["FULL_INSPECT"],proactive=True))
        self.assertIsNone(inspect(bars,"4-1",["SELL"],proactive=True))
        self.assertIsNone(inspect(bars[:-1]+[bars[0]],"4-1",[],proactive=True))

    def test_refill_requires_two_balances_and_overflow_ending(self):
        bench = [(408+121*i,690) for i in range(9)]
        def check(balances, count=7, stage="4-5"):
            with patch.object(board, "roster", side_effect=[([1]*8,bench)]+[([1]*count,bench)]*2), \
                 patch.object(game, "shop_visible", return_value=True), \
                 patch.object(game, "match_stage", return_value="4-5"), \
                 patch.object(game, "read_balance", side_effect=balances):
                return game.carousel_refill(stage,7,52,3,self.frame,lambda:self.frame,lambda:True,None)
        self.assertTrue(check([55,55]))
        self.assertFalse(check([55,52]))
        self.assertFalse(check([55,55],count=8))
        self.assertFalse(check([55,55],stage="4-6"))

    def setUp(self):
        self.plan = board.BoardPlan(0)
        self.frame = np.zeros((1057,1920,3), np.uint8)

    def test_unjoined_field_and_high_bench_bars_require_badge(self):
        for x,y in [(697,580),(1258,647)]:
            self.frame[y-2:y+3,x-31:x+32] = (0,220,0)
            self.frame[y-8:y+3,x+33:x+48] = (0,220,0)
        self.assertEqual(board.roster(self.frame),([],[]))
        with patch.object(board,'badge',return_value=1):
            self.assertEqual(board.roster(self.frame), ([(697,580)],[(1258,647)]))

    def test_two_anvils_share_capacity_with_champs_and_block_orb(self):
        bars = [(408+121*i,693) for i in (1,2,3,4,5,7,8)]
        for x,grid in [(423,board._STEEL_PROFILE),(1125,board._STEEL_SIDE)]:
            self.frame[713:797,x-24:x+24] = cv2.resize(grid,(48,84),interpolation=cv2.INTER_NEAREST)
        self.assertEqual(game.bench_anvil_slots(self.frame,bars),{0,6})
        self.frame[773:797,1101:1149] = (self.frame[773:797,1101:1149]*.4).astype(np.uint8)
        self.assertEqual(game.bench_anvil_slots(self.frame,bars),{0,6})
        self.assertEqual(game.bench_anvil_slots(self.frame,bars+[(1134,691)]),{0})
        space = game.OrbSpace("5-5")
        orb = (.5,.25,.83)
        self.assertTrue(space.observe_stuck(orb,bars,[orb],self.frame))
        space.released(SimpleNamespace(pending=True))
        self.assertEqual(space.take_retry([orb],bars[1:],self.frame),orb)

    def test_mixed_full_bench_survives_hover_and_preserves_failed_merge(self):
        bars = [(408+121*i,693) for i in (0,3,5,6,7,8)]
        for x,grid in [(540,board._STEEL_HOVER),(656,board._STEEL_PROFILE)]:
            self.frame[713:797,x-24:x+24] = cv2.resize(grid,(48,84),interpolation=cv2.INTER_NEAREST)
        tile = self.frame[700:796,842:942]
        tile[27:38,23:32] = tile[27:38,68:77] = (81,101,184)
        tile[9:42,40:60] = (172,172,183)
        tile[46:55,23:32] = tile[46:55,68:77] = (75,55,70)
        tile[69:94,31:69] = (50,65,125)
        self.assertEqual(game.bench_anvil_slots(self.frame,bars),{1,2,4})
        self.assertEqual(board.bench_anvils(self.frame,bars)[4][1],"紅翼")
        self.assertNotIn(4,game.bench_anvil_slots(self.frame,bars+[(892,690)]))
        self.assertFalse(game.bench_anvil_slots(self.frame,bars+bars[:1]))
        p = self.plan
        with patch.object(board,"roster",return_value=([(907,340)],bars)):
            self.assertTrue(p.observe(self.frame,"6-1"))
            p.merge_failed.add("凱莎")
            self.assertTrue(p.observe(self.frame,"6-1"))
            self.assertTrue(p.blocked)
            self.assertEqual(p.free_reads,0)
            self.assertIn("凱莎",p.merge_failed)
            tile[27:38,23:32] = 0
            self.assertTrue(p.observe(self.frame,"6-1"))
            self.assertTrue(p.observe(self.frame,"6-1"))
            self.assertFalse(p.blocked)
            self.assertFalse(p.merge_failed)

    def test_full_bench_keeps_inspecting_unknown_slots_after_two_reads(self):
        bars=[(408+121*i,693) for i in range(9)]
        p=self.plan
        p.known={bars[0][0]:"甲"}
        self.assertIsNotNone(
            p.pressure_inspection(bars,"6-1",["FULL_INSPECT","FULL_INSPECT"]))

    def test_hover_needs_two_blue_edges_and_unchanged_center(self):
        self.frame[713:797,516:564] = cv2.resize(board._STEEL_PROFILE,(48,84),interpolation=cv2.INTER_NEAREST)
        hovered = self.frame.copy()
        hovered[716:790,511:514] = (197,150,45)
        self.assertFalse(board.anvil_highlight(self.frame,hovered,535))
        hovered[716:790,557:560] = (197,150,45)
        self.assertTrue(board.anvil_highlight(self.frame,hovered,535))
        hovered[723:789,524:546] = 0
        self.assertFalse(board.anvil_highlight(self.frame,hovered,535))

    def test_burst_respects_total_elapsed_after_hud_refresh(self):
        self.assertFalse(game.burst_expired(0,1.,8.))
        self.assertFalse(game.burst_expired(1,1.,7.))
        self.assertTrue(game.burst_expired(1,1.,8.))

    def test_late_combat_does_not_erase_lux(self):
        p = self.plan
        pos = (1097,556)
        p.roles[pos] = "拉克絲"
        p.record_completed_item(pos,"精進之矛")
        p.observed_stage, p.capacity, p.last_field_size = "2-3", 2, 5
        with patch.object(board,"roster",return_value=([(721,452)],[(408,703)])):
            self.assertFalse(p.observe(self.frame,"2-3"))
        self.assertEqual(p.memory.lookup(pos,True,"拉克絲").gear,("精進之矛",))
        self.assertEqual(p.capacity,2)

    def test_armor_does_not_cost_an_extra_slot_without_golden_dragon(self):
        cat = SimpleNamespace(combat_context=None)
        armor = UnitState(None,item_names=("權貴之甲",))
        self.assertEqual(unit_slots(armor,cat),1)
        cat.combat_context = SimpleNamespace(cards=("DA_TheGoldenDragon",))
        self.assertEqual(unit_slots(armor,cat),2)
        self.assertEqual(unit_slots(UnitState(None),cat),1)
        pos = (903,349)
        self.plan.golden_dragon = True
        self.plan.record_completed_item(pos,"權貴之甲")
        self.assertFalse(self.plan.can_fit(None,2,[pos]))
        self.assertTrue(self.plan.can_fit(None,2,[(603,349)]))

    def test_solo_leveling_restores_preparation_and_draft_snapshot(self):
        p = self.plan
        field = [(561,566)]
        bench = [(407,699),(528,708),(646,690),(772,696)]
        p.observed_stage, p.last_field_size, p.capacity = "2-1", 3, 2
        with patch.object(board, "roster", return_value=(field,bench)):
            self.assertFalse(p.observe(self.frame,"2-2"))
            p.solo_start = "2-1"
            with patch.object(board, "roster", return_value=(field,bench[:1])):
                self.assertFalse(p.observe(self.frame,"2-2"))
            self.assertTrue(p.observe(self.frame,"2-2"))
            self.assertTrue(game.economy_preparation(p,4,field,bench,False))
            self.assertFalse(p.can_fit(None,4,field))
            book = game.DraftBook()
            for img in (self.frame,self.frame.copy()):
                ready = p.observe(img,"2-3")
                book.observe("2-3",img,field,bench,p,ready,p.field_limit("2-3",4))
            self.assertEqual(book.freeze("2-4")[0][0],{0,1,2,3})
            self.assertEqual(p.field_limit("2-6",5),1)
            self.assertTrue(p.observe(self.frame,"2-7"))
            self.assertTrue(p.can_fit(None,5,field))
            self.assertEqual(p.field_limit("3-3",6),6)

    def test_loot_occlusion_with_full_bench_preserves_field_until_recovery(self):
        p = self.plan
        q, g, e = (903,342), (666,347), (592,425)
        rest = [(1144,345),(698,559),(557,595),(962,447)]
        bench = [(405+121*i,690) for i in range(9)]
        p.roles = {q:"姬亞娜", g:"古拉格斯", e:"伊芙琳"}
        p.observed_stage, p.last_field_size, p.capacity = "3-5", 7, 9
        p.record_completed_item(g,"適性神盔")
        with patch.object(board,"roster",return_value=(rest[:3],bench)):
            self.assertFalse(p.observe(self.frame,"3-6"))
            self.assertFalse(game.economy_preparation(p,6,rest[:3],bench,False))
        full = [q,g,e,*rest]
        with patch.object(board,"roster",return_value=(full,bench)):
            self.assertTrue(p.observe(self.frame,"3-6"))
        self.assertEqual(set(p.roles.values()), {"古拉格斯","姬亞娜","伊芙琳"})
        self.assertEqual(p.memory.lookup(g,True,"古拉格斯").gear,("適性神盔",))
        self.assertTrue(game.economy_preparation(p,6,rest[:3],bench,True))

    def test_confirmed_pinata_and_carousel_overflow_are_separate(self):
        p = self.plan
        field = [(555+115*i,347) for i in range(8)]
        bench = [(405+121*i,690) for i in range(9)]
        p.roles = dict(zip(field,["姬亞娜","葛雷夫","伊芙琳","賽特","古拉格斯","安妮"]))
        self.assertEqual(len(p.population_bars(field)),8)
        p.pinata = True
        self.assertEqual(len(p.population_bars(field[:6])),6)
        self.assertEqual(len(p.population_bars(field)),7)
        def check(count,gold):
            with patch.object(board,"roster",side_effect=[(field,bench)]+[(field[:count],bench)]*2), \
                 patch.object(game,"match_stage",return_value="3-5"), \
                 patch.object(game,"shop_visible",return_value=True), \
                 patch.object(game,"read_balance",side_effect=gold):
                return game.carousel_refill("3-5",6,35,2,self.frame,lambda:self.frame,lambda:True,None,plan=p)
        self.assertTrue(check(7,[37,37]))
        self.assertFalse(check(8,[37,37]))
        self.assertFalse(check(7,[37,35]))
        self.assertFalse(check(6,[37,37]))

    def test_dragon_claw_steers_away_from_melee_carry_when_frontliner_available(self):
        p = self.plan
        q,s,k = (903,342),(963,573),(698,559)
        p.roles = {q:"姬亞娜",s:"賽特",k:"卡爾瑟斯"}
        p.formation_coach = SimpleNamespace(primary={"carry":"姬亞娜","tank":"古拉格斯"})
        self.assertEqual(p.gear_holders("龍之爪",[q,s,k]), [s])
        self.assertIn(q,p.gear_holders("無盡之刃",[q,s,k]))
        self.assertEqual(p.gear_holders("龍之爪",[q,k]), [q])
        self.assertEqual(p.gear_holders("日炎斗篷",[k]), [])
        with patch.object(p,"components",return_value=[(2,(32,330)),(2,(32,383))]):
            self.assertEqual(p.equip(self.frame,[q,s,k])[2],(s[0],s[1]+48))

    def test_damage_item_waits_when_only_frontliners_are_known(self):
        p = self.plan
        b, e, k = (903,342), (963,573), (698,559)
        p.roles = {b:"布郎姆", e:"伊莉絲", k:"卡桑帝"}
        p.formation_coach = SimpleNamespace(primary={"carry":"燼", "tank":"瑟雷西"})
        self.assertEqual(p.gear_holders("海妖之怒", [b,e,k]), [])
        p.roles[k] = "葛雷夫"
        self.assertEqual(p.gear_holders("海妖之怒", [b,e,k]), [k])

    def test_two_identical_missed_bars_are_not_a_population_gap(self):
        action = ("BENCH",(408,737),(836,635),1)
        with patch.object(board,"roster",return_value=([(907,340)],[(408,690)])):
            self.assertTrue(self.plan.drag_ready(action,self.frame,self.frame))
            blue = self.frame.copy()
            blue[230:300,750:800] = blue[230:300,1075:1100] = (245,145,60)
            self.assertTrue(self.plan.drag_ready(action,blue,self.frame))
            self.assertFalse(self.plan.drag_ready(action,blue,blue))
            blue[230:300,1075:1100] = (0,0,230)
            self.assertFalse(board.has_space(blue))

    def test_upgrade_requires_verified_craft_and_allows_full_holder(self):
        p = self.plan
        info = p.classify_special_tooltip([("傑作升級道具",None,.96)])
        self.assertEqual(info['kind'],'masterwork')
        bad = [("作升級道具",None,.94)]
        self.assertEqual(p.classify_special_tooltip(bad,icon=np.zeros(108))['kind'],'unknown')
        with patch.object(p,"upgrade_icon",return_value=True):
            self.assertEqual(p.classify_special_tooltip(bad,icon=np.ones(108)),info)
        pos = (1097,556)
        p.roles[pos] = "拉克絲"
        self.assertIsNone(p.pick_special_target(info,[pos]))
        for item in ("精進之矛","黑魔禁書","打手連枷"):
            p.record_completed_item(pos,item)
        self.assertEqual(p.pick_special_target(info,[pos]),pos)
        p.upgrade_holder = ("5-5",pos,"拉克絲","聖光精進之矛")
        self.assertIsNone(p.returned_upgrade("聖光黑魔禁書",[pos]))
        self.assertTrue(p.equipment_full(pos))
        self.assertEqual(p.returned_upgrade("聖光精進之矛",[pos]),pos)
        self.assertFalse(p.equipment_full(pos))
        self.assertIsNone(p.returned_upgrade("聖光精進之矛",[pos]))
        self.assertEqual(p.memory.lookup(pos,True,"拉克絲").gear,("黑魔禁書","打手連枷"))

    def test_short_armory_only_when_upgrading_known_radiants(self):
        def row(text,x,y):
            return ([[x,y]]*4,text,.93)
        rows = [row("擇一",670,8),row("聖光皇冠守衛",670,144)]
        args = (self.frame,lambda _: (rows,None),self.plan.guide)
        self.assertIsNone(board.anvil_choice(*args))
        self.assertEqual(board.anvil_choice(*args,masterwork=True)[0][0],"聖光皇冠守衛")
        rows[1] = row("皇冠守衛",670,144)
        self.assertIsNone(board.anvil_choice(*args,masterwork=True))
