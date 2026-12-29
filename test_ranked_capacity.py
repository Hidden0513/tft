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
