import unittest
from types import SimpleNamespace
from unittest.mock import patch
import tft_runtime
import numpy as np
from tft_board import read_level_xp
from tft_evaluator import Catalog, GameState, UnitState
from tft_live_bridge import LiveCommanderBridge
from tft_level_prior import configure_xp, preference, board_context
from tft_flylock_ui import extra_orb_boxes


class LevelTest(unittest.TestCase):
    def setUp(self):
        self.cat = Catalog.from_source_file()
        configure_xp(self.cat)

    def test_cost_and_ocr(self):
        self.assertEqual([self.cat.xp_needed(n) for n in [6,7,8,9]], [36,60,68,68])
        frame = np.zeros((1057,1920,3), np.uint8)
        with patch("tft_board.read_ocr", return_value=[("等级6", None, .91), ("6/36", None, .96)]):
            self.assertEqual(read_level_xp(frame,None), (6,6,36))
        bridge = SimpleNamespace(catalog=self.cat, last_level=6, live_xp=18)
        LiveCommanderBridge.sync_level(bridge, 6, 6, 4, 60)
        self.assertEqual(bridge.live_xp, 18)
        LiveCommanderBridge.sync_level(bridge, 6, 6, 6, 36)
        self.assertEqual(bridge.live_xp, 6)
        LiveCommanderBridge.sync_level(bridge, 6, 6, 0, 36)
        self.assertEqual(bridge.live_xp, 0)

    def test_guide_preferences(self):
        for money, expected in [(78, True), (53, False)]:
            state = GameState(stage="4-2", level=7, xp=12, gold=money, hp=61, streak=1)
            self.assertEqual(preference(state, self.cat, 48) > .5, expected)
        for streak, expected in [(2,True),(0,False)]:
            state = GameState(stage="2-1", level=3, xp=2, gold=12, hp=100, streak=streak)
            self.assertEqual(preference(state, self.cat, 4) > .5, expected)

    def test_reroll_tracks_only_supported_carry(self):
        for cost in (1,2,3):
            name = next(n for n,u in self.cat.champs.items() if u.cost==cost)
            for star, expected in [(1,0),(2,cost),(3,0)]:
                s = GameState(level=4+cost, gold=60, board=(UnitState(name,star=star,items=1),))
                self.assertEqual(board_context(s,self.cat)[1],expected)

    def test_orb_overlay_does_not_duplicate_or_mutate(self):
        detector = SimpleNamespace(find=lambda frame:[(.5625, .356,.661),(.3,.42,.43)])
        seen = []
        added = extra_orb_boxes(detector, None, seen)
        self.assertFalse(seen)
        self.assertEqual(added, [(696,232,744,280,"orb_candidate",.661)])
        self.assertEqual(extra_orb_boxes(detector,None,[(697,232,743,280,"loot_orb",.8)]),[])
