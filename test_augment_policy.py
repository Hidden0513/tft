"""Offline regression checks on the saved augment policy."""
import unittest

from tft_augment_policy import (Position, CARDS, CLEAR, FULL, TWIN, BOX, HOLD,
                                canonical, decide, defer_purchase)
from tft_ppo_env import Shared, MAX_LEVEL, A_SELL_BENCH, A_BUY, UnitState
from eval_augment_policy import Game

BALANCED = ["伊莉絲","雷尼克頓","希格斯","凱莎","妮可"]
MELEE = ["伊莉絲","歐拉夫","賽特","卡桑帝","莉莉亞"]


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()

    def position(self,names=BALANCED,**changes):
        r = dict(stage="3-2",level=5,hp=80,gold=10,xp=2,bench=[],
                 board=[[n,1,0] for n in names],core=[],opponent=35,bought=[],
                 shop=["卡特蓮娜","歐拉夫",None,None,None],actions=0,streak=0,sells=0)
        r.update(changes)
        return Position(r,self.shared.catalog)

    def test_covered_and_unknown(self):
        self.assertTrue(all(canonical(t)==t for t in CARDS))
        self.assertEqual(canonical("特性參天 I"),"特性參天")
        for t in ("複製","未知","稜鏡票券"):
            self.assertIsNone(decide(self.position(),[TWIN,t,BOX]))
        self.assertIsNone(decide(self.position(bench=None),[TWIN]))
        self.assertIsNone(decide(self.position(hp=None),[CLEAR]))
        self.assertIsNone(decide(self.position(),[CLEAR,TWIN],held=True))

    def test_board_changes_choice(self):
        offer = [TWIN,BOX,"特性參天"]
        self.assertEqual(decide(self.position(),offer).card,TWIN)
        self.assertEqual(decide(self.position(MELEE),offer).card,BOX)
        self.assertEqual(decide(self.position(),offer[::-1]).card,TWIN)

    def test_health_changes_choice(self):
        offer = ["避險基金",HOLD,"特性參天III"]
        self.assertEqual(decide(self.position(hp=92),offer).card,"避險基金")
        self.assertEqual(decide(self.position(hp=12),offer).card,HOLD)

    def test_no_unsafe_sale(self):
        for u in (["卡特蓮娜",2,0],["卡特蓮娜",1,1],["希格斯",1,0]):
            self.assertFalse(decide(self.position(bench=[u]),[CLEAR],held=True).changed)
        spare = ["卡特蓮娜",1,0]
        for updates in (dict(core=[spare[0]]),dict(bought=[spare[0]]),
                        dict(actions=29),dict(sells=3),dict(level=MAX_LEVEL)):
            pos = self.position(bench=[spare],**updates)
            self.assertFalse(decide(pos,[CLEAR],held=True).changed)
        self.assertFalse(decide(self.position(bench=[spare,spare]),[CLEAR],held=True).changed)
        self.assertEqual(decide(self.position(bench=[spare]),[CLEAR],held=True).actions,(A_SELL_BENCH,))

    def test_spare_slot_uses_autofill(self):
        p = self.position(bench=[["卡特蓮娜",1,0]],level=6)
        self.assertEqual(len(p.bench),0)
        self.assertFalse(decide(p,[CLEAR],held=True).changed)

    def test_empty_bench_prebuy(self):
        self.assertTrue(defer_purchase(self.position(),0))
        for mods in (dict(core=["卡特蓮娜"]),dict(shop=["伊莉絲"]),dict(level=6),
                     dict(shop=[None]),dict(bench=[["歐拉夫",1,0]])):
            self.assertFalse(defer_purchase(self.position(**mods),0))

    def test_full_bench_avoids_merges(self):
        bench = [[n,1,0] for n in list(self.shared.catalog.champs)[4:12]]
        pos = self.position(bench=bench,shop=["卡特蓮娜"])
        self.assertEqual(decide(pos,[FULL],held=True).actions,(A_BUY,))
        for mods in (dict(gold=0),dict(level=6),dict(actions=29)):
            p = self.position(bench=bench,**mods)
            self.assertFalse(decide(p,[FULL],held=True).changed)
        p = self.position(bench=[["伊莉絲",1,0]]+bench[:7],shop=["伊莉絲"])
        self.assertFalse(decide(p,[FULL],held=True).changed)

    def test_formation(self):
        p = self.position(BALANCED[:2]+["歐拉夫","妮可","凱莎"])
        a = decide(p,[TWIN],held=True)
        self.assertEqual((len(a.front),a.moved),(2,1))
        self.assertFalse(decide(self.position(),[TWIN],held=True).changed)

    def test_real_env_sale_and_xp(self):
        e = Game(self.shared,551,(CLEAR,),(2,1),True)
        e.card = CLEAR
        e.major,e.minor,e.level,e.xp = 2,1,5,0
        e.is_pve = e.is_carousel = False
        e.board = tuple(UnitState(n) for n in BALANCED)
        e.bench = (UnitState("卡特蓮娜"),)
        e.locked = None
        e.gold = 10
        e.finish_planning()
        self.assertFalse(e.bench)
        self.assertEqual(e.gold,11)
        e._begin_next_stage()
        self.assertEqual(e.stats["xp"],3)

    def test_no_pve_xp(self):
        e = Game(self.shared,552,(CLEAR,),(2,1),True)
        e.card = CLEAR
        e.is_pve = True
        e._begin_next_stage()
        self.assertEqual(e.stats["xp"],0)


if __name__ == "__main__":
    unittest.main()
