"""離線測試。只使用陣列與本機分類器，不送出鍵鼠輸入。"""
import unittest
import tft_runtime
import numpy as np
from tft_board import BoardPlan, preparation, has_space, find_anvil, anvil_choice, roster
from tft_orbs import ROOT, OrbDetector, crossing


class BoardTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((1057,1920,3), 65, np.uint8)
        for x in (620, 850, 1075):
            self.frame[577:582, x:x+62] = (0,200,0)
        self.plan = BoardPlan(0)

    def test_no_bench_in_combat(self):
        self.assertFalse(preparation(self.frame))
        self.assertIsNone(self.plan.plan(self.frame, 4, []))

    def test_nine_bars_with_gaps_and_sprites(self):
        for i,y in enumerate((707,684,707,706,690,685,692,712,685)):
            x=377+121*i
            self.frame[y:y+5,x:x+62]=(0,230,0)
            self.frame[y:y+5,x+13:x+19]=0
            self.frame[y-6:y+9,x+24:x+28]=(0,220,0)
        self.assertEqual(len(roster(self.frame)[1]),9)
        self.plan.observe(self.frame)
        self.plan.targets={"婕莉"}
        self.plan.known={408:"莉莉亞"}
        self.assertEqual(self.plan.replaceable(self.frame,[],0,True),(408,757,"莉莉亞"))
        self.assertFalse(self.plan.verify_sale(self.frame,408))
        after=self.frame.copy()
        after[660:740,370:450]=0
        after[421:451:2,17:47]=255
        self.assertTrue(self.plan.verify_sale(after,408))
        self.assertFalse(self.plan.verify_sale(after,529))
        self.assertEqual(self.plan.returned_slots(self.frame,after),[4])
        self.assertIsNone(self.plan.replaceable(after,[],0,True))

    def test_inspect_again_when_slot_reused(self):
        self.assertEqual(self.plan.next_inspection([(408,700)],"2-5"),(408,700))
        self.assertIsNone(self.plan.next_inspection([(399,702)],"2-5"))
        self.assertEqual(self.plan.next_inspection([(399,702)],"2-6"),(399,702))

    def test_wide_bar_needs_dark_edges(self):
        self.frame[711:716,1218:1298]=(0,235,0)
        self.assertEqual(len(roster(self.frame)[1]),1)
        self.frame[716:721,1218:1298]=(120,120,120)
        self.assertFalse(roster(self.frame)[1])

    def test_combat_does_not_clear_full_bench(self):
        for x in range(377,1457,121):
            self.frame[705:710,x:x+62]=(0,215,0)
        self.assertTrue(self.plan.observe(self.frame,"3-1"))
        self.plan.known[408]="伊莉絲"
        faded=self.frame.copy()
        faded[660:740,:1300]=0
        for stage in ("3-1","3-1","3-2"):
            self.assertFalse(self.plan.observe(faded,stage))
            self.assertTrue(self.plan.blocked)
            self.assertEqual(self.plan.capacity,9)
            self.assertEqual(self.plan.known[408],"伊莉絲")
        self.assertTrue(self.plan.observe(self.frame,"3-2"))

    def test_anvil(self):
        import cv2
        self.assertIsNone(find_anvil(self.frame))
        icon = cv2.imread(str(ROOT / "anvil_sample.png"))
        self.frame[699:805,499:588] = icon
        self.assertEqual(find_anvil(self.frame),(542,752))
        self.frame[750:805,499:588] = 0
        self.assertIsNone(find_anvil(self.frame))

    def test_capacity(self):
        self.frame[706:711,400:462] = (0,200,0)
        self.assertTrue(preparation(self.frame))
        self.assertFalse(has_space(self.frame))
        self.assertIsNone(self.plan.plan(self.frame,4,[]))
        self.plan.roles[(651,579)] = "法洛士"
        self.assertIsNone(self.plan.plan(self.frame,4,[]))
        self.plan.roles[(651,579)] = "伊莉絲"
        self.assertEqual(self.plan.plan(self.frame,4,[])[0], "POSITION")
        for x in (918,1060):
            self.frame[240:288,x:x+25] = (245,145,60)
        self.assertTrue(has_space(self.frame))
        self.assertEqual(self.plan.plan(self.frame,4,[])[0], "BENCH")

    def test_crossing(self):
        ball = (.5, 500/1057, .95)
        start,end = crossing(self.frame,ball)
        self.assertEqual(tuple((a+b)//2 for a,b in zip(start,end)), (960,500))
        self.assertNotEqual(start,end)
        self.assertFalse(crossing(self.frame,(.1,.1,.9)))

    def test_anvil_choice(self):
        words = ["皇冠守衡", "海妖之怒", "巨人毅手", "最後耳語", "好者鐘甲"]
        def row(text,x,y):
            return ([[x,y]]*4,text,.93)
        rows = [row("摔一",670,8)]+[row(t,200+i*236,144) for i,t in enumerate(words)]
        item,_ = anvil_choice(self.frame,lambda _: (rows,None))
        self.assertEqual(item[0],"巨人殺手")
        self.assertIsNone(anvil_choice(self.frame,lambda _: (rows[1:],None)))
        components = [rows[0]]+[row(t,222+300*i,144) for i,t in enumerate(["鎖子甲","反曲弓","巨型魔棒","女神之淚"])]
        item,_ = anvil_choice(self.frame,lambda _: (components,None))
        self.assertEqual(item[0],"反曲弓")

    @unittest.skipUnless((ROOT/"orb_examples.npz").exists(), "需本機晶球訓練樣本")
    def test_orbs(self):
        with np.load(ROOT / "orb_examples.npz") as data:
            points = [(621,165),(988,180),(1308,507),(702,550)]
            for (x,y), tile in zip(points,data["pos"]):
                self.frame[y-38:y+38,x-38:x+38] = tile
        hits = OrbDetector().find(self.frame)
        self.assertEqual(len(hits),4)
        for x,y in points:
            self.assertTrue(any(abs(u*1920-x)<10 and abs(v*1057-y)<10 for u,v,_ in hits))
        self.assertFalse(preparation(self.frame))


if __name__ == "__main__":
    unittest.main()
