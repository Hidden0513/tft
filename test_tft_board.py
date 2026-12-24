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

    def test_full_front_row_still_places_backline_and_overflow(self):
        # 填滿前排全部 7 格（y=390 < 475）
        frame = np.full((1057, 1920, 3), 65, np.uint8)
        for x in (607, 722, 836, 957, 1080, 1195, 1305):
            frame[388:393, x-31:x+31] = (0, 220, 0)
        # 亮起缺人口藍燈 + 候補第 1 格
        for x in (918, 1060):
            frame[240:288, x:x+25] = (245, 145, 60)
        frame[706:711, 377:439] = (0, 220, 0)
        plan = BoardPlan(0)
        # 遠程候補：前排全滿時仍應正常上後排（y=635）
        plan.known[408] = "法洛士"
        act_ranged = plan.plan(frame, 8, [])
        self.assertIsNotNone(act_ranged)
        self.assertEqual(act_ranged[0], "BENCH")
        self.assertEqual(act_ranged[2][1], 635)
        # 近戰候補：前排全滿時應退至次列空位而非卡死
        plan.known[408] = "伊莉絲"
        act_melee = plan.plan(frame, 8, [])
        self.assertIsNotNone(act_melee)
        self.assertEqual(act_melee[0], "BENCH")
        self.assertIn(act_melee[2][1], (480, 555, 635))

    def test_fuzzy_shop_and_merge_buy(self):
        import pc_tft_fly_v3_yolo as main
        plan = BoardPlan(0)
        self.assertEqual(
            plan.shop(["維爾戈", "妮可", "卡特趣娜", "睿娜妲格萊斯", "1RIXZNKURO"]),
            ["維爾戈", "妮可", "卡特蓮娜", "睿娜妲．格萊斯克", ""],
        )
        # 2 字英雄不做模糊容錯，避免混淆相近字
        self.assertEqual(plan.shop(["洛可", "艾可", "", "", ""]), ["", "", "", "", ""])
        # 滿席三合一判斷
        plan.capacity = 9
        plan.blocked = True
        plan.targets = {"婕莉"}
        plan.known = {408: "布郎姆"}
        self.assertFalse(plan.can_merge_buy("布郎姆"))
        plan.roles[(957, 412)] = "布郎姆"
        self.assertTrue(plan.can_merge_buy("布郎姆"))
        valid = np.ones(15, np.float32)
        coach = np.zeros(15, np.float32)
        main.filter_shop_slots_for_match(valid, coach, ["布郎姆", "婕莉", "", "", ""], 30, 10, plan)
        self.assertEqual(valid[0], 1.0)  # 滿席仍允許買第 3 張合成
        self.assertEqual(valid[1], 0.0)  # 滿席無三合一之牌仍封鎖
        plan.merge_failed.add("布郎姆")
        self.assertFalse(plan.can_merge_buy("布郎姆"))

    def test_all_eight_components_and_dynamic_recipes(self):
        import cv2
        plan = BoardPlan(0)
        self.assertGreaterEqual(len(plan.recipes), 36)
        frame = np.zeros((1057, 1920, 3), np.uint8)
        rows = (277, 330, 383, 436, 489, 542, 595, 647, 700, 753)
        # 第 1 格放拆卸器(0)、第 2..9 格放 8 種基礎組件(1..8)、第 10 格放干擾項(9)
        for slot_y, ref_idx in zip(rows, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)):
            tile = cv2.resize(plan.refs[ref_idx].reshape(6, 6, 3).astype(np.uint8), (30, 30), interpolation=cv2.INTER_NEAREST)
            frame[slot_y-15:slot_y+15, 17:47] = tile
        found = [k for k, _ in plan.components(frame)]
        self.assertEqual(found, [1, 2, 3, 4, 5, 6, 7, 8])

        # 驗證 36 件成裝動態合成（無盡之刃 4+8、藍Buff 6+6、黑魔禁書 5+7）
        board = [(957, 410), (957, 580)]
        for parts, expect_item in (
            ([(4, (32, 277)), (8, (32, 330))], "無盡之刃"),
            ([(6, (32, 277)), (6, (32, 330))], "藍Buff"),
            ([(5, (32, 277)), (7, (32, 330))], "黑魔禁書"),
        ):
            p = BoardPlan(0)
            p.components = lambda _, pts=parts: pts
            act = p.equip(frame, board)
            self.assertIsNotNone(act)
            self.assertEqual(act[0], "EQUIP")
            self.assertEqual(act[3][3], expect_item)


if __name__ == "__main__":
    unittest.main()
