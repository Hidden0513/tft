import unittest
import tft_runtime
import numpy as np
from tft_auto_queue import NormalSession, end_dialog, observe_lobby, normal_results
from tft_board import canonical, correct_teams, BoardPlan, roster
from tft_orbs import coins, ROOT


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.s = NormalSession()
        self.t = 0

    def click(self,page,button):
        for i in range(2):
            self.t += 5
            act = self.s.arm(page,{button:(42,51)},{"width":2560},self.t)
            if i==0:
                self.assertIsNone(act)
        if act:
            self.s.sent(act[0],self.t)
            return act[0]

    def test_standalone_card_labels_near_left_edge(self):
        from unittest.mock import patch
        from tft_auto_queue import observe_mode_cards
        frame = np.zeros((1440, 2560, 3), np.uint8)
        frame[650:670, 907:946] = 1
        frame[1130:1150, 907:980] = 2

        def read(engine, crop):
            labels = []
            for marker, name in [(1, "一般"), (2, "雙人搭檔")]:
                y, x = np.where(crop[:, :, 0] == marker)
                if len(x) and x.min() > 0:
                    labels.append((name, np.array([[x.mean(), y.mean()]]), .95))
            return labels

        with patch("tft_auto_queue.read_ocr", side_effect=read):
            cards = observe_mode_cards(frame, None)
            self.assertIn("一般", cards)
            self.assertNotIn("積分對戰", cards)
            self.assertLess(abs(cards["一般"][0] - 926), 2)
            frame[1130:1150] = 0
            self.assertEqual(observe_mode_cards(frame, None), {})

    def test_two_games(self):
        for n in (1,2):
            self.assertEqual(self.click("TFT 首頁","遊玩"),"遊玩")
            self.assertEqual(self.click("TFT 模式選擇","一般"),"一般")
            self.assertEqual(self.click("TFT 一般對戰配對大廳","開始"),"開始")
            self.assertEqual(self.click("TFT 配對確認","接受"),"接受")
            self.assertEqual(self.s.stage("1-1"),"new")
            self.assertEqual(self.s.stage("1-1"),"active")
            self.assertEqual(self.s.games,n)
            self.assertEqual(self.click("TFT 完賽","現在離開"),"現在離開")
            self.assertIsNone(self.s.stage("3-5"))

    def test_excludes_other_modes(self):
        self.assertIsNone(self.click("TFT 模式選擇","積分對戰"))
        self.assertIsNone(self.click("TFT 積分對戰配對大廳","開始"))
        self.assertIsNone(self.click("TFT 配對確認","接受"))
        self.assertIsNone(self.s.stage("1-1"))

    def test_mid_queue_and_mid_match_takeover(self):
        # 情況 1：啟動時已在一般對戰配對中（計時器），應切換 queued 並接受配對
        s1 = NormalSession()
        s1.arm("TFT 一般對戰配對中", {}, {"width": 1920}, 1.0)
        self.assertEqual(s1.state, "queued")
        self.s = s1
        self.assertEqual(self.click("TFT 配對確認", "接受"), "接受")
        self.assertEqual(s1.stage("1-1"), "new")

        # 情況 2：啟動時已彈出配對確認，可直接點接受並進場
        s2 = NormalSession()
        self.s = s2
        self.assertEqual(self.click("TFT 配對確認", "接受"), "接受")
        self.assertEqual(s2.state, "queued")
        self.assertEqual(s2.stage("1-1"), "new")

        # 情況 3：未帶 --resume-stage 直接於對局中啟動，可自動接管並於完賽離場
        s3 = NormalSession()
        self.assertEqual(s3.stage("3-2"), "new")
        self.assertEqual(s3.stage("3-2"), "active")
        self.s = s3
        self.assertEqual(self.click("TFT 完賽", "現在離開"), "現在離開")

    def test_normal_results(self):
        frame = np.zeros((1417,2560,3),np.uint8)
        def row(text):
            return ([[180,68]]*4,text,.94)
        mode = "一般對戰"
        def ocr(tile):
            return ([row("再來一場")] if tile.shape[0]==156 else [row(mode),row("第7名")]),None
        page,_,buttons,rank = normal_results(frame,ocr)
        self.assertEqual(rank,7)
        self.assertEqual(self.click(page,"再來一場"),"再來一場")
        self.assertEqual(self.s.state,"queued")
        mode = "積分對戰"
        self.assertIsNone(normal_results(frame,ocr))

    def test_result(self):
        rows = [([[166,280]]*4,"現在離開",.95)]
        frame = np.zeros((1000,1000,3),np.uint8)
        self.assertFalse(end_dialog(frame,lambda _:(rows,None)))
        rows.append(([[166,180]]*4,"第7名",.96))
        self.assertEqual(end_dialog(frame,lambda _:(rows,None)),{"現在離開":(496,460)})

    def test_found_punctuation(self):
        rows = [([[512,310]]*4,"已找到對",.87),([[511,505]]*4,"接受！",.98)]
        page,_,buttons,_ = observe_lobby(np.full((800,1200,3),135,np.uint8),lambda _:(rows,None))
        self.assertEqual(page,"TFT 配對確認")
        self.assertEqual(buttons["接受"],(511,505))


class GameplayTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1057,1920,3),np.uint8)
        self.frame[550:555,775:837]=(0,230,0)
        self.frame[250:255,740:802]=(0,0,235)
        self.plan = BoardPlan(0)

    def test_teams(self):
        ally,enemy = (806/1920,608/1057,.67),(771/1920,301/1057,.85)
        dets = dict(my_unit=[enemy],enemy_unit=[ally])
        correct_teams(self.frame,dets)
        self.assertEqual(dets,dict(my_unit=[ally],enemy_unit=[enemy]))

    def test_coin_on_board_and_edges(self):
        import cv2
        for num,x,y in [(127,605,272),(128,606,270),(129,570,294)]:
            image = cv2.imread(str(ROOT / f"tft_yolo_dataset/raw_images/tft_{num:04d}_manual.jpg"))
            self.assertIsNotNone(image)
            for img in (image,canonical(image)):
                pts = coins(img)
                self.assertEqual(len(pts),1)
                self.assertLess(abs(pts[0][0]*1280-x),6)
                self.assertLess(abs(pts[0][1]*720-y),6)
        self.frame[200:255,70:105]=(0,255,255)
        self.frame[910:960,860:890]=(0,255,255)
        self.assertFalse(coins(self.frame))

    def test_scaled_board(self):
        import cv2
        large = cv2.resize(self.frame,(2560,1417))
        self.assertEqual(len(roster(canonical(large))[0]),1)

    def test_full_bench(self):
        for x in range(375,1455,120):
            self.frame[705:710,x:x+62]=(0,220,0)
        plan = self.plan
        plan.observe(self.frame)
        self.assertEqual(plan.capacity,9)
        plan.targets={"法洛士"}
        self.assertIsNone(plan.replaceable(self.frame,["法洛士"],40))
        plan.known[406]="塔里克"
        self.assertIsNone(plan.replaceable(self.frame,["伊莉絲"],40))
        self.assertEqual(plan.replaceable(self.frame,["法洛士"],40),(406,755,"塔里克"))
        plan.targets.add("塔里克")
        self.assertIsNone(plan.replaceable(self.frame,["法洛士"],40))

    def test_pair_on_same_unit(self):
        self.frame[400:405,920:982]=(0,220,0)
        self.frame[705:710,400:462]=(0,220,0)
        parts = [(3,(32,277)),(2,(32,330))]
        plan = self.plan
        plan.components = lambda _:parts
        first = plan.plan(self.frame,2,[])
        self.assertEqual(first[3][-1],"石像鬼磐核")
        self.assertFalse(plan.verify(first,self.frame))
        parts.pop(0)
        self.assertTrue(plan.verify(first,self.frame))
        second = plan.plan(self.frame,2,["EQUIP"])
        self.assertEqual(first[2],second[2])
        parts.clear()
        self.assertTrue(plan.verify(second,self.frame))
        self.assertIsNone(plan.pending_pair)
