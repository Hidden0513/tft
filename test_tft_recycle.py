"""裝備交接離線測試。所有畫面與輸入都是模擬資料。"""
import tempfile
import unittest

import tft_runtime
import cv2
import numpy as np

from tft_board import BoardPlan, roster
from tft_recycle import RecycleTrial, returned, recipient_score, disposable, one_star, similarity, locate_equipped


class RecycleTests(unittest.TestCase):
    def setUp(self):
        self.plan = BoardPlan(0)
        self.plan.targets={"凱爾"}
        self.plan.known={408:"法洛士"}
        self.plan.roles={(573,570):"尤娜拉"}
        self.frame=np.zeros((1057,1920,3),np.uint8)
        for x,y in ((573,570),(408,708),(531,705),(654,713)):
            self.frame[y-2:y+3,x-31:x+31]=(0,220,0)
        small=np.random.default_rng(31).integers(0,256,(6,6,3),dtype=np.uint8)
        self.icon=cv2.resize(small,(30,30))
        self.frame[527:557,17:47]=self.icon

    def test_return_requires_correct_icon_and_increase(self):
        before=self.frame.copy()
        before[527:557,17:47]=0
        self.assertEqual(returned(before,self.frame,self.icon),542)
        self.assertIsNone(returned(self.frame,self.frame,self.icon))
        self.assertIsNone(returned(before,self.frame,255-self.icon))
        before[580:610,17:47]=self.icon
        self.assertIsNone(returned(before,self.frame,self.icon))

    def test_hold_and_role(self):
        self.assertGreater(recipient_score(self.plan,"尤娜拉",1),0)
        self.assertEqual(recipient_score(self.plan,"尤娜拉",3),0)
        self.assertTrue(disposable(self.plan,"法洛士"))
        self.plan.known[531]="法洛士"
        self.assertFalse(disposable(self.plan,"法洛士"))
        self.assertFalse(disposable(self.plan,"凱爾"))
        self.assertFalse(one_star(self.frame))
        self.assertEqual(similarity(self.icon,np.zeros((48,48,3),np.uint8)),0)

    def test_prefer_shooter_and_tank(self):
        self.plan.labels={"尤娜拉":"物攻射手","法洛士":"物攻法師","歐拉夫":"物攻坦克","賽特":"物攻鬥士"}
        self.assertGreater(recipient_score(self.plan,"尤娜拉",1),recipient_score(self.plan,"法洛士",1))
        self.assertGreater(recipient_score(self.plan,"歐拉夫",2),recipient_score(self.plan,"賽特",2))

    def test_normal_sale_skips_staging(self):
        before=self.frame.copy()
        before[527:557,17:47]=0
        panel=np.zeros_like(self.frame)
        self.plan.components=lambda frame:[(1,(32,542))]
        self.assertIsNone(RecycleTrial.from_sale(self.plan,panel,before,self.frame))
        panel[534:582,1707:1755]=cv2.resize(self.icon,(48,48))
        job=RecycleTrial.from_sale(self.plan,panel,before,self.frame)
        self.assertEqual(job.state,"target")
        self.assertEqual(job.kind,1)
        self.assertIsNone(RecycleTrial.from_sale(self.plan,panel,self.frame,self.frame))
        panel[534:582,1778:1826]=cv2.resize(self.icon,(48,48))
        self.assertIsNone(RecycleTrial.from_sale(self.plan,panel,before,self.frame))

    def test_equipped_raised_bar(self):
        self.frame[706:711,377:439]=0
        self.frame[660:665,383:445]=(0,220,0)
        self.assertIn((414,662),roster(self.frame)[1])
        self.assertEqual(self.simulate(existing=True),("done",["sell","give"]))

    def test_relocate_only_unique_icon(self):
        board=[(909,360),(831,553)]
        self.assertIsNone(locate_equipped(self.frame,board,self.icon))
        for index,(x,y) in enumerate(reversed(board)):
            self.frame[y+13:y+31,x-37:x-19]=cv2.resize(self.icon,(18,18))
            self.assertEqual(locate_equipped(self.frame,board,self.icon),None if index else (831,553))

    def simulate(self,allow_equip=True,allow_sell=True,accept=True,existing=False):
        with tempfile.TemporaryDirectory() as root:
            trial=RecycleTrial(root)
            trial.log=lambda *_:None
            if existing:
                trial.equipped_only=True
                self.plan.held["法洛士"]=(1,self.icon)
                self.frame[527:557,17:47]=0
                self.plan.known={414:"法洛士"}
            self.plan.components=lambda frame:[(1,(32,542))]
            events=[]
            def inspect(x,y,field):
                inspect.panel=np.zeros_like(self.frame)
                inspect.panel[191,1802]=(27,86,160)
                if (not field and (existing or events==["hold"]) and allow_equip) or (field and "give" in events and accept):
                    inspect.panel[534:582,1707:1755]=cv2.resize(self.icon,(48,48))
                return "尤娜拉" if field else "法洛士"
            def drag(src,dest):
                events.append("hold" if dest[0]==408 else "give")
                self.frame[527:557,17:47]=0
            def sell(pos):
                events.append("sell")
                if allow_sell:
                    self.frame[650:723,370:450]=0
                    self.frame[527:557,17:47]=self.icon
                return True
            used=[]
            for _ in range(7):
                trial.run(self.plan,"2-6",self.frame.copy(),used,inspect,lambda:self.frame.copy(),
                          lambda *_:True,drag,sell,lambda *_:None)
            return trial.state,events

    def test_full_transfer_once(self):
        self.assertEqual(self.simulate(),("done",["hold","sell","give"]))

    def test_no_item_no_sale(self):
        self.assertEqual(self.simulate(allow_equip=False),("stop",["hold"]))

    def test_no_sale_no_drag(self):
        self.assertEqual(self.simulate(allow_sell=False),("stop",["hold","sell"]))

    def test_no_proof_if_destination_empty(self):
        self.assertEqual(self.simulate(accept=False),("stop",["hold","sell","give"]))
