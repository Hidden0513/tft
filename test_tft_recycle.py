"""裝備交接離線測試。所有畫面與輸入都是模擬資料。"""
import tempfile
import unittest

import tft_runtime
import cv2
import numpy as np

from tft_board import BoardPlan, roster
from tft_recycle import ITEMS, RecycleTrial, returned, recipient_score, disposable, one_star, similarity, locate_equipped


class RecycleTests(unittest.TestCase):
    def craft_setup(self):
        from tft_unit_memory import Evidence
        from tft_five_routes import FiveCoach
        from tft_ppo_env import Shared
        from tft_recycle import recovery_candidate
        coach = FiveCoach(Shared().catalog)
        coach.primary = next(r for r in coach.routes if r["name"] == "迅捷凱爾")
        coach.bind(self.plan)
        self.plan.known = {408:"伊莉絲",531:"路西恩",654:"巴德"}
        self.plan.roles = {(573,570):"洛克"}
        for x in range(680,1390,110):
            self.frame[568:573,x-31:x+31] = (0,220,0)
        self.frame[527:557,17:47] = 0
        self.plan.memory.put((408,708),False,Evidence("伊莉絲",1,"badge",
                             gear=("死亡之帽",),gear_source="verified"))
        return lambda: recovery_candidate(self.plan,*roster(self.frame),8)

    def test_protect_pairs_core_high_star_and_unknown_bench(self):
        from dataclasses import replace
        choose = self.craft_setup()
        self.assertEqual(choose()[1:],("伊莉絲","死亡之帽",(573,570),"洛克"))
        self.plan.known[531] = "伊莉絲"
        self.assertIsNone(choose())
        del self.plan.known[531]
        self.assertIsNone(choose())
        self.plan.known[531] = "路西恩"
        self.plan.targets.add("伊莉絲")
        self.assertIsNone(choose())
        self.plan.targets.clear()
        rec = self.plan.memory.lookup((408,708),False,"伊莉絲")
        for change in (dict(star=2),dict(candidate=2),dict(gear_source=""),
                       dict(gear=("死亡之帽","嗜血者")),dict(part="反曲弓")):
            self.plan.memory.put((408,708),False,replace(rec,**change))
            self.assertIsNone(choose())
        self.plan.memory.put((408,708),False,rec)
        self.plan.equipment_slots[(573,570)] = 3
        self.assertIsNone(choose())

    def recover(self, failure=""):
        from tft_recycle import recover_craft
        from pc_tft_fly_v3_yolo import confirm_bench_sale
        choice = self.craft_setup()()
        events, used = [], []
        def inspect(x,y,field=False,verify_only=False):
            self.assertTrue(verify_only)
            inspect.panel = np.zeros_like(self.frame)
            if failure != "star":
                inspect.panel[191,1802] = (27,86,160)
            if failure == "two" and not field:
                self.plan.panel_star = ("伊莉絲",2)
            if not field or ("give" in events and failure != "verify"):
                inspect.panel[534:582,1707:1755] = cv2.resize(self.icon,(48,48))
            if field:
                return "洛克" if failure != "wrong" else "斯溫"
            return "伊莉絲"
        def sell(pos):
            events.append("sell")
            if failure != "sale":
                self.frame[650:723,370:450] = 0
            self.frame[527:557,17:47] = self.icon if failure != "icon" else 255-self.icon
            return True
        def handoff(src,dst):
            self.assertEqual((src,dst),((32,542),(573,618)))
            events.append("give")
            self.frame[527:557,17:47] = 0
        args = (self.plan, choice, "5-2", used, inspect, self.frame.copy, lambda *_:True,
                sell, handoff, events.append, confirm_bench_sale)
        outcome = recover_craft(*args)
        self.assertIsNone(recover_craft(*args))
        gear = self.plan.memory.lookup((573,570),True,"洛克").gear
        self.assertEqual(gear,("死亡之帽",) if outcome else ())
        return events

    def test_live_craft_from_reserve_verified_once(self):
        self.assertEqual(self.recover(),["sell","伊莉絲","give"])

    def test_failed_handoff_never_retries_sale_or_credits_gear(self):
        for failure, expected in (("wrong",[]),("star",[]),("two",[]),("sale",["sell"]),
                                  ("icon",["sell","伊莉絲"]),("verify",["sell","伊莉絲","give"])):
            with self.subTest(failure):
                self.setUp()
                self.assertEqual(self.recover(failure),expected)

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
            def inspect(x,y,field=False,verify_only=False):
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

    def test_verify_fallback_when_board_bar_shifts(self):
        # 裝備戴上後場上血條消失（上移），verify 備援應以 4 參數呼叫 inspect 並成功驗證
        trial = RecycleTrial(None)
        trial.log = lambda *_: None
        trial.state = "verify"
        trial.kind = 1
        trial.dest = (573, 570)
        trial.recipient = "尤娜拉"
        trial.ref = self.icon.copy()
        trial.before = self.frame.copy()
        trial.before[527:557, 17:47] = 0
        after_frame = self.frame.copy()
        after_frame[527:557, 17:47] = 0
        # 清除原格血條以觸發 verify 備援分支，並在另一格保留至少一隻友軍讓 board 非空
        after_frame[568:573, 542:604] = 0
        after_frame[400:405, 900:962] = (0, 220, 0)
        calls = []

        def inspect(x, y, field=False, verify_only=False):
            calls.append((x, y, field, verify_only))
            inspect.panel = np.zeros_like(self.frame)
            inspect.panel[534:582, 1707:1755] = cv2.resize(self.icon, (48, 48))
            return "尤娜拉"

        trial.run(self.plan, "3-2", after_frame, [], inspect, lambda: after_frame.copy(),
                  lambda *_: True, lambda *_: None, lambda *_: True, lambda *_: None)
        self.assertEqual(trial.state, "done")
        self.assertTrue(any(v for _, _, _, v in calls))

    def test_eight_component_recipient_scoring(self):
        self.assertEqual(set(ITEMS.keys()), {1, 2, 3, 4, 5, 6, 7, 8})
        self.plan.labels = {"尤娜拉": "物攻射手", "拉克絲": "魔攻法師", "歐拉夫": "物攻坦克", "賽特": "物攻鬥士"}
        # 魔棒(5) / 水滴(6) 優先魔攻法師勝過物攻射手
        self.assertGreater(recipient_score(self.plan, "拉克絲", 5), recipient_score(self.plan, "尤娜拉", 5))
        self.assertGreater(recipient_score(self.plan, "拉克絲", 6), recipient_score(self.plan, "尤娜拉", 6))
        # 巨人腰帶(7) 優先坦克且不給無推薦之遠程
        self.assertGreater(recipient_score(self.plan, "歐拉夫", 7), recipient_score(self.plan, "賽特", 7))
        self.assertEqual(recipient_score(self.plan, "尤娜拉", 7), 0)
        # 暴風之劍(4) / 格鬥手套(8) 給遠程輸出正分
        self.assertGreater(recipient_score(self.plan, "尤娜拉", 4), 0)
        self.assertGreater(recipient_score(self.plan, "尤娜拉", 8), 0)
