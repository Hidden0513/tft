"""Drive the live loop against an in-memory desktop. Never connect to a game or a learner."""
import contextlib
import io
import sys
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

import pc_tft_fly_v3_yolo as game
import tft_board
import tft_live_bridge
import tft_orbs


class OfflineActionFlow(unittest.TestCase):
    region = dict(left=80, top=40, width=1920, height=1057)
    old = (963, 580)
    front = (1195, 360)
    added = (720, 580)

    def setUp(self):
        self.now = 100.
        self.tick = 0
        self.fault = None
        self.stop = False
        self.events = []
        self.gold = 50
        self.level = 4
        self.panel = None
        self.looted = self.bought = self.deployed = self.swapped = self.moved = False
        self.icons = [6, 6]
        self.board = tft_board.BoardPlan(0)
        self.board.roles = {self.old:"卡桑帝", (607,335):"歐拉夫", (836,335):"妮可", (700,430):"賈克斯"}
        self.board.known = {528:"希格斯",648:"加里歐"}
        self.base = np.full((1057,1920,3), 25, np.uint8)
        for y in (10, 860, 920, 995):
            self.base[y:y+12, 280:999:4] = 210
        with np.load(game.BASE_DIR / "orb_model.npz") as refs:
            self.orb = cv2.resize(refs["refs"][0], (120,120))
        self.bridge = Mock(think_mode=True, autonomous=True, position_model=None,
                           last_level=4, live_xp=6, economy_trace="replay")
        self.bridge.think_engine.dynamic_target_sets.return_value = ({"布郎姆"},set())
        self.bridge.think_engine.memory.urgency = 1.
        self.bridge.catalog.xp_needed.return_value = 10
        self.bridge.sync_level.return_value = 4
        self.bridge.choose_board_plan.side_effect = self.plan
        self.bridge.decide_economy.side_effect = self.decide
        self.bridge.pulse.return_value = [0.]*24
        self.bridge.last_think_summary = None
        self.desktop = Mock()
        self.desktop.GetForegroundWindow.return_value = 999999
        self.desktop.GetAsyncKeyState.return_value = 0
        self.desktop.SetCursorPos.side_effect = self.cursor
        self.desktop.GetCursorPos.side_effect = self.locate
        self.desktop.mouse_event.side_effect = self.drag
        self.desktop.MapVirtualKeyW.side_effect = lambda vk, _:vk
        self.desktop.SendInput.side_effect = self.send
        self.output = io.StringIO()

    def cursor(self, x, y):
        self.xy = (x-self.region["left"],y-self.region["top"])
        return True

    def locate(self, ptr):
        ptr._obj.x = self.xy[0]+self.region["left"]
        ptr._obj.y = self.xy[1]+self.region["top"]
        return True

    def drag(self, flag, *_):
        if flag == game.MOUSEEVENTF_LEFTDOWN:
            self.source = self.xy
            return
        self.assertEqual(flag, game.MOUSEEVENTF_LEFTUP)
        self.events.append((self.source,self.xy))
        if self.source[0] == 528:
            self.deployed = True
        elif self.source[0] == 408:
            self.swapped = True
        elif self.source[0] == 32:
            self.icons.pop()
        elif self.source[0] == 963:
            self.moved = True
        else:
            self.fail(self.source)

    def send(self, count, ptr, size):
        event = ptr._obj
        if event.type == game.INPUT_KEYBOARD:
            self.assertEqual(event.union.ki.wScan, game.VK_MAP["f"])
            if event.union.ki.dwFlags & game.KEYEVENTF_KEYUP:
                self.events.append("F")
                self.gold -= 4
                self.level += 1
        elif event.union.mi.dwFlags == game.MOUSEEVENTF_RIGHTUP:
            if self.tick <= 3:
                self.events.append(("carousel",self.xy))
            elif not self.looted:
                self.events.append(("orb",self.xy))
                self.looted = True
            else:
                self.assertIn(self.xy[0], (408,963))
                self.panel = "布郎姆" if (self.xy[0] == 963) == self.swapped else "卡桑帝"
        elif event.union.mi.dwFlags == game.MOUSEEVENTF_LEFTUP:
            if self.panel:
                self.assertEqual(self.xy,(955,235))
                self.panel = None
            else:
                self.events.append(("buy",self.xy))
                if self.fault == "missed_buy":
                    self.stop = True
                    return 1
                self.bought = True
                if self.fault != "income":
                    self.gold -= 3
        return 1

    def frame(self):
        img = self.base.copy()
        if self.tick <= 3:
            img[908:1016,805:1115] = (210,145,10)
            return img
        board = [(607,335),(836,335),(700,430),self.front if self.moved else self.old]
        bench = [(648,693)]
        if self.deployed:
            board.append(self.added)
        else:
            bench.append((528,699))
            if self.bought:
                img[240:285,910:940] = img[240:285,1070:1100] = (245,145,60)
        if self.bought:
            bench.append((408,690))
        for x,y in board+bench:
            img[y-3:y+3,x-31:x+31] = (0,200,0)
        if not self.looted and not self.stop:
            img[400:520,850:970] = self.orb
        for y,kind in zip((277,330),self.icons):
            tile = self.board.refs[kind].reshape(6,6,3).astype(np.uint8)
            img[y-15:y+15,17:47] = tile.repeat(5,0).repeat(5,1)
        if not self.bought:
            img[910:,685:859:3] = 210
        else:
            img[910:,681:858] = 25
        if self.panel:
            img[32:812,1390:] = 110
        if self.changed_stage():
            img[:40,750:890] = 230
        return img

    def changed_stage(self):
        return ((self.fault == "deployed" and self.deployed)
                or (self.fault == "burst" and self.level > 4))

    def observe(self, *args, **kwargs):
        self.tick += 1
        if self.tick > 16:
            self.fail("loop stalled")
        if self.tick == 3:
            self.now += 1.1
        return "2-4" if self.tick <= 3 else "2-5", self.frame(), self.region, None

    def predict(self, images, **kwargs):
        if not isinstance(images,list):
            return [NS(boxes=[],names=[])]
        x,y = ((.611,.397) if self.tick==3 else (.5,.529))
        box = NS(cls=[0],conf=[.95],xyxy=np.array([[x-.02,y-.06,x+.02,y]])*game.YOLO_INPUT_SIZE)
        return [NS(boxes=[box],names=["carousel_unit"])]*2

    def ocr(self, tile):
        h,w = tile.shape[:2]
        labels = []
        if (h,w)==(780,530) and self.panel:
            labels = [self.panel]
        elif (h,w)==(92,400):
            xp = "2/10" if self.fault=="burst" else "6/10"
            labels = ["等級"+str(self.level), xp if self.level==4 else "0/20"]
        elif (h,w)==(90,288):
            if self.fault=="late_orb" and not self.stop:
                self.now += .9
                self.stop = True
            labels = ["2-6" if self.changed_stage() else "2-5"]
        elif h > 200 and w in (202,404) and self.tick > 3:
            labels = ["購買經驗值","重抽"]
        elif w in (98,100) and h < 100:
            labels = [str(self.gold)]
        elif 310 <= w <= 320 and h < 100 and tile.max() >= 150:
            labels = ["布郎姆"]
        box = np.array([[15,20],[115,20],[115,50],[15,50]])
        return [(box,label,.99) for label in labels], None

    def decide(self, board, img, shop, gold, lv, used, **kwargs):
        code = "F_LEVEL" if self.bought else "SHOP_2"
        if not self.bought:
            self.assertEqual(shop[1], "布郎姆")
        return NS(act_code=code, sell_target=None, summary=code, neural_24=[0.]*24,
                  level_clicks=2 if self.fault=="burst" else 1)

    def plan(self, board, img, level, used, **kwargs):
        if self.level < 5:
            return None
        self.assertEqual(level,5)
        if not self.deployed:
            self.assertEqual(board.known[408], "布郎姆")
            return ("BENCH",(528,746),(720,635),4)
        if not self.swapped:
            self.assertEqual(board.roles[self.added],"希格斯")
            return ("SWAP",(408,737),(963,628),(self.old,408,"布郎姆","卡桑帝"))
        if len(self.icons)==1 and not self.moved:
            self.assertEqual(board.pending_pair[1], self.old)
            return ("POSITION",(963,628),(1195,410),2)
        pos = self.front if self.moved else self.old
        self.assertEqual(board.roles[pos],"布郎姆")
        return board.equip(img,[pos])

    def run_loop(self):
        # Replace desktop, model, clock and process boundaries before entering main.
        clock = Mock()
        clock.monotonic.side_effect = clock.time.side_effect = lambda:self.now
        clock.sleep.side_effect = lambda dt:setattr(self,"now",self.now+dt)
        mss = Mock()
        mss.MSS.return_value.__enter__ = Mock(return_value=NS(
            grab=lambda _:cv2.cvtColor(self.frame(),cv2.COLOR_BGR2BGRA)))
        mss.MSS.return_value.__exit__ = Mock(return_value=False)
        model = Mock()
        model.return_value.predict.side_effect = self.predict
        reader = game.AugmentReader()
        reader._run = lambda fn,args,*rest:[(s,b,p) for b,s,p in self.ocr(args[0])[0]]
        self.enterContext(patch.object(sys,"argv",["offline","--play-match","999999","--device","cpu"]))
        self.enterContext(patch.object(tft_live_bridge,"LiveCommanderBridge",return_value=self.bridge))
        self.enterContext(patch.object(tft_board,"BoardPlan",return_value=self.board))
        self.enterContext(patch.object(tft_board,"find_anvil",return_value=None))
        self.enterContext(patch.object(tft_orbs,"coins",return_value=[]))
        self.enterContext(patch.multiple(game, user32=self.desktop, time=clock, mss=mss,
            threading=Mock(wraps=threading, Thread=Mock()), BEST_PT=Mock(),
            YOLO=model, push_flylock=Mock(), ReadoutMonitor=Mock(),
            FlyPopulationManager=Mock(return_value=Mock(current_idx=0, active_fly=Mock(last_activity=None,guide_hits=0))),
            ChokoMetaGuard=Mock(), AutoQueueManager=Mock(), AugmentReader=lambda:reader,
            load_ocr_engine=lambda _:self.ocr, observe_client=self.observe,
            handle_true_damage=Mock(return_value=False), client_bounds=lambda _:self.region,
            tft_window_foreground=lambda *args:"tft", select_monitor=lambda _:self.region,
            tactician=lambda _: (.5,.7) if self.tick==3 else (.5,.53),
            key_pressed_once=lambda key,_:key==game.VK_F9 and (self.stop or not self.icons or self.changed_stage())))
        self.enterContext(patch.object(game.ctypes,"WinDLL"))
        self.enterContext(patch.object(game.ctypes,"get_last_error",return_value=0))
        with contextlib.redirect_stdout(self.output):
            game.main()

    def test_seven_actions_preserve_one_board(self):
        self.run_loop()
        self.assertEqual(self.events[0][0],"carousel")
        self.assertIn("疑似拿牌",self.output.getvalue())
        self.assertEqual(self.events[1][0],"orb")
        self.assertIn("同回合連續兩幀消失",self.output.getvalue())
        self.assertEqual(self.events[2:],[
            ("buy",(781,956)), "F", ((528,747),(720,635)), ((408,738),(963,642)),
            ((32,330),(963,628)), ((963,642),(1195,410)), ((32,277),(1195,408))])
        self.bridge.confirmed_purchase.assert_called_once_with("布郎姆")
        self.bridge.on_level_click.assert_called_once_with(1)
        self.bridge.record_swap.assert_called_once_with("布郎姆","卡桑帝","2-5")
        self.assertEqual(self.gold,43)
        self.assertEqual(self.board.known[408],"卡桑帝")
        self.assertEqual(self.board.roles[self.front],"布郎姆")
        self.assertNotIn(self.old,self.board.roles)
        self.assertEqual(self.board.equipment_slots,{self.front:1})
        self.assertIsNone(self.board.pending_pair)
        evidence = self.board.memory.lookup(self.front,True,"布郎姆")
        self.assertEqual((evidence.star,evidence.gear),(1,("藍Buff",)))

    def test_steel_anvil_takes_priority_but_never_sells_a_hero(self):
        from tft_board import _STEEL_PROFILE, steel_anvil
        self.tick = 3
        base_frame = self.frame
        def frame():
            img = base_frame()
            img[713:797,395:443] = cv2.resize(_STEEL_PROFILE,(48,84),interpolation=cv2.INTER_NEAREST)
            return img
        self.frame = frame
        self.assertIsNone(steel_anvil(frame(), [(408,690)]))
        def opened(key):
            self.events.append((key,self.xy))
            self.stop = True
            return True
        with patch.object(game,"tap_key",side_effect=opened):
            self.run_loop()
        self.assertEqual(self.events,[("e",(414,750))])
        self.bridge.confirmed_sale.assert_not_called()

    def test_anvil_hover_outline_does_not_redirect_e_to_a_second_slot(self):
        self.tick = 3
        base_frame = self.frame
        def frame():
            img = base_frame()
            highlighted = getattr(self,"xy",None) == (414,750)
            for x,grid in [(423,tft_board._STEEL_HOVER if highlighted else tft_board._STEEL_PROFILE),
                           (781,tft_board._STEEL_PROFILE)]:
                img[713:797,x-24:x+24] = cv2.resize(grid,(48,84),interpolation=cv2.INTER_NEAREST)
            return img
        self.frame = frame
        def opened(key):
            self.events.append((key,self.xy))
            self.stop = True
            return True
        with patch.object(game,"tap_key",side_effect=opened):
            self.run_loop()
        self.assertEqual(self.events,[("e",(414,750))])
        self.bridge.confirmed_sale.assert_not_called()

    def test_gilded_anvil_verified_before_buy_or_loot(self):
        self.tick = 3
        base_frame = self.frame
        def frame():
            img = base_frame()
            tile = img[675:795,359:457]
            tile[25:53,18:32] = tile[25:53,64:79] = tile[66:84,30:54] = (95,177,230)
            tile[24:56,33:58] = (211,188,208)
            tile[67:116,50:78] = (115,69,119)
            for i in range(3,9):
                x = 408+121*i
                img[687:693,x-31:x+31] = (0,200,0)
            return img
        self.frame = frame
        def opened(key):
            self.events.append((key,self.xy))
            self.stop = True
            return True
        with patch.object(game,"tap_key",side_effect=opened):
            self.run_loop()
        self.assertEqual(self.events,[("e",(408,738))])
        self.bridge.confirmed_sale.assert_not_called()

    def test_gilded_anvil_cancelled_when_hero_appears_under_cursor(self):
        self.tick = 3
        base_frame = self.frame
        def frame():
            img = base_frame()
            tile = img[675:795,359:457]
            tile[25:53,18:32] = tile[25:53,64:79] = tile[66:84,30:54] = (95,177,230)
            tile[24:56,33:58] = (211,188,208)
            tile[67:116,50:78] = (115,69,119)
            if getattr(self,"xy",None) == (408,738):
                img[687:693,377:439] = (0,200,0)
                self.stop = True
            return img
        self.frame = frame
        with patch.object(game,"tap_key") as press:
            self.run_loop()
        press.assert_not_called()
        self.assertIn("取消開啟",self.output.getvalue())

    def test_full_bench_merge_returns_to_blocked_orb_before_level(self):
        self.tick = 3
        self.bridge.sell_failed_slots = set()
        self.bridge.just_bought_this_stage = set()
        self.board.known.update({528:"布郎姆",648:"布郎姆"})
        base_frame = self.frame
        def frame():
            img = base_frame()
            for i in (0,3,4,5,6,7,8):
                x = 408+121*i
                img[687:693,x-31:x+31] = (0,200,0)
            if self.bought:
                img[682:712,610:685] = 0
                img[240:285,885:1100] = 0
            return img
        self.frame = frame
        def send(count, ptr, size):
            if ptr._obj.type != game.INPUT_KEYBOARD and ptr._obj.union.mi.dwFlags == game.MOUSEEVENTF_RIGHTUP:
                self.assertLess(abs(self.xy[0]-910),18)
                self.events.append("orb")
                self.looted = self.stop = self.bought
                return 1
            return self.send(count, ptr, size)
        self.desktop.SendInput.side_effect = send
        self.run_loop()
        self.assertEqual(self.events,["orb",("buy",(781,956)),"orb"],self.output.getvalue()[-1000:])
        self.bridge.confirmed_purchase.assert_called_once_with("布郎姆")
        self.bridge.confirmed_sale.assert_not_called()
        self.bridge.on_level_click.assert_not_called()

    def test_full_bench_sale_returns_to_orb_before_next_economy_decision(self):
        self._full_bench_sale(None)

    def test_sale_for_visible_shop_unit_reprices_once_after_orb(self):
        self._full_bench_sale("凱爾")

    def _full_bench_sale(self, target):
        self.tick = 3
        self.bridge.deliberate_background.return_value = ([0.]*24, None)
        self.board.known[408] = "布郎姆"
        self.board.pressure_inspection = Mock(return_value=None)
        base_frame = self.frame
        def full_frame():
            img = base_frame()
            for i in (0, 3, 4, 5, 6, 7, 8):
                if i or "sell" not in self.events:
                    x = 408+121*i
                    img[687:693,x-31:x+31] = (0,200,0)
            return img
        self.frame = full_frame

        def send(count, ptr, size):
            event = ptr._obj
            if event.type == game.INPUT_KEYBOARD:
                self.assertEqual(event.union.ki.wScan, game.VK_MAP["e"])
                if event.union.ki.dwFlags & game.KEYEVENTF_KEYUP:
                    self.events.append("sell")
                return 1
            if event.union.mi.dwFlags == game.MOUSEEVENTF_RIGHTUP:
                if self.xy[0] == 408:
                    self.panel = "布郎姆"
                else:
                    self.assertLess(abs(self.xy[0]-910), 18)
                    self.events.append("orb")
                    self.looted = "sell" in self.events
                    self.stop = self.looted and not target
                return 1
            return self.send(count, ptr, size)
        self.desktop.SendInput.side_effect = send
        def decide(*args, **kw):
            if target and self.events == ["orb","sell","orb"]:
                self.assertFalse(kw["blocked_orb"])
                self.assertNotIn(target,args[2])
                self.events.append("reprice")
                self.stop = True
                return NS(act_code="WAIT", sell_target=None, summary="WAIT",
                          review_board=False, neural_24=[0.]*24)
            self.assertEqual(self.events, ["orb"], self.output.getvalue()[-900:])
            self.assertTrue(kw["blocked_orb"])
            return NS(act_code="SELL", sell_target=(408,738,"布郎姆","晶球"),
                      summary="晶球", neural_24=[0.]*24, review_shop_for=target)
        self.bridge.decide_economy.side_effect = decide
        self.run_loop()
        expected = ["orb","sell","orb","reprice"] if target else ["orb","sell","orb"]
        self.assertEqual(self.events, expected, self.output.getvalue()[-900:])
        self.bridge.confirmed_sale.assert_called_once_with("布郎姆")

    def test_simultaneous_income_does_not_lose_bought_unit(self):
        self.fault = "income"
        self.run_loop()
        self.bridge.confirmed_purchase.assert_called_once_with("布郎姆")
        self.assertEqual(self.gold,46)
        self.assertFalse(self.board.blocked)
        self.assertEqual(self.board.roles[self.front],"布郎姆")

    def test_changed_stage_after_deploy_does_not_commit_stale_board(self):
        self.fault = "deployed"
        self.run_loop()
        self.assertTrue(self.deployed)
        self.assertNotIn(self.added,self.board.roles)
        self.assertFalse(self.swapped)

    def test_stage_changes_between_level_keys(self):
        self.fault = "burst"
        self.bridge.live_xp = 2
        self.run_loop()
        self.assertEqual(self.events.count("F"),1)
        self.bridge.on_level_click.assert_not_called()
        self.assertFalse(self.deployed)

    def test_missed_click_does_not_lock_an_almost_empty_bench(self):
        self.fault = "missed_buy"
        self.run_loop()
        self.assertEqual(self.events[-1],("buy",(781,956)))
        self.bridge.confirmed_purchase.assert_not_called()
        self.assertEqual(self.board.capacity,2)
        self.assertFalse(self.board.blocked)
        self.bridge.failed_shop_slots.add.assert_called_once_with(1)

    def test_orb_disappears_during_slow_stage_ocr(self):
        self.fault = "late_orb"
        self.run_loop()
        self.assertEqual([e[0] for e in self.events],["carousel"])
        self.assertNotIn("同回合連續兩幀消失",self.output.getvalue())

    def test_away_board_with_real_orb_template_blocks_pve_route(self):
        self.tick = 4
        away = self.frame()
        away[908:1016,805:1115] = (210,145,10)
        self.assertTrue(tft_orbs.OrbDetector().find(away))
        for stage in ("1-3","2-7","3-1"):
            self.assertFalse(game.can_collect_loot(away,stage,True,self.board))
        self.assertTrue(game.can_collect_loot(self.base,"2-7",False,self.board))
        self.assertFalse(game.can_collect_loot(self.base,"3-1",False,self.board))


class InputContinuity(unittest.TestCase):
    def setUp(self):
        self.desktop = self.enterContext(patch.object(game,"user32"))
        self.desktop.MapVirtualKeyW.return_value = 33
        self.enterContext(patch.object(game.time,"sleep"))

    def test_rejected_release_does_not_repeat_the_press(self):
        for action in ("level","left","right"):
            with self.subTest(action=action):
                calls = []
                def send(count, ptr, size):
                    event = ptr._obj
                    calls.append(event.union.ki.dwFlags if event.type else event.union.mi.dwFlags)
                    return int(len(calls) != 2)
                self.desktop.SendInput.side_effect = send
                if action == "level":
                    ok = game.tap_key("f")
                    down,up = game.KEYEVENTF_SCANCODE, game.KEYEVENTF_SCANCODE | game.KEYEVENTF_KEYUP
                else:
                    ok = game.move_and_click(0,0,right=action=="right")
                    down,up = ((game.MOUSEEVENTF_RIGHTDOWN,game.MOUSEEVENTF_RIGHTUP) if action=="right" else
                               (game.MOUSEEVENTF_LEFTDOWN,game.MOUSEEVENTF_LEFTUP))
                self.assertEqual(calls,[down,up,up])
                self.assertTrue(ok)

    def test_no_release_for_rejected_down_and_no_extra_key_after_failed_release(self):
        self.desktop.SendInput.side_effect = [0]
        self.assertFalse(game.tap_key("f"))
        self.assertEqual(self.desktop.SendInput.call_count,1)
        self.desktop.reset_mock()
        self.desktop.SendInput.side_effect = [1,0,0]
        self.assertEqual(game.send_level_keys(None,"2-5",4,Mock(),lambda:True,None),0)
        self.assertEqual(self.desktop.SendInput.call_count,3)

    def test_level_continues_only_on_unchanged_or_verified_hud(self):
        frame = np.zeros((720,1280,3),np.uint8)
        changed = frame.copy()
        changed[630,230] = 250
        with patch.object(game,"tap_key",return_value=True) as tap, \
                patch.object(game,"shop_visible",side_effect=[True,game.MatchFrameExpired]):
            count = game.send_level_keys(frame,"3-1",4,iter([frame,changed,frame]).__next__,lambda:True,None)
        self.assertEqual(count,3)
        self.assertEqual(tap.call_count,3)

    def test_720p_shop_needs_two_complete_labels_at_original_threshold(self):
        image = np.zeros((720,1280,3),np.uint8)
        for label, score, expected in (("購買經驗值",.79,True),("購買經驗值",.7499,False),
                                       ("購買經值",.95,False),("其他",.99,False)):
            with self.subTest(label=label, score=score):
                engine = Mock(return_value=([(None,label,score),(None,"重抽",.99)],None))
                self.assertEqual(game.shop_visible(image,engine),expected)
                self.assertEqual(engine.call_args.args[0].shape[:2],(414,404))
        engine = Mock(return_value=([(None,"購買經驗值",.99)],None))
        self.assertFalse(game.shop_visible(image,engine,native=True))
        self.assertEqual(engine.call_args.args[0].shape[:2],(141,135))

    def test_result_readers_share_deadline_without_shrinking_item_labels(self):
        reader = game.AugmentReader()
        tile = np.zeros((70,140,3),np.uint8)
        with patch.object(reader,"_run",return_value=[]) as run:
            engine = reader.economy_engine("3-2","SHOP_3結果",lambda:True,float("inf"))
            engine.digit_reader(tile)
            engine.xp_reader(tile)
            engine(tile)
        digits,xp,title = run.call_args_list
        self.assertIs(digits.args[0],game._read_isolated_ocr)
        self.assertTrue(digits.args[1][1])
        self.assertIs(xp.args[0],game._read_level_tile)
        self.assertIs(title.args[0],game._read_isolated_ocr)
        self.assertEqual(len(title.args[1]),1)
        self.assertEqual(len({call.args[4] for call in run.call_args_list}),1)
