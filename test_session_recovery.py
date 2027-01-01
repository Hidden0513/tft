import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pc_tft_fly_v3_yolo as agent
import tft_auto_queue as queue


class RecoveryTests(unittest.TestCase):
    def test_lone_one_hp_requires_unique_gold_badge_when_ocr_misses(self):
        img=np.zeros((1440,2560,3),np.uint8)
        def badge(y):
            x=2404
            img[y:y+21,x+4:x+9]=255
            img[y+4:y+7,x:x+5]=255
            img[y-13:y-11,x-16:x+26]=(60,110,135)
            img[y+31:y+33,x-16:x+26]=(60,110,135)
        badge(688)
        engine=Mock(return_value=([],None))
        self.assertEqual(agent.read_stage_hud(img,engine,17,False)[1],1)
        img[688:709,2420:2427]=255
        self.assertEqual(agent.read_stage_hud(img,engine,17,False)[1],17)
        img[688:709,2420:2427]=0
        badge(420)
        self.assertFalse(agent.single_hp_badge(img))
        img[:600]=0
        img[675:677]=0
        self.assertFalse(agent.single_hp_badge(img))

    bounds = dict(width=2560, height=1440, left=0, top=0)
    replay = ("再來一場", (2300, 1320))
    header = ("積分對戰", (203, 60))

    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        self.session = queue.NormalSession("ranked")
        self.session.sent("接受", 0)
        self.session.stage("1-1")
        self.addCleanup(self.enterContext(patch.object(agent, "move_and_click")).assert_not_called)

    def read(self, header, buttons=None):
        with patch.object(queue, "_queue_lines", side_effect=[buttons or [self.replay], header]):
            return queue.recover_post_match(self.frame, None, queue_mode="ranked", pending=True)

    def test_update_notice_blocks_start_and_post_result_fallback(self):
        self.frame[:, :, 0] = 100
        self.frame[1300:1340:3, 1800:2090] = (8, 12, 203)
        lobby = ("TFT 積分對戰配對大廳", [], {"開始": (2300, 1330)}, None)
        with patch.object(agent, "match_stage", return_value=None), \
             patch.object(agent, "observe_lobby", return_value=lobby) as scan, \
             patch.object(agent, "recover_post_match", return_value=lobby), \
             patch.object(queue, "read_ocr", return_value=[
                 ("有可用更新，請重啟遊戲以套用新", None, .85), ("版本", None, .75)]) as ocr:
            for fallback in (False, True):
                scan.return_value = ("未辨識", [], {}, None) if fallback else lobby
                result = agent.classify_client(self.frame, None, "ranked", fallback, False)
                self.assertEqual(result, (None, "TFT 更新待重啟", {}, None))
            ocr.return_value = [("更新公告", None, .99)]
            scan.return_value = lobby
            self.assertEqual(agent.classify_client(self.frame, None, "ranked", False, False)[2], lobby[2])
            ocr.reset_mock()
            self.frame[:, :, 2] = 0
            self.assertFalse(queue.lobby_requires_restart(self.frame, None))
            ocr.assert_not_called()

    def test_closed_shop_skips_six_discarded_reads_and_keeps_hp(self):
        box = np.array([[4, 10], [48, 10], [48, 84], [4, 84]])
        engine = Mock(return_value=([(box, "87", .99)], None))
        hud = agent.read_stage_hud(self.frame, engine, 100, False)
        self.assertEqual(hud, ([""]*5, 87, None))
        engine.assert_called_once()
        self.assertGreater(engine.call_args.args[0].shape[0], 1000)

    def test_match_ocr_preserves_open_shop_values_and_real_empty_results(self):
        box = np.array([[4, 10], [48, 10], [48, 84], [4, 84]])
        reader = agent.AugmentReader()
        engine = reader.match_engine("1-2", "cpu", lambda: True, float("inf"))
        rows = [[(t, box, .98)] if t else [] for t in ("甲", "", "丙", "丁", "戊", "23", "94")]
        with patch.object(reader, "_run", side_effect=rows) as run:
            self.assertEqual(agent.read_stage_hud(self.frame, engine, 100, True),
                             (["甲", "", "丙", "丁", "戊"], 94, 23))
            self.assertEqual(run.call_count, 7)
            self.assertIs(run.call_args.args[0], agent._read_match_tile)
            self.assertEqual([call.args[1][2:] for call in run.call_args_list],
                             [()] * 5 + [(192,), (160,)])

    def test_stage_strip_uses_small_reader_without_changing_lobby_ocr(self):
        self.frame[:, :, 2] = 100
        ocr = Mock()
        with patch.object(agent, "_client_engine", return_value=ocr), \
             patch.object(agent, "_small_text_ocr", return_value=(None, None)) as strip, \
             patch.object(agent, "observe_lobby", return_value=("未辨識", [], {}, None)) as lobby:
            agent._isolated_client_scan(self.frame, "ranked", False, False, "cuda")
            self.assertEqual(strip.call_args.args[1], 192)
            self.assertTrue(strip.call_args.kwargs["raw"])
            self.assertIs(lobby.call_args.args[1], ocr)

    def test_shop_and_card_alternation_does_not_reload_cuda(self):
        agent._client_engine.cache_clear()
        self.addCleanup(agent._client_engine.cache_clear)
        gpu, cpu = object(), object()
        with patch.object(agent, "load_ocr_engine", return_value=gpu) as load, \
             patch.object(agent, "_augment_cpu_engine", return_value=cpu) as small:
            for _ in range(4):
                self.assertIs(agent._client_engine("cuda"), gpu)
                self.assertIs(agent._client_engine("cpu"), cpu)
            load.assert_called_once_with("cuda")
            small.assert_called_once_with()

    def test_shop_buttons_use_cpu_at_full_size_and_cards_keep_gpu(self):
        reader = agent.AugmentReader()
        engine = reader.match_engine("3-2", "cuda", lambda: True, float("inf"))
        with patch.object(reader, "_run", side_effect=[
                [("購買經驗值", None, .96), ("重抽", None, .97)],
                [("購買經驗值", None, .96)], []]) as run:
            self.assertTrue(agent.shop_visible(self.frame, engine))
            self.assertFalse(agent.shop_visible(self.frame, engine))
            engine(self.frame[:40, :80])
        shop, _, card = run.call_args_list
        self.assertEqual(shop.args[1][0].shape[:2], (422, 404))
        self.assertEqual(shop.args[1][1:], ("cpu",))
        self.assertEqual(card.args[1][1:], ("cuda",))

    def test_match_ocr_hang_drops_frame_then_new_worker_recovers(self):
        reader = agent.AugmentReader()
        self.addCleanup(reader.close)
        old = reader.pool = Mock()
        now = [0.]
        stalled = old.apply_async.return_value
        stalled.ready.return_value = False
        stalled.wait.side_effect = lambda delay: now.__setitem__(0, now[0] + delay)
        engine = reader.match_engine("1-1", "cpu", lambda: True, 25.)
        with patch.object(agent.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(agent.multiprocessing, "get_context") as ctx:
            with self.assertRaises(agent.MatchFrameExpired):
                agent.shop_visible(self.frame, engine)
            self.assertAlmostEqual(now[0], 6.)
            old.terminate.assert_called_once()
            stalled.get.assert_not_called()
            fresh = ctx.return_value.Pool.return_value.apply_async.return_value
            fresh.ready.return_value = True
            fresh.get.return_value = [("購買經驗值", np.zeros((4, 2)), .99),
                                      ("重抽", np.zeros((4, 2)), .99)]
            self.assertTrue(agent.shop_visible(self.frame, engine))

    def test_burst_refresh_stops_on_expiry_or_changed_stage(self):
        with patch.object(agent, "match_stage", side_effect=["2-4", "2-3", "2-3", "2-3"]), \
             patch.object(agent, "shop_visible", side_effect=[False, True, True]), \
             patch.object(agent, "parse_shop_and_hud",
                          side_effect=[agent.MatchFrameExpired(), ([""]*5, 92, 9)]) as hud:
            for _ in range(3):
                self.assertIsNone(agent.read_burst_hud(self.frame, None, "2-3", 92))
            self.assertEqual(hud.call_count, 1)
            self.assertEqual(agent.read_burst_hud(self.frame, None, "2-3", 92), ([""]*5, 92, 9))

    def test_match_ocr_interrupted_or_expired_never_returns_partial_hud(self):
        reader = agent.AugmentReader()
        with patch.object(reader, "_run", return_value=[]), \
             patch.object(agent.time, "monotonic", return_value=10.):
            for safe, deadline in ((lambda: False, 20.), (lambda: True, 10.)):
                engine = reader.match_engine("1-1", "cpu", safe, deadline)
                with self.assertRaises(agent.MatchFrameExpired):
                    agent.read_stage_hud(self.frame, engine, 100, False)

    def test_match_progress_distinguishes_stall_from_repeated_frames(self):
        watch = agent.MatchProgress()
        with patch("builtins.print") as output:
            watch.observed(5, "1-1", 0., 1.)
            watch.observed(5, "1-1", 5., 6.)
            self.assertEqual(output.call_count, 1)
            watch.check(19.)
            self.assertEqual(output.call_count, 1)
            watch.check(20.)
            watch.check(21.)
            self.assertEqual(output.call_count, 2)
            self.assertIn("上次回合=1-1", output.call_args.args[0])
            self.assertIn("位置=", output.call_args.args[0])
            watch.begin(0, None, 22.)
            watch.check(90.)
            self.assertEqual(output.call_count, 2)
            watch.observed(5, "1-2", 91., 92.)
            self.assertEqual(output.call_count, 3)

    def test_invalid_augment_boxes_never_hide_valid_first_read_or_authorize_click(self):
        valid = ("有效標題", [[50, 20], [150, 20], [150, 60], [50, 60]], .98)
        cards = [(.25, .4, .9), (.50, .4, .9), (.75, .4, .9)]
        invalid = [None, [], [1, 2, 3], [[1], [2, 3]], [[0, 0], [np.nan, 1]],
                   [[0, 0], [1, np.inf]], [[10, 1], [10, 9]]]
        rows = [("雜訊", box, .99) for box in invalid] + [valid]
        with patch.object(agent, "read_ocr", return_value=rows):
            scans = agent.scan_augment_cards(self.frame, cards, None)
            self.assertEqual([len(items) for _, items in scans], [1, 0, 0])
            self.assertEqual(agent.augment_lines(rows), [("有效標題", 40, 40)])
            self.assertIsNone(agent.recover_augment_titles(
                self.frame, cards, [("", "", None)]*3, None))
        self.assertEqual(agent._anchor_line([valid], 200, 80, 0)[0], "有效標題")
        for box in invalid:
            with self.subTest(box=box):
                self.assertEqual(agent._anchor_line([valid, ("■", box, .9)], 200, 80, 0),
                                 ("", None))

    def test_augment_missing_marker_only_for_empty_slots(self):
        with patch("builtins.print") as log:
            agent.log_augment_titles("3-2", ["甲乙", "丙丁", "保訓"], {"甲乙", "丙丁"})
            log.assert_called_once_with("[海克斯] 3-2 已讀但未匹配={3: '保訓'}")
            log.reset_mock()
            agent.log_augment_titles("4-2", ["甲乙", "", "保訓"], {"甲乙"})
            self.assertEqual([call.args[0] for call in log.call_args_list], [
                "[海克斯] 未命中攻略表 4-2 無標題卡位=[2]",
                "[海克斯] 4-2 已讀但未匹配={3: '保訓'}"])
            log.reset_mock()
            agent.log_augment_titles("2-1", [""]*3, set())
            log.assert_called_once_with("[海克斯] 未命中攻略表 2-1 無標題卡位=[1, 2, 3]")

    def test_clock_line_excludes_eta_and_requires_valid_time(self):
        engine = Mock()
        self.frame[1330:1350, 2250:2340] = 250
        self.frame[1290:1320, 2190:2390] = 130
        with patch.object(queue, "read_ocr", return_value=[("預計 5:04", None, .97)]):
            self.assertFalse(queue._has_queue_timer(self.frame, engine))
            engine.assert_not_called()
            self.frame[1287:1325, 2250:2340] = 240
            for token, score in (("113", .99), ("1:60", .99), ("1:13", .6), ("預計5:04", .99)):
                engine.return_value = ([[token, score]], None)
                self.assertFalse(queue._has_queue_timer(self.frame, engine))
            engine.return_value = ([["1:13", .98]], None)
            self.assertTrue(queue._has_queue_timer(self.frame, engine))
            self.assertEqual(engine.call_args.kwargs, dict(use_det=False, use_cls=False))
            engine.return_value = Mock(txts=["12：34"], scores=[.95])
            self.assertTrue(queue._has_queue_timer(self.frame, engine))

    def test_queue_timer_still_checks_mode_and_never_clicks(self):
        self.frame[:] = 100
        self.frame[1287:1325, 2250:2340] = 240
        engine = Mock(return_value=([["1:13", .98]], None))
        with patch.object(queue, "normal_results", return_value=None), \
             patch.object(queue, "observe_mode_cards", return_value={}), \
             patch.object(queue, "scan_screen", return_value=([], {}, False, None)), \
             patch.object(queue, "observe_normal_lobby", return_value={}), \
             patch.object(queue, "read_ocr") as read:
            for header, expected in (("積分", "TFT 積分對戰配對中"), ("一般", "TFT 配對中")):
                read.side_effect = [[], [(header, None, .99)], []]
                page, _, buttons, _ = queue.observe_lobby(self.frame, engine, queue_mode="ranked")
                self.assertEqual(page, expected)
                self.assertEqual(buttons, {})
                s = queue.NormalSession("ranked")
                self.assertIsNone(s.arm(page, buttons, self.bounds, 1))
                self.assertEqual(s.state == "queued", header == "積分")

    def test_replay_second_frame_uses_one_fresh_full_scan(self):
        s = self.session
        for t in (0, 1):
            s.observe_progress("讀取中止", t)
        page = "TFT 戰績"
        first = {"再來一場": (2295, 1330)}
        self.assertFalse(s.pending_replay(self.bounds, 2))
        self.assertIsNone(s.arm(page, first, self.bounds, 3))
        self.assertTrue(s.pending_replay(self.bounds, 3.3))
        fresh = self.frame.copy()
        fresh[0, 0] = 1
        second = {"再來一場": (2295, 1329)}
        scan = (["第8名", "再來一場"], second, True, 8)
        with patch.object(agent, "_client_engine", return_value=None), \
             patch.object(agent, "classify_client") as slow, \
             patch.object(queue, "scan_screen", return_value=scan) as fast:
            stage, page, buttons, rank = agent._isolated_client_scan(
                fresh, "ranked", False, True, "cpu", s.pending_replay(self.bounds, 3.3))
            slow.assert_not_called()
            fast.assert_called_once()
            self.assertIs(fast.call_args.args[0], fresh)
        self.assertEqual((stage, page, rank), (None, "TFT 戰績", 8))
        self.assertEqual(s.arm(page, buttons, self.bounds, 3.9), ("再來一場", 2295, 1329))
        s.sent("再來一場", 4)
        self.assertFalse(s.pending_replay(self.bounds, 4.1))
        self.assertEqual(s.games, 1)

    def test_zero_decisions_wait_for_rank_then_allow_fresh_recheck(self):
        s = self.session
        pop = MagicMock(gen=16, current_idx=3)
        learner = agent.NormalSessionLearner(pop)
        learner.begin(5, "1-1")
        page = "TFT 戰績"
        buttons = dict([self.replay])
        self.assertIsNone(learner.report(8))
        self.assertTrue(learner.awaiting_rank(page, 10))
        self.assertFalse(s.pending_replay(self.bounds, 10))
        s.observe_progress("讀取中止", 17)
        self.assertIsNone(learner.report(8))
        self.assertFalse(learner.awaiting_rank(page, 22))
        self.assertFalse(learner.active)
        self.assertIsNone(s.arm(page, buttons, self.bounds, 22))
        self.assertTrue(s.pending_replay(self.bounds, 22.28))
        self.assertEqual(s.arm(page, buttons, self.bounds, 23), ("再來一場", 2300, 1320))
        pop.finish_episode_and_rotate.assert_not_called()

    def test_replay_recheck_rejects_conflicts_duplicates_and_wrong_regions(self):
        label = "再來一場"
        for extra, xy in [(["一般對戰"], (2295, 1330)), (["取消"], (2295, 1330)),
                          ([label], (2295, 1330)), (["接受"], (2295, 1330)), ([], (1280, 700))]:
            scan = (["第8名", label] + extra, {label: xy}, True, 8)
            with patch.object(queue, "scan_screen", return_value=scan):
                self.assertEqual(queue.recheck_replay(self.frame, None, "ranked"),
                                 (None, "重排未確認", {}, None))
        with patch.object(queue, "scan_screen", return_value=([label], dict([self.replay]), True, None)):
            self.assertFalse(queue.recheck_replay(self.frame, None, "ranked")[2])

    def test_replay_recheck_cannot_reuse_older_or_interrupted_frame(self):
        s = self.session
        buttons = dict([self.replay])
        self.assertIsNone(s.arm("TFT 戰績", buttons, self.bounds, 10))
        self.assertFalse(s.pending_replay(dict(self.bounds, left=1), 11))
        self.assertFalse(s.pending_replay(self.bounds, 15.1))
        self.assertIsNone(s.arm("TFT 戰績", buttons, self.bounds, 15.1))
        self.assertIsNone(s.arm("重排未確認", {}, self.bounds, 16))
        self.assertFalse(s.pending_replay(self.bounds, 16.1))
        self.assertIsNone(s.arm("TFT 戰績", buttons, self.bounds, 17))
        self.assertIsNone(s.arm("TFT 戰績", {"再來一場": (2312, 1320)}, self.bounds, 18))
        s.observe_progress("讀取中止", 18.1)
        self.assertFalse(s.pending_replay(self.bounds, 18.2))
        self.assertIsNone(s.arm("TFT 積分戰績", buttons, self.bounds, 19))
        self.assertFalse(s.pending_replay(self.bounds, 19.1))

    def test_gray_result_without_previous_settlement(self):
        s = self.session
        with patch.object(agent, "read_end_dialog", return_value=({}, None)), \
             patch.object(queue, "_queue_lines", side_effect=[[self.replay], [self.header]]*2):
            for i in range(4):
                _, page, buttons, rank = agent.classify_client(self.frame, None, "ranked", False, s.probe_result())
                self.assertIsNone(rank)
                s.observe_progress(page, 10+i)
                action = s.arm(page, buttons, self.bounds, 10+i)
                if i < 3:
                    self.assertIsNone(action)
            self.assertEqual(action, ("再來一場", 2300, 1320))
            s.sent(action[0], 13)
            self.assertFalse(s.probe_result())
            self.assertEqual(s.games, 1)

    def test_two_distinct_result_frames_after_rank_wait(self):
        s = self.session
        for i in range(2):
            s.observe_progress("未辨識", i)
        self.assertTrue(s.probe_result())
        for now in (3, 9, 10):
            page, _, buttons, rank = self.read([self.header, ("第八名", (490, 65))])
            self.assertEqual(rank, 8)
            s.observe_progress(page, now)
            action = s.arm(page, buttons, self.bounds, now)
            self.assertEqual(action is not None, now == 10)

    def test_pending_never_authorizes_wrong_modes_controls_or_ranks(self):
        for header in ([], [("一般對戰", (100, 30))], [self.header, ("排行榜", (250, 35))],
                       [self.header, ("第2名", (300, 50)), ("第8名", (400, 50))]):
            self.assertIsNone(self.read(header))
        for controls in ([self.replay]*2, [self.replay, ("取消", (2200, 1310))],
                         [("再來一場", (1300, 900))], [("繼續", (2300, 1300))],
                         [("開始", (2300, 1320))], [self.replay, ("00:05", (2000, 1300))]):
            self.assertIsNone(self.read([self.header], controls))

    def test_queue_focus_or_game_frame_clears_misses(self):
        s = self.session
        for page in (None, "TFT 配對確認", "TFT 首頁"):
            s.observe_progress("讀取中止", 1)
            s.observe_progress("結算", 2)
            self.assertTrue(s.probe_result())
            s.observe_progress(page, 3)
            self.assertFalse(s.probe_result())
        s.sent("接受", 4)
        for i in range(80):
            s.observe_progress("未辨識", 5+i)
        self.assertFalse(s.probe_result())

    def test_stalled_worker_dropped_and_next_scan_uses_new_pool(self):
        now = [0.]
        reader = agent.AugmentReader()
        self.addCleanup(reader.close)
        old = reader.pool = Mock()
        hung = old.apply_async.return_value
        hung.ready.return_value = False
        hung.wait.side_effect = lambda delay: now.__setitem__(0, now[0]+delay)
        args = self.frame, "ranked", False, True, lambda: True
        with patch.object(agent.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(agent.multiprocessing, "get_context") as ctx:
            self.assertIsNone(reader.observe(*args))
            old.terminate.assert_called_once()
            self.assertAlmostEqual(now[0], 6.)
            hung.get.assert_not_called()
            fresh = ctx.return_value.Pool.return_value.apply_async.return_value
            fresh.ready.return_value = True
            fresh.get.return_value = (None, "TFT 積分戰績", dict([self.replay]), 8)
            self.assertEqual(reader.observe(*args), fresh.get.return_value)

    def test_continuous_misses_rebuild_with_cooldown_and_no_blind_click(self):
        s = self.session
        for now in (0, 1, 59):
            self.assertFalse(s.observe_progress("未辨識", now))
        self.assertTrue(s.observe_progress("結算或等待載入", 60))
        self.assertIsNone(s.last)
        self.assertFalse(s.observe_progress("未辨識", 179))
        self.assertTrue(s.observe_progress("未辨識", 180))
        self.assertFalse(s.observe_progress(None, 181))
        self.assertFalse(s.probe_result())
        self.assertFalse(s.observe_progress("未辨識", 300))

    def test_stopped_or_stale_frame_cannot_replay(self):
        reader = agent.AugmentReader()
        with patch.object(agent.multiprocessing, "get_context") as ctx:
            self.assertIsNone(reader.observe(self.frame, "ranked", False, True, lambda: False))
            ctx.assert_not_called()
        with patch.object(reader, "_run", return_value=(None, "TFT 戰績", dict([self.replay]), 8)), \
             patch.object(agent.time, "monotonic", side_effect=[1., 6.]):
            self.assertIsNone(reader.observe(self.frame, "ranked", False, True, lambda: True))
