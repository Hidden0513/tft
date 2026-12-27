import unittest
from unittest.mock import Mock, patch

import numpy as np
import pc_tft_fly_v3_yolo as agent
import tft_auto_queue as queue


class RecoveryTests(unittest.TestCase):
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
