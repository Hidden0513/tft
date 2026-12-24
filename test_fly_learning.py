"""P0-1 果蠅學習／演化串接與 P1-9 直譯器相容性的離線測試（不操作遊戲）。"""
import tempfile
import unittest
from pathlib import Path

import tft_runtime
import numpy as np
from tft_auto_queue import RANK_REWARDS, read_end_dialog
from tft_fly_learning import (MIN_COMMITS, ROUND_HOLD_REWARD, SURVIVAL_PER_ROUND, NormalSessionLearner,
                              resting_pn, stage_index)


class FakeElig:
    def __init__(self):
        self.zeroed = 0

    def zero_(self):
        self.zeroed += 1


class FakeFly:
    def __init__(self):
        self.fitness = 3.0
        self.guide_hits = 2
        self.eligibility = FakeElig()
        self.learned = []
        self.committed = []

    def learn(self, reward, lr=0.045):
        self.learned.append((round(reward, 3), lr))

    def add_fitness(self, val):
        self.fitness += val

    def commit(self, action_id):
        self.committed.append(action_id)


class FakePop:
    def __init__(self):
        self.flies = [FakeFly(), FakeFly()]
        self.current_idx = 0
        self.gen = 1
        self.rotations = []

    @property
    def active_fly(self):
        return self.flies[self.current_idx]

    def finish_episode_and_rotate(self):
        self.rotations.append((self.current_idx, self.active_fly.fitness))
        self.current_idx = (self.current_idx + 1) % len(self.flies)


class LearnerTest(unittest.TestCase):
    def setUp(self):
        self.pop = FakePop()
        self.logs = []
        self.l = NormalSessionLearner(self.pop, log=self.logs.append)

    def play(self, commits=MIN_COMMITS):
        self.l.begin(1, "1-1")
        for _ in range(commits):
            self.l.commit(4)

    def test_stage_index_monotonic(self):
        order = ["1-1", "1-4", "2-1", "2-7", "3-1", "4-2", "7-7"]
        self.assertEqual([stage_index(s) for s in order], sorted(stage_index(s) for s in order))
        self.assertEqual(stage_index("2-1"), 5)
        self.assertEqual(stage_index("bad"), 0)

    def test_begin_resets_objective_score(self):
        fly = self.pop.active_fly
        self.l.begin(1, "1-1")
        self.assertEqual((fly.fitness, fly.guide_hits, fly.eligibility.zeroed), (0.0, 0, 1))

    def test_round_hp_drives_learning_not_fitness(self):
        self.play()
        fly = self.pop.active_fly
        for hp in (80, 80, 80):
            self.l.observe("2-1", hp)
        self.assertEqual(self.l.observe("2-2", 72), 0.0)   # 換回合時才結算上一回合
        self.l.observe("2-2", 72)
        self.assertAlmostEqual(self.l.observe("2-3", 72), -0.8)  # 80 -> 72
        self.assertAlmostEqual(self.l.observe("2-4", None), ROUND_HOLD_REWARD)  # 72 -> 72 未扣血
        self.assertEqual(self.l.observe("2-5", 70), 0.0)   # 2-4 沒讀到血量，不結算
        self.assertEqual([r for r, _ in fly.learned], [-0.8, ROUND_HOLD_REWARD])
        self.assertEqual(fly.fitness, 0.0)

    def test_ocr_spikes_ignored(self):
        self.play()
        self.l.observe("3-1", 90)
        self.l.observe("3-2", 20)    # 單回合掉 70 血：誤讀，不採為新基準
        self.l.observe("3-3", 90)
        self.l.observe("3-4", 95)    # 3-3 的 90 與基準相同 -> 未扣血
        self.l.observe("3-5", 95)    # 血量回升：只更新基準，不獎懲
        self.assertEqual([r for r, _ in self.pop.active_fly.learned], [ROUND_HOLD_REWARD])
        self.assertEqual(self.l.round_hp, 95)

    def test_rank_needs_two_reads_and_rotates_once(self):
        self.play()
        self.l.observe("4-5", 10)
        fly = self.pop.active_fly
        self.assertIsNone(self.l.report(3))
        self.assertIsNone(self.l.report(2))          # 不一致，重新等待
        fitness = self.l.report(2)
        expected = RANK_REWARDS[2] + SURVIVAL_PER_ROUND * stage_index("4-5")
        self.assertAlmostEqual(fitness, expected)
        self.assertEqual(self.pop.rotations, [(0, fitness)])
        self.assertIn((RANK_REWARDS[2], 0.08), fly.learned)
        self.assertIsNone(self.l.report(2))
        self.assertEqual(len(self.pop.rotations), 1)
        self.assertEqual(self.pop.current_idx, 1)

    def test_without_fly_decisions_no_evolution(self):
        self.play(commits=MIN_COMMITS - 1)
        self.l.report(1)
        self.assertIsNone(self.l.report(1))
        self.assertEqual(self.pop.rotations, [])
        self.assertFalse(self.l.active)

    def test_unfinished_game_discarded_on_next_game(self):
        self.play()
        self.l.begin(2, "1-1")
        self.assertEqual(self.pop.rotations, [])
        self.assertEqual(self.pop.active_fly.fitness, 0.0)
        self.assertTrue(any("未取得結算名次" in m for m in self.logs))

    def test_inactive_ignores_everything(self):
        self.l.commit(1)
        self.l.observe("2-1", 50)
        self.assertIsNone(self.l.report(1))
        self.assertEqual(self.pop.active_fly.committed, [])

    def test_resting_pn(self):
        pn = resting_pn(None, 64, 30)
        self.assertEqual(pn.shape, (24,))
        self.assertAlmostEqual(float(pn[6]), .64, places=5)
        self.assertAlmostEqual(float(pn[5]), .6, places=5)
        self.assertAlmostEqual(float(pn[7]), .25, places=5)
        pn_ctrl = resting_pn(None, 64, 30, controlling=True)
        self.assertAlmostEqual(float(pn_ctrl[7]), 1.0, places=5)
        last = np.full(24, .5, np.float32)
        kept = resting_pn(last, None, None)
        self.assertTrue(np.allclose(kept[:16], .5))
        self.assertTrue(np.allclose(last, .5))  # 不改動原陣列

    def test_awaiting_rank_gates_premature_exit_and_times_out(self):
        self.play()
        self.assertFalse(self.l.awaiting_rank("TFT 一般對戰配對大廳", 10.0))
        # 第一幀讀到名次前與僅讀到 1 次時，必須暫緩點擊離開
        self.assertTrue(self.l.awaiting_rank("TFT 完賽", 10.0))
        self.assertIsNone(self.l.report(4))
        self.assertTrue(self.l.awaiting_rank("TFT 完賽", 10.5))
        # 第 2 次相同名次立即結算，awaiting_rank 同幀放行點擊
        self.assertIsNotNone(self.l.report(4))
        self.assertFalse(self.l.awaiting_rank("TFT 完賽", 10.8))

        # 超過逾時時間（6 秒）即使未讀到名次也要放行，避免續排死鎖
        self.play()
        self.assertTrue(self.l.awaiting_rank("TFT 戰績", 20.0))
        self.assertTrue(self.l.awaiting_rank("TFT 戰績", 25.9))
        self.assertFalse(self.l.awaiting_rank("TFT 戰績", 26.0))


class EndDialogRankTest(unittest.TestCase):
    def test_rank_from_elimination_overlay(self):
        frame = np.zeros((1000, 1000, 3), np.uint8)
        rows = [([[166, 280]] * 4, "現在離開", .95), ([[166, 180]] * 4, "第6名", .96)]
        self.assertEqual(read_end_dialog(frame, lambda _: (rows, None)), ({"現在離開": (496, 460)}, 6))
        self.assertEqual(read_end_dialog(frame, lambda _: (rows[:1], None)), ({}, None))


class BrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pc_tft_fly_v3_yolo as main
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"主程式無法載入：{exc}")
        cls.main = main

    def test_commit_only_after_execution(self):
        fly = self.main.DrosophilaBrain(device="cpu")
        pn = resting_pn(None, 80, 20)
        valid = np.ones(15, np.float32)
        act, neural = fly.forward(pn, valid, np.zeros(15), record=False)
        self.assertEqual(float(fly.eligibility.abs().sum()), 0.0)
        self.assertEqual(fly.steps, 0)
        before = fly.W_kc_mbon.clone()
        fly.learn(1.0)
        self.assertTrue(bool((fly.W_kc_mbon == before).all()))   # 未執行的建議不受獎懲
        fly.commit(act)
        self.assertEqual(fly.steps, 1)
        self.assertGreater(float(fly.eligibility[act].abs().sum()), 0.0)
        fly.learn(1.0)
        self.assertFalse(bool((fly.W_kc_mbon == before).all()))
        self.assertEqual(len(neural), 24)

    def test_activity_is_live_and_side_effect_free(self):
        fly = self.main.DrosophilaBrain(device="cpu")
        neural = fly.activity(resting_pn())
        self.assertEqual(len(neural), 24)
        self.assertTrue(all(v >= .05 for v in neural))
        self.assertGreater(max(neural[8:]), .05)
        self.assertEqual(fly.steps, 0)
        self.assertEqual(float(fly.eligibility.abs().sum()), 0.0)

    def test_session_games_evolve_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            pop = self.main.FlyPopulationManager(Path(tmp), "test", pop_size=4, device="cpu")
            learner = NormalSessionLearner(pop, log=lambda _: None)
            for game, rank in enumerate((1, 5, 8, 3), 1):
                learner.begin(game, "1-1")
                for _ in range(MIN_COMMITS):
                    pop.active_fly.forward(resting_pn(), np.ones(15, np.float32), np.zeros(15), record=False)
                    learner.commit(0)
                learner.observe("3-2", 40)
                learner.report(rank)
                learner.report(rank)
            self.assertEqual((pop.gen, pop.current_idx), (2, 0))
            self.assertTrue((Path(tmp) / "v3_fly_1.npz").exists())
            reloaded = self.main.FlyPopulationManager(Path(tmp), "test", pop_size=4, device="cpu")
            self.assertEqual(reloaded.gen, 2)

    def test_aborted_or_short_game_restores_weights_and_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            pop = self.main.FlyPopulationManager(Path(tmp), "test", pop_size=4, device="cpu")
            learner = NormalSessionLearner(pop, log=lambda _: None)
            fly = pop.active_fly
            w0 = fly.W_kc_mbon.clone()
            s0 = fly.steps

            # 情況 A：未取到名次即開新場，應還原半場修改的權重與步數
            learner.begin(1, "1-1")
            for _ in range(MIN_COMMITS):
                fly.forward(resting_pn(None, 80, 20), np.ones(15, np.float32), np.zeros(15), record=False)
                learner.commit(0)
            learner.observe("2-1", 80)
            learner.observe("2-2", 70)
            learner.observe("2-3", 70)
            self.assertFalse(bool((fly.W_kc_mbon == w0).all()))
            self.assertGreater(fly.steps, s0)
            learner.begin(2, "1-1")
            self.assertTrue(bool((fly.W_kc_mbon == w0).all()))
            self.assertEqual(fly.steps, s0)

            # 情況 B：決策不足 MIN_COMMITS 結算時，同樣還原權重與步數
            fly.forward(resting_pn(None, 80, 20), np.ones(15, np.float32), np.zeros(15), record=False)
            learner.commit(1)
            learner.observe("2-1", 80)
            learner.observe("2-2", 65)
            learner.observe("2-3", 65)
            self.assertFalse(bool((fly.W_kc_mbon == w0).all()))
            learner.report(8)
            self.assertIsNone(learner.report(8))
            self.assertTrue(bool((fly.W_kc_mbon == w0).all()))
            self.assertEqual(fly.steps, s0)
            self.assertFalse(learner.dirty)

            # 情況 C：中途 abort()（如 F9 離開）也應還原並清除 dirty
            learner.begin(3, "1-1")
            fly.forward(resting_pn(None, 80, 20), np.ones(15, np.float32), np.zeros(15), record=False)
            learner.commit(2)
            learner.observe("2-1", 80)
            learner.observe("2-2", 60)
            learner.observe("2-3", 60)
            self.assertTrue(learner.dirty)
            learner.abort()
            self.assertTrue(bool((fly.W_kc_mbon == w0).all()))
            self.assertEqual(fly.steps, s0)
            self.assertFalse(learner.active)
            self.assertFalse(learner.dirty)

    def test_forward_readout_preserves_unmasked_mbon_dynamics(self):
        fly = self.main.DrosophilaBrain(device="cpu")
        pn = resting_pn(None, 75, 35, controlling=True)
        valid = np.zeros(15, np.float32)
        valid[self.main.ACT_IDX["WAIT"]] = 1.0  # 其餘 14 個動作全被遮罩
        act, neural = fly.forward(pn, valid, np.zeros(15, np.float32), eps=0.0, record=False)
        self.assertEqual(act, self.main.ACT_IDX["WAIT"])
        expected = fly.activity(pn)
        self.assertTrue(np.allclose(neural[16:24], expected[16:24], atol=1e-5))
        self.assertGreater(max(neural[16:24]) - min(neural[16:24]), 0.1)


class FlylockSyncTest(unittest.TestCase):
    def test_resolve_capture_region_clamps_and_falls_back(self):
        import tft_flylock_ui as ui
        virtual = {"left": 0, "top": 0, "width": 2560, "height": 1440}
        fallback = {"left": 0, "top": 0, "width": 2560, "height": 1440}
        # 正常視窗客戶區原樣保留
        client = {"left": 100, "top": 50, "width": 1920, "height": 1057}
        self.assertEqual(ui.resolve_capture_region(client, virtual, fallback), client)
        # 部分超出虛擬螢幕時自動裁切至可見範圍
        clipped = ui.resolve_capture_region({"left": -40, "top": 20, "width": 1000, "height": 800}, virtual, fallback)
        self.assertEqual(clipped, {"left": 0, "top": 20, "width": 960, "height": 800})
        # 無效或過小時退回主螢幕
        self.assertEqual(ui.resolve_capture_region(None, virtual, fallback), fallback)
        self.assertEqual(ui.resolve_capture_region({"left": 0, "top": 0, "width": 30, "height": 30}, virtual, fallback), fallback)

    def test_scale_norm_boxes(self):
        import tft_flylock_ui as ui
        scaled = ui.scale_norm_boxes([[0.1, 0.2, 0.5, 0.8, "my_unit", 0.91]], 1280, 720)
        self.assertEqual(scaled, [(128, 144, 640, 576, "my_unit", 0.91)])

    def test_extract_yolo_detections_preserves_3tuples_and_propagates_team_correction(self):
        import pc_tft_fly_v3_yolo as main
        from tft_board import correct_teams

        class FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [cls_id]
                self.conf = [conf]
                self.xyxy = [np.array(xyxy, dtype=np.float32)]

        class FakeRes:
            names = {0: "my_unit", 1: "enemy_unit", 2: "loot_orb"}
            boxes = [
                # 實際位置在紅血條下（應改判為 enemy_unit），卻先被 YOLO 判成 my_unit
                FakeBox(0, 0.85, [751 / 1920 * 512, 281 / 1057 * 512, 791 / 1920 * 512, 321 / 1057 * 512]),
                # 實際位置在綠血條下（應改判為 my_unit），卻先被 YOLO 判成 enemy_unit
                FakeBox(1, 0.67, [786 / 1920 * 512, 588 / 1057 * 512, 826 / 1920 * 512, 628 / 1057 * 512]),
                FakeBox(2, 0.92, [100.0, 200.0, 140.0, 240.0]),
            ]

        frame = np.zeros((1057, 1920, 3), np.uint8)
        frame[550:555, 775:837] = (0, 230, 0)
        frame[250:255, 740:802] = (0, 0, 235)
        dets, norm_boxes, counts = main.extract_yolo_detections(
            FakeRes(), 512, frame_for_teams=frame, team_corrector=correct_teams,
        )
        # dets 維持 3-tuple (cx, cy, conf)
        self.assertTrue(all(len(t) == 3 for vals in dets.values() for t in vals))
        self.assertEqual(counts, {"my_unit": 1, "enemy_unit": 1, "loot_orb": 1})
        self.assertEqual([b[4] for b in norm_boxes], ["enemy_unit", "my_unit", "loot_orb"])


class RuntimeAbiTest(unittest.TestCase):
    def test_tags(self):
        ok = tft_runtime.tag_compatible
        self.assertTrue(ok("cp312-cp312-win_amd64", (3, 12)))
        self.assertFalse(ok("cp312-cp312-win_amd64", (3, 14)))
        self.assertTrue(ok("cp37-abi3-win_amd64", (3, 14)))
        self.assertFalse(ok("cp310-abi3-win_amd64", (3, 9)))
        self.assertTrue(ok("py3-none-any", (3, 14)))

    def test_mount_skips_mismatched_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            def wheel(folder, pkg, tag):
                info = Path(tmp) / folder / f"{pkg}-1.0.dist-info"
                info.mkdir(parents=True)
                (info / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: {tag}\n", encoding="utf-8")
            wheel(".cuda", "torch", "cp312-cp312-win_amd64")
            wheel(".deps", "tqdm", "py3-none-any")
            wheel(".deps", "numpy", "cp312-cp312-win_amd64")
            for version, expect in (((3, 12), [".cuda", ".deps"]), ((3, 14), [])):
                path = ["site"]
                mounted, skipped = tft_runtime.mount(tmp, version, path)
                self.assertEqual(mounted, expect)
                if version == (3, 12):
                    self.assertEqual(path, [str(Path(tmp) / ".cuda"), "site", str(Path(tmp) / ".deps")])
                else:
                    self.assertEqual((path, sorted(skipped)), (["site"], [".cuda", ".deps"]))


if __name__ == "__main__":
    unittest.main()
