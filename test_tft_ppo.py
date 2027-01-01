import tempfile
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from pathlib import Path

import tft_runtime  # noqa: F401
import numpy as np
import torch

from pc_tft_fly_v3_yolo import (
    decide_augment_action,
    match_roster_slot,
    normalize_augment_ocr,
    scan_budget_for_round,
)
from tft_auto_queue import normal_results
from tft_board import BoardPlan
from tft_carousel import should_stop_carousel
from tft_live_bridge import LiveCommanderBridge
from tft_ppo_brain import PPOBrain, PPOOnlineLearner, TOTAL_NEURONS, load_brain, save_brain
from tft_ppo_env import A_DEPLOY, A_END, A_SWAP, MAX_BOARD, N_ACTIONS, Shared, TFTEnv


class TestPPOEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()

    def test_random_episode_terminates(self):
        env = TFTEnv(self.shared, 123)
        rng = np.random.default_rng(0)
        for _ in range(5000):
            m = env.mask()
            self.assertTrue(m[A_END])
            self.assertEqual(m.shape, (N_ACTIONS,))
            o, r, d, info = env.step(int(rng.choice(np.flatnonzero(m))))
            self.assertEqual(o.shape, (self.shared.obs_dim,))
            self.assertTrue(np.isfinite(o).all())
            self.assertGreaterEqual(env.gold, 0)
            self.assertLessEqual(len(env.bench), 9)
            if d:
                self.assertIn(info["rank"], range(1, 9))
                return
        self.fail("episode did not terminate")

    def test_brain_has_24576_neurons_and_ui_readout(self):
        self.assertEqual(TOTAL_NEURONS, 24576)
        m = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        m.eval()
        env = TFTEnv(self.shared, 1)
        o = torch.as_tensor(env.obs()[None])
        act_raw = m.activity(o)
        self.assertEqual(act_raw.shape[-1], 24576)
        ui_vec = m.activity_ui(o)
        self.assertEqual(len(ui_vec), 24576)
        self.assertTrue(all(0.03 <= v <= 1.0 for v in ui_vec))
        logits, _ = m(o, torch.as_tensor(env.mask()[None]))
        self.assertTrue(env.mask()[int(logits.argmax())])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "brain.pt"
            save_brain(m, p, {"tag": "unit_test"})
            loaded = load_brain(p, device="cpu")
            logits2, _ = loaded(o, torch.as_tensor(env.mask()[None]))
            self.assertTrue(torch.allclose(logits, logits2, atol=1e-5))

    def test_autonomous_hide_guide_zeroes_static_comp_flags(self):
        env = TFTEnv(self.shared, 7)
        if self.shared.comps:
            env.locked = self.shared.comps[0]
        obs_guided = env.obs(hide_guide=False)
        obs_auto = env.obs(hide_guide=True)
        if self.shared.comps:
            self.assertEqual(float(obs_guided[22]), 1.0)
        self.assertEqual(float(obs_auto[22]), 0.0)

    def test_online_learner_updates_and_aborted_game_rolls_back(self):
        brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        brain.eval()
        learner = PPOOnlineLearner(brain, device="cpu", lr=1e-3, anchor_model=brain, kl_coef=0.05)
        learner.capture_snapshot()
        before = {k: v.clone() for k, v in brain.state_dict().items()}

        env = TFTEnv(self.shared, 11)
        for _ in range(2):
            o = env.obs()
            m = env.mask()
            with torch.no_grad():
                lg, v = brain(torch.as_tensor(o[None]), torch.as_tensor(m[None]))
            a = int(lg[0].argmax().item())
            learner.record_step(o, m, a, -0.5, float(v[0].item()))
            env.step(a)

        # 未滿 min_steps=3 視為中途放棄，必須回滾至初始權重
        learner.finish_episode_update(terminal_reward=0.8, min_steps=3)
        for k, v in brain.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

        for step_i in range(4):
            o = env.obs()
            m = env.mask()
            legal = np.flatnonzero(m)
            a = int(legal[min(step_i, len(legal) - 1)])
            learner.record_step(o, m, a, -1.2, 0.1)
            learner.add_reward(0.05)
            env.step(a)
        learner.finish_episode_update(terminal_reward=1.0, min_steps=3)
        self.assertEqual(learner.online_updates, 1)
        changed = any(not torch.allclose(before[k], v) for k, v in brain.state_dict().items())
        self.assertTrue(changed)

    def test_live_bridge_ppo_and_commander_modes(self):
        c_names = self.shared.champ_names
        u1, u2, u3 = c_names[0], c_names[1], c_names[2]
        mock_bp = SimpleNamespace(
            roles={(607, 441): u1},
            known={408: u2, 529: u3},
            itemized=set(),
            targets={u1, u2},
            ghost_bench_slots=set(),
            bench_failed_slots=set(),
            swap_failed=set(),
            merge_failed=set(),
            blocked=False,
            pending_pair=False,
            observed_stage="3-2",
            stats={
                u1: {"cost": 1, "range": 1, "slots": 1},
                u2: {"cost": 2, "range": 4, "slots": 1},
                u3: {"cost": 1, "range": 1, "slots": 1},
            },
            guide=SimpleNamespace(position=lambda name, lv: None),
            can_fit=lambda name, lv, bd: len(bd) < lv,
            equip=lambda frame, bd, strict=False: None,
        )

        mem_brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
        bridge_ppo = LiveCommanderBridge(
            brain="ppo",
            device="cpu",
            autonomous=True,
            ppo_brain=mem_brain,
        )
        self.assertEqual(bridge_ppo.active_brain, "ppo")
        pulse_vec = bridge_ppo.pulse(gold=30, hp=88, stage="3-2")
        self.assertEqual(len(pulse_vec), 24576)

        plan = bridge_ppo.choose_board_plan(
            mock_bp,
            None,
            level=3,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700), (529, 700)],
            has_open_space=True,
            stage="3-2",
            hp=88,
            gold=30,
            shop_names=[u1, u2, None, None, None],
            allow_equip=False,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan[0], "BENCH")

        dec = bridge_ppo.decide_economy(
            mock_bp,
            None,
            shop_names=[u1, u2, u3, None, None],
            gold=34,
            level=3,
            used=[],
            board_positions=[(607, 441), (722, 441), (836, 441)],
            bench_positions=[(408, 700), (529, 700)],
            stage="3-2",
            hp=88,
        )
        self.assertEqual(len(dec.neural_24), 24576)
        self.assertIn(
            dec.act_code,
            {"WAIT", "SHOP_1", "SHOP_2", "SHOP_3", "SELL", "F_LEVEL", "D_REROLL"},
        )

        bridge_cmd = LiveCommanderBridge(brain="commander", device="cpu")
        self.assertEqual(bridge_cmd.active_brain, "commander")
        dec_c = bridge_cmd.decide_economy(
            mock_bp,
            None,
            shop_names=[u1, u2, None, None, None],
            gold=34,
            level=3,
            used=[],
            board_positions=[(607, 441), (722, 441), (836, 441)],
            bench_positions=[(408, 700)],
            stage="3-2",
            hp=88,
        )
        self.assertEqual(len(dec_c.neural_24), 96)

    # ==================================================================
    # 階段 A：7 項實戰止血與防汙染專項單元測試
    # ==================================================================
    def test_stage_a1_roster_slot_tolerance_for_sell(self):
        # 實戰血條浮動 (526, 713) -> (525, 695) 與 (642, 684) -> (648, 699) 必須命中同格，不觸發 SELL_MISS
        live_bench = [(399, 708), (525, 695), (648, 699), (769, 698)]
        self.assertEqual(match_roster_slot(526, 713, live_bench, field=False), (525, 695))
        self.assertEqual(match_roster_slot(642, 684, live_bench, field=False), (648, 699))
        # 若第 4 格 (890) 為空，絕不能誤配到鄰格 (769) 盲賣錯牌
        self.assertIsNone(match_roster_slot(890, 700, live_bench, field=False))
        # 場上單位容差 (±24x, ±30y)
        live_board = [(607, 441), (957, 438)]
        self.assertEqual(match_roster_slot(619, 455, live_board, field=True), (607, 441))
        self.assertIsNone(match_roster_slot(660, 441, live_board, field=True))

    def test_stage_a2_scan_budget_and_economy_burst_leveling(self):
        self.assertEqual(scan_budget_for_round("2-2", gold=20, hp=90), 2)
        self.assertEqual(scan_budget_for_round("3-5", gold=64, hp=80), 1)
        self.assertEqual(scan_budget_for_round("4-2", gold=30, hp=40), 1)
        self.assertEqual(scan_budget_for_round("3-2", gold=24, hp=78), 2)

        # 驗證經濟連發在單回合已按 10 次 F_LEVEL、仍有 80 金幣時不被舊上限 8 卡死在 6 等
        c1 = self.shared.champ_names[0]
        mock_bp = SimpleNamespace(
            roles={(607, 441): c1},
            known={},
            itemized=set(),
            targets=set(),
            merge_failed=set(),
            blocked=False,
        )

        class AlwaysLevelBrain(PPOBrain):
            def forward(self, obs, mask=None, return_acts=False):
                logits, val, acts = super().forward(obs, mask=None, return_acts=True)
                logits = torch.full_like(logits, -10.0)
                logits[..., 2] = 20.0  # A_LEVEL
                if mask is not None:
                    logits = logits.masked_fill(~mask, -1e9)
                return (logits, val, acts) if return_acts else (logits, val)

        lvl_brain = AlwaysLevelBrain(self.shared.obs_dim, N_ACTIONS)
        bridge = LiveCommanderBridge(brain="ppo", device="cpu", ppo_brain=lvl_brain, think_mode=False)
        dec = bridge.decide_economy(
            mock_bp,
            None,
            shop_names=[c1, None, None, None, None],
            gold=84,
            level=6,
            used=["F_LEVEL"] * 10,
            board_positions=[(607, 441)] * 6,
            bench_positions=[],
            stage="4-1",
            hp=75,
        )
        self.assertEqual(dec.act_code, "F_LEVEL")

    def test_stage_a3_no_duplicate_1star_deploy_and_swap_cooldown_hysteresis(self):
        one_costs = [c.name for c in self.shared.catalog.by_cost.get(1, ())]
        high_costs = [c.name for c in (self.shared.catalog.by_cost.get(5) or self.shared.catalog.by_cost.get(4))]
        u_dup = one_costs[0]
        u_unique = one_costs[1]
        u_strong = high_costs[0]

        class BiasBrain(PPOBrain):
            def __init__(self, obs_dim, n_actions):
                super().__init__(obs_dim, n_actions)
                self.forced_action = A_DEPLOY + 0

            def forward(self, obs, mask=None, return_acts=False):
                logits, val, acts = super().forward(obs, mask=None, return_acts=True)
                logits = torch.zeros_like(logits)
                logits[..., self.forced_action] = 50.0
                if mask is not None:
                    logits = logits.masked_fill(~mask, -1e9)
                return (logits, val, acts) if return_acts else (logits, val)

        brain = BiasBrain(self.shared.obs_dim, N_ACTIONS)
        bridge = LiveCommanderBridge(brain="ppo", device="cpu", autonomous=True, ppo_brain=brain)

        mock_bp = SimpleNamespace(
            roles={(607, 441): u_dup},
            known={408: u_dup, 529: u_unique},
            itemized=set(),
            targets=set(),
            ghost_bench_slots=set(),
            bench_failed_slots=set(),
            swap_failed=set(),
            pending_pair=False,
            observed_stage="2-3",
            stats={
                u_dup: {"cost": 1, "range": 1, "slots": 1},
                u_unique: {"cost": 1, "range": 1, "slots": 1},
                u_strong: {"cost": 5, "range": 1, "slots": 1},
            },
            guide=SimpleNamespace(position=lambda name, lv: None),
            can_fit=lambda name, lv, bd: len(bd) < lv,
            equip=lambda frame, bd, strict=False: None,
        )

        # 1. 即使網路偏愛第 0 格同名 1★ u_dup，場上已有 u_dup 且備戰有不重複 u_unique 時，必須改上第 1 格 u_unique
        plan = bridge.choose_board_plan(
            mock_bp,
            None,
            level=2,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700), (529, 700)],
            has_open_space=True,
            stage="2-3",
            allow_equip=False,
        )
        self.assertEqual(plan[0], "BENCH")
        self.assertEqual(plan[1][0], 529)

        # 2. 若備戰席只剩同名 1★ 且場上未滿人口，允許墊檔補滿空位
        mock_bp.known = {408: u_dup}
        plan_fill = bridge.choose_board_plan(
            mock_bp,
            None,
            level=2,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700)],
            has_open_space=True,
            stage="2-3",
            allow_equip=False,
        )
        self.assertIsNotNone(plan_fill)
        self.assertEqual(plan_fill[1][0], 408)

        # 3. 滿人口 SWAP：同費平替無戰力提升時必須被 hysteresis 擋下
        bridge.reset_match()
        brain.forced_action = A_SWAP + 0 * MAX_BOARD + 0
        mock_bp.roles = {(607, 441): u_dup}
        mock_bp.known = {408: u_unique}
        plan_flat = bridge.choose_board_plan(
            mock_bp,
            None,
            level=1,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700)],
            has_open_space=False,
            stage="3-2",
            allow_equip=False,
        )
        # 5 費 u_strong 換 1 費 u_dup 超過 hysteresis 門檻 -> 允許 SWAP
        mock_bp.known = {408: u_strong}
        plan_up = bridge.choose_board_plan(
            mock_bp,
            None,
            level=1,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700)],
            has_open_space=False,
            stage="3-2",
            allow_equip=False,
        )
        self.assertIsNotNone(plan_up)
        self.assertEqual(plan_up[0], "SWAP")

        # 記錄交換後，2 回合內（3-2, 3-3, 3-4）禁止把同一對英雄換回來；3-5 起解除冷卻
        bridge.record_swap(u_strong, u_dup, "3-2")
        self.assertTrue(bridge.is_swap_on_cooldown(u_dup, u_strong, "3-3"))
        self.assertTrue(bridge.is_swap_on_cooldown(u_dup, u_strong, "3-4"))
        self.assertFalse(bridge.is_swap_on_cooldown(u_dup, u_strong, "3-5"))
        plan_blocked = bridge.choose_board_plan(
            mock_bp,
            None,
            level=1,
            used=[],
            board_positions=[(607, 441)],
            bench_positions=[(408, 700)],
            has_open_space=False,
            stage="3-3",
            allow_equip=False,
        )
        self.assertIsNone(plan_blocked)
        _ = plan_flat

    def test_stage_a4_equip_failure_blacklist_switches_recipient(self):
        frame = np.zeros((1057, 1920, 3), np.uint8)
        bp = BoardPlan(0)
        board = [(607, 420), (957, 420)]
        bp.components = lambda _: [(3, (32, 277)), (2, (32, 330))]  # 鎖子甲 + 負極斗篷 -> 石像鬼磐核
        first = bp.equip(frame, board, strict=False)
        self.assertIsNotNone(first)
        first_target = first[2]
        bp.record_equip_failure(first_target)
        second = bp.equip(frame, board, strict=False)
        self.assertIsNotNone(second)
        self.assertNotEqual(second[2], first_target)

    def test_stage_a5_carousel_auto_stop_conditions(self):
        self.assertEqual(
            should_stop_carousel(released=False, zero_candidate_streak=3, ring_track_fail_sec=4.0),
            (False, ""),
        )
        self.assertFalse(
            should_stop_carousel(released=True, zero_candidate_streak=2, ring_track_fail_sec=0.2)[0]
        )
        self.assertTrue(
            should_stop_carousel(released=True, zero_candidate_streak=0, ring_track_fail_sec=2.6)[0]
        )
        self.assertTrue(
            should_stop_carousel(
                released=True, zero_candidate_streak=0, ring_track_fail_sec=0.1, picked_or_transitioned=True
            )[0]
        )
        self.assertFalse(
            should_stop_carousel(released=True, zero_candidate_streak=1, ring_track_fail_sec=1.2)[0]
        )

    def test_stage_a6_augment_roman_ocr_and_single_slot_reroll(self):
        self.assertEqual(normalize_augment_ocr("潘朵拉的備戰席1I"), "潘朵拉的備戰席II")
        self.assertEqual(normalize_augment_ocr("珠光蓮花1I1"), "珠光蓮花III")
        self.assertEqual(normalize_augment_ocr("珠光蓮花I川I"), "珠光蓮花III")
        self.assertEqual(normalize_augment_ocr("珠光蓮花IⅡI"), "珠光蓮花III")
        self.assertEqual(normalize_augment_ocr("對沖基金1+"), "對沖基金+")

        mock_guide = SimpleNamespace(augments={}, global_augments={}, comp={"name": "法師陣"})
        # 情況 1：已有 >= 70 分強卡（珠光蓮花III 暴擊戰力卡），直接秒選不重抽
        mode1, idx1, sc1 = decide_augment_action(
            [("", ""), ("珠光蓮花1I1", "暴擊與法術傷害"), ("死神轉職", "刺客徽章")],
            guide=mock_guide,
            stage="4-2",
            hp=35,
        )
        self.assertEqual(mode1, "PICK")
        self.assertEqual(idx1, 1)
        self.assertGreaterEqual(sc1[1], 70.0)

        # 情況 2：無 >= 70 分卡時，僅單格重抽 < 55 分弱格（4-2 殘血時的純利息經濟卡），保留中間 52~66 分普通卡
        mode2, idx2, sc2 = decide_augment_action(
            [("未知普通增益", "小幅效果"), ("對沖基金1+", "獲得金幣與利息上限"), ("另一張普通卡", "小幅效果")],
            guide=mock_guide,
            stage="4-2",
            hp=30,
            rerolled_slots=set(),
        )
        self.assertEqual(mode2, "REROLL")
        self.assertEqual(idx2, 1)
        self.assertLess(sc2[1], 55.0)

        # 該弱格已重抽過 1 輪後，不再重抽其他 >= 50 分普通卡，直接選最高分
        mode3, idx3, _ = decide_augment_action(
            [("未知普通增益", "小幅效果"), ("對沖基金1+", "獲得金幣與利息上限"), ("另一張普通卡", "小幅效果")],
            guide=mock_guide,
            stage="4-2",
            hp=30,
            rerolled_slots={1},
        )
        self.assertEqual(mode3, "PICK")
        self.assertIn(idx3, (0, 2))

    def test_stage_a7_dirty_match_filter_and_postgame_ocr_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_pt = Path(td) / "ppo_test.pt"
            mem_brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
            bridge = LiveCommanderBridge(brain="ppo", device="cpu", ppo_path=tmp_pt, ppo_brain=mem_brain)
            env = TFTEnv(self.shared, 99)

            def _fill_steps(n):
                bridge.reset_match()
                for k in range(n):
                    o = env.obs()
                    m = env.mask()
                    bridge.ppo_learner.record_step(o, m, int(np.flatnonzero(m)[0]), -0.3, 0.2)

            # 1. sell_misses >= 3 -> 跳過線上更新
            _fill_steps(18)
            self.assertIsNone(bridge.on_match_end(7, rank_confirmed=True, final_gold=10, sell_misses=3))
            self.assertEqual(bridge.ppo_learner.online_updates, 0)
            self.assertIn("sell_misses", bridge.last_skip_reason)
            self.assertFalse(tmp_pt.exists())

            # 2. 結算殘留金幣 > 80 -> 跳過線上更新
            _fill_steps(18)
            self.assertIsNone(bridge.on_match_end(6, rank_confirmed=True, final_gold=124, sell_misses=0))
            self.assertEqual(bridge.ppo_learner.online_updates, 0)
            self.assertIn("gold", bridge.last_skip_reason)

            # 3. 決策步數 < 15 -> 跳過線上更新
            _fill_steps(8)
            self.assertIsNone(bridge.on_match_end(4, rank_confirmed=True, final_gold=10, sell_misses=0))
            self.assertEqual(bridge.ppo_learner.online_updates, 0)
            self.assertIn("steps", bridge.last_skip_reason)

            # 4. 名次未雙幀確認 -> 跳過線上更新
            _fill_steps(18)
            self.assertIsNone(bridge.on_match_end(3, rank_confirmed=False, final_gold=10, sell_misses=0))
            self.assertEqual(bridge.ppo_learner.online_updates, 0)

            # 5. 乾淨正常完賽 -> 執行含 KL 錨點之微調更新並寫入隔離路徑
            _fill_steps(18)
            loss = bridge.on_match_end(2, rank_confirmed=True, final_gold=14, sell_misses=0)
            self.assertIsNotNone(loss)
            self.assertEqual(bridge.ppo_learner.online_updates, 1)
            self.assertTrue(tmp_pt.exists())

        # 6. 2K 全螢幕結算頁備援 OCR（低信心度 0.56 + 殘缺字「再來一」仍可認出一般戰績，積分模式嚴格封鎖）
        frame_2k = np.zeros((1440, 2560, 3), np.uint8)

        def fallback_ocr_normal(tile):
            # 主掃描區 (h=159, w=410) 模擬漏讀，備援寬區 (h=216) 讀出低分「再來一」
            if tile.shape[0] == 159:
                return [], None
            if tile.shape[0] == 216:
                return [([[120, 80]] * 4, "再來一", 0.56)], None
            return [([[60, 30]] * 4, "一般對戰", 0.55), ([[160, 30]] * 4, "第4名", 0.55)], None

        res_ok = normal_results(frame_2k, fallback_ocr_normal)
        self.assertIsNotNone(res_ok)
        self.assertEqual(res_ok[0], "TFT 一般戰績")
        self.assertIn("再來一場", res_ok[2])
        self.assertEqual(res_ok[3], 4)

        def fallback_ocr_ranked(tile):
            if tile.shape[0] == 216:
                return [([[120, 80]] * 4, "再來一", 0.56)], None
            return [([[60, 30]] * 4, "積分對戰", 0.60), ([[160, 30]] * 4, "第2名", 0.60)], None

        self.assertIsNone(normal_results(frame_2k, fallback_ocr_ranked))

    def test_stage_a8_extended_dirty_match_gates_and_event_deduplication(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_pt = Path(td) / "ppo_extended_dirty.pt"
            mem_brain = PPOBrain(self.shared.obs_dim, N_ACTIONS)
            bridge = LiveCommanderBridge(brain="ppo", device="cpu", ppo_path=tmp_pt, ppo_brain=mem_brain)
            env = TFTEnv(self.shared, 123)

            def _settle(**kwargs):
                with redirect_stdout(StringIO()) as output:
                    loss = bridge.on_match_end(2, **kwargs)
                    self.assertIsNone(bridge.on_match_end(2, **kwargs))
                lines = [s for s in output.getvalue().splitlines() if s.startswith("[防污染閘門]")]
                self.assertEqual(len(lines), 1, output.getvalue())
                return loss, lines[0]

            def _fill_steps(n=18):
                bridge.reset_match()
                for _ in range(n):
                    o = env.obs()
                    m = env.mask()
                    bridge.ppo_learner.record_step(o, m, int(np.flatnonzero(m)[0]), -0.1, 0.1)

            # The 12/31 validation numbers are dirty and explain every new gate.
            _fill_steps()
            bridge.draft_confirmed_hits = 0
            bridge.draft_misses = 2
            bridge.draft_unconfirmed = 1
            bridge.orb_unconfirmed_episodes = 15
            bridge.gear_countdown_skips = 9
            loss, line = _settle(final_gold=10, sell_misses=0)
            self.assertIsNone(loss)
            self.assertEqual(line, "[防污染閘門] rank=2 clean=False draft=0/2/1 orb=15 gear=9 "
                             "gaps=0 sell_misses=0 gold=10 steps=18 updated=False reason=" + bridge.last_skip_reason)
            self.assertEqual(bridge.ppo_learner.online_updates, 0)
            for label in ("選秀未通過", "晶球流程未確認入帳", "配裝倒數略過"):
                self.assertIn(label, bridge.last_skip_reason)
            self.assertIn("15", bridge.last_skip_reason)
            self.assertIn("9", bridge.last_skip_reason)

            # Missing gear identifiers create a source gap and block learning.
            _fill_steps()
            self.assertFalse(bridge.record_gear_countdown_skip(None, "日炎"))
            loss, line = _settle(final_gold=10, sell_misses=0)
            self.assertIsNone(loss)
            self.assertIn("clean=False draft=0/0/0 orb=0 gear=0 gaps=1 ", line)
            self.assertIn("updated=False reason=事件來源缺失(配裝倒數略過缺少回合或配方識別", line)
            self.assertEqual(bridge.ppo_learner.online_updates, 0)
            self.assertIn("事件來源缺失", bridge.last_skip_reason)
            self.assertIn("缺少回合或配方識別", bridge.last_skip_reason)

            # One confirmed hit does not protect three combined draft failures.
            bridge.reset_match()
            bridge.draft_confirmed_hits = 1
            bridge.draft_misses = 2
            bridge.draft_unconfirmed = 1
            dirty, reason = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)
            self.assertIn("failures=3", reason)

            # One orb episode, two gear skips, and one draft failure stay clean.
            _fill_steps()
            bridge.draft_confirmed_hits = 1
            bridge.draft_misses = 1
            bridge.draft_unconfirmed = 0
            bridge.orb_unconfirmed_episodes = 1
            bridge.gear_countdown_skips = 2
            bridge.last_observed_gold = 10
            bridge.total_sell_misses = 1
            loss, line = _settle()
            self.assertEqual(line, "[防污染閘門] rank=2 clean=True draft=1/1/0 orb=1 gear=2 "
                             "gaps=0 sell_misses=1 gold=10 steps=18 updated=True reason=-")
            self.assertIsNotNone(loss)
            self.assertEqual(bridge.ppo_learner.online_updates, 1)

            # A previous update must not count again. Explicit zeros override observed values.
            _fill_steps(14)
            bridge.last_observed_gold = 90
            bridge.total_sell_misses = 3
            loss, line = _settle(final_gold=0, sell_misses=0)
            self.assertIsNone(loss)
            self.assertIn("sell_misses=0 gold=0 steps=14 updated=False reason=有效決策步數不足", line)
            self.assertEqual(bridge.ppo_learner.online_updates, 1)

            # Boundary checks for each new threshold.
            bridge.reset_match()
            bridge.draft_confirmed_hits = 1
            bridge.draft_misses = 1
            bridge.draft_unconfirmed = 1
            clean, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertTrue(clean)
            bridge.draft_unconfirmed = 2
            dirty, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)
            bridge.reset_match()
            bridge.draft_confirmed_hits = 0
            bridge.draft_misses = 1
            bridge.draft_unconfirmed = 0
            clean, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertTrue(clean)
            bridge.draft_unconfirmed = 1
            dirty, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)
            bridge.reset_match()
            bridge.draft_confirmed_hits = 1
            bridge.draft_misses = 2
            bridge.draft_unconfirmed = 0
            clean, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertTrue(clean)
            bridge.draft_unconfirmed = 1
            dirty, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)
            bridge.reset_match()
            bridge.orb_unconfirmed_episodes = 1
            clean, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertTrue(clean)
            bridge.orb_unconfirmed_episodes = 2
            dirty, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)
            bridge.reset_match()
            bridge.gear_countdown_skips = 2
            clean, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertTrue(clean)
            bridge.gear_countdown_skips = 3
            dirty, _ = bridge.check_dirty_match(2, final_gold=10, sell_misses=0, valid_steps=15)
            self.assertFalse(dirty)

            # The live event adapters are idempotent and reset per match.
            bridge.reset_match()
            self.assertTrue(bridge.record_draft_outcome("未命中：前後棋名不符", event_id="3-4"))
            self.assertFalse(bridge.record_draft_outcome("未命中：前後棋名不符", event_id="3-4"))
            self.assertEqual(bridge.draft_misses, 1)
            bridge.reset_match()
            self.assertTrue(bridge.record_draft_outcome("未確認：回場棋名不可讀", event_id="3-5"))
            self.assertTrue(bridge.record_draft_outcome("指定棋子命中", event_id="3-5"))
            self.assertEqual(bridge.draft_confirmed_hits, 1)
            self.assertEqual(bridge.draft_unconfirmed, 0)
            bridge.reset_match()
            self.assertTrue(bridge.record_draft_outcome("未確認：組件證據衝突", event_id="3-6"))
            self.assertTrue(bridge.record_draft_outcome("未命中：前後棋名不符", event_id="3-6"))
            self.assertEqual(bridge.draft_misses, 1)
            self.assertEqual(bridge.draft_unconfirmed, 0)
            bridge.reset_match()
            self.assertTrue(bridge.record_draft_outcome("指定棋子命中", event_id="3-7"))
            self.assertFalse(bridge.record_draft_outcome("未確認：回場棋名不可讀", event_id="3-7"))
            self.assertEqual(bridge.draft_confirmed_hits, 1)
            self.assertEqual(bridge.draft_unconfirmed, 0)
            bridge.reset_match()
            self.assertFalse(bridge.record_orb_episode(False, episode_id="unfinished", flow_finished=False))
            self.assertEqual(bridge.orb_unconfirmed_episodes, 0)
            self.assertTrue(bridge.record_orb_episode(False, episode_id="3-4:(100,200)"))
            self.assertFalse(bridge.record_orb_episode(False, episode_id="3-4:(100,200)"))
            self.assertEqual(bridge.orb_unconfirmed_episodes, 1)
            self.assertTrue(bridge.record_gear_countdown_skip("3-4", "日炎"))
            self.assertFalse(bridge.record_gear_countdown_skip("3-4", "日炎"))
            self.assertEqual(bridge.gear_countdown_skips, 1)
            self.assertFalse(bridge.record_gear_countdown_skip(None, "日炎"))
            self.assertEqual(bridge.gear_countdown_skips, 1)
            self.assertTrue(bridge.event_source_gaps)
            bridge.reset_match()
            self.assertEqual(bridge.draft_confirmed_hits, 0)
            self.assertEqual(bridge.draft_misses, 0)
            self.assertEqual(bridge.draft_unconfirmed, 0)
            self.assertEqual(bridge.orb_unconfirmed_episodes, 0)
            self.assertEqual(bridge.gear_countdown_skips, 0)
            self.assertFalse(bridge.event_source_gaps)


if __name__ == "__main__":
    unittest.main()
