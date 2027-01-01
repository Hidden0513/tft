"""實戰橋接層：支援 神經元端到端 PPO 自主大腦（--brain ppo）與 CommanderFly（--brain commander）雙引擎切換。

設計原則：
1. 完整沿用既有 BoardPlan 的座標、雙幀像素驗證、裝備合成與 RecycleTrial 回收流程。
2. 當啟用 --brain ppo（且 ppo_best.pt 存在）時：
   - 所有決策（DEPLOY 上棋、SWAP 替換、SHOP_1..5 買牌、SELL 賣牌、F_LEVEL 升等、D_REROLL 刷牌、WAIT）
     均由 神經元 PPOBrain 直接對原子動作遮罩做前向推論選出，完全不經 UnifiedEvaluator / StrategyWeights。
   - 支援實戰對局中的線上自主強化學習（PPOOnlineLearner）：每回合依血量變化累積獎勵、完賽結算名次安全微調權重，
     未完賽或中途退出自動回滾快照不汙染存檔。
   - 直接輸出 PPOBrain.activity_ui()（全部真實神經元放電）驅動 FLYLOCK 3D 腦波點雲。
3. 當指定 --brain commander（或尚未訓練出 ppo_best.pt 時自動退回）則維持原有 CommanderFly + UnifiedEvaluator 流程。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from typing import Iterable, Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
import torch
from torch.distributions import Categorical

from tft_auto_queue import RANK_REWARDS
from tft_commander import CommanderFly, extract_macro_pn
from tft_evaluator import (
    ActionCandidate,
    Catalog,
    GameState,
    MAX_BENCH,
    MAX_LEVEL,
    StrategyWeights,
    UnifiedEvaluator,
    UnitState,
    simulate_add_unit,
    unit_slots,
)
from tft_ppo_brain import PPOBrain, PPOOnlineLearner, load_brain, load_brain_checkpoint, save_brain
from tft_ppo_env import (
    A_BUY,
    A_DEPLOY,
    A_END,
    A_LEVEL,
    A_RETURN,
    A_REROLL,
    A_SELL_BENCH,
    A_SELL_BOARD,
    A_SWAP,
    MAX_ACTIONS_PER_ROUND,
    MAX_BOARD,
    MAX_ROLLS_PER_ROUND,
    N_ACTIONS,
    Shared,
    action_name,
    stage_to_index,
)
from tft_sim_trainer import objective_combat_power
from tft_think_engine import ThinkEngine

MIN_SWAP_HYSTERESIS = 1.25
MIN_SWAP_LOGIT_MARGIN = 0.35
SWAP_COOLDOWN_ROUNDS = 2
MIN_CLEAN_MATCH_STEPS = 15
MAX_CLEAN_SELL_MISSES = 3
MAX_CLEAN_FINAL_GOLD = 80
DRAFT_ZERO_HIT_FAILURES = 2
MAX_DRAFT_FAILURES = 3
MAX_ORB_UNCONFIRMED_EPISODES = 2
MAX_GEAR_COUNTDOWN_SKIPS = 3


@dataclass(frozen=True)
class LiveDecision:
    act_code: str
    neural_24: list[float]  # 相容舊欄位名；PPO 模式下攜帶完整 正規化神經元活化
    weights: StrategyWeights
    candidate: ActionCandidate
    sell_target: Optional[tuple[int, int, str, str]] = None  # (x, y+48, name, reason)
    summary: str = ""
    level_clicks: int = 0
    review_board: bool = False
    review_shop_for: Optional[str] = None


def _shop_slots_bought_since_roll(used: Sequence[str]) -> set[int]:
    bought: set[int] = set()
    for code in used:
        if code == "D_REROLL":
            bought.clear()
        elif code.startswith("SHOP_"):
            try:
                bought.add(int(code.split("_")[1]) - 1)
            except ValueError:
                pass
    return bought


def _bench_slot_index(x: int) -> int:
    return round((x - 408) / 121)


def _resolve_torch_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


class LiveCommanderBridge:
    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        source_path: Path | str | None = None,
        commander_path: Path | str | None = None,
        ppo_path: Path | str | None = None,
        brain: str = "ppo",
        device: str = "auto",
        autonomous: bool = False,
        think_mode: bool = True,
        catalog: Catalog | None = None,
        commander: Optional[CommanderFly] = None,
        ppo_brain: Optional[PPOBrain] = None,
    ):
        root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        src = Path(source_path) if source_path else (root / "choko_s19_source.json")
        cmd_file = Path(commander_path) if commander_path else (root / "commander_best.npz")
        ppo_file = Path(ppo_path) if ppo_path else (root / "ppo_best.pt")

        self.root = root
        self.device = _resolve_torch_device(device)
        self.autonomous = bool(autonomous)
        self.think_mode = bool(think_mode)
        self.requested_brain = brain
        self.catalog = catalog if catalog is not None else Catalog.from_source_file(src)
        from tft_level_prior import configure_xp
        configure_xp(self.catalog)
        self.evaluator = UnifiedEvaluator(self.catalog)

        self.ppo_path: Path = ppo_file
        self.ppo_extra = {}
        self.ppo_brain: Optional[PPOBrain] = ppo_brain
        self.ppo_shared: Optional[Shared] = None
        self.ppo_learner: Optional[PPOOnlineLearner] = None

        self.commander: Optional[CommanderFly] = commander
        self.commander_path: Path = cmd_file

        if brain in ("ppo", "auto"):
            try:
                shared = Shared(source_path=src if src.exists() else None)
                if self.ppo_brain is None and ppo_file.exists():
                    loaded, self.ppo_extra = load_brain_checkpoint(ppo_file, device=self.device)
                    if loaded.obs_dim == shared.obs_dim and loaded.n_actions == N_ACTIONS:
                        self.ppo_brain = loaded
                    else:
                        print(
                            f"[PPO大腦] {ppo_file.name} 維度 ({loaded.obs_dim}) 與目前環境 ({shared.obs_dim}) 不符，退回 CommanderFly"
                        )
                if self.ppo_brain is not None:
                    self.ppo_brain = self.ppo_brain.to(self.device)
                    self.ppo_brain.eval()
                    self.ppo_shared = shared
                    anchor_brain: Optional[PPOBrain] = None
                    bak_file = ppo_file.with_name(ppo_file.stem + ".backup.pt")
                    if bak_file.exists():
                        try:
                            cand_anc = load_brain(bak_file, device=self.device)
                            if (cand_anc.obs_dim == self.ppo_brain.obs_dim
                                    and cand_anc.n_actions == self.ppo_brain.n_actions
                                    and cand_anc.widths == self.ppo_brain.widths):
                                anchor_brain = cand_anc
                        except Exception:
                            anchor_brain = None
                    if anchor_brain is None:
                        anchor_brain = self.ppo_brain
                    self.ppo_learner = PPOOnlineLearner(
                        self.ppo_brain,
                        device=self.device,
                        lr=8e-6,
                        anchor_model=anchor_brain,
                        kl_coef=0.08,
                    )
                    self.ppo_learner.online_updates = int(self.ppo_extra.get("online_updates", 0))
                    self.ppo_learner.capture_snapshot()
                    print(
                        f"[PPO大腦] 已啟用 {self.ppo_brain.total_neurons} 神經元端到端自主決策大腦 "
                        f"({ppo_file.name if ppo_file.exists() else 'in-memory'}, device={self.device}, "
                        f"PPO 隱藏攻略輸入={self.autonomous})"
                    )
            except Exception as exc:
                print(f"[PPO大腦] 載入失敗（{exc}），自動退回 CommanderFly")
                self.ppo_brain = None
                self.ppo_shared = None
                self.ppo_learner = None

        if self.commander is None and cmd_file.exists():
            try:
                self.commander = CommanderFly.load(cmd_file)
                if self.ppo_brain is None:
                    print(
                        f"[指揮官] 已載入離線演化冠軍 {cmd_file.name} "
                        f"(Gen {self.commander.gen}, 驗證適應度 {self.commander.fitness:+.2f})"
                    )
            except Exception as exc:
                print(f"[指揮官] 載入 {cmd_file.name} 失敗（{exc}），改用預設統一評分權重")
                self.commander = None
        elif self.commander is None and self.ppo_brain is None:
            print("[指揮官] 未偵測到權重檔，使用預設統一評分權重")

        self.active_brain: str = "ppo" if (brain in ("ppo", "auto") and self.ppo_brain is not None) else "commander"

        self.last_level: int = 1
        self.last_hp: Optional[int] = None
        self.last_stage: Optional[str] = None
        self.pvp_wins: int = 0
        self.pvp_total: int = 0
        self.sell_failed_slots: set[int] = set()
        self.failed_shop_slots: set[int] = set()
        self.just_bought_this_stage: set[str] = set()
        self.swap_pair_cooldown: dict[frozenset[str], int] = {}
        self.vayne_returns: dict[tuple[str,str],int] = {}
        self.total_sell_misses: int = 0
        self._round_sell_misses_seen: int = 0
        self.last_observed_gold: Optional[int] = None
        # These counters are fed by the live controller's existing verdicts.
        # They intentionally do not perform OCR or infer an outcome here.
        self.draft_confirmed_hits: int = 0
        self.draft_misses: int = 0
        self.draft_unconfirmed: int = 0
        self.orb_unconfirmed_episodes: int = 0
        self.gear_countdown_skips: int = 0
        self._gear_countdown_skip_keys: set[tuple[str, str]] = set()
        self._recorded_event_ids: set[tuple[str, str]] = set()
        self._draft_event_outcomes: dict[str, str] = {}
        self.event_source_gaps: list[str] = []
        self.last_skip_reason: str = ""
        self._last_recorded_sig: Optional[tuple[str, int, int]] = None
        self._match_settled: bool = False
        self.last_weights: StrategyWeights = StrategyWeights()
        self.last_action_biases: dict[str, float] = {}
        self.last_neural_24: list[float] = [0.05] * (self.ppo_brain.total_neurons if self.active_brain == "ppo" else 96)
        meta_file = root / "choko_meta.json"
        self.think_engine = ThinkEngine(
            self.catalog,
            ppo_brain=self.ppo_brain,
            ppo_shared=self.ppo_shared,
            meta_path=meta_file if meta_file.exists() else None,
            device=self.device,
            autonomous=self.autonomous,
        )
        if self.think_mode and self.think_engine.power_search:
            self.catalog = self.think_engine.catalog
        self.last_think_summary: dict = self.think_engine.build_ui_summary()
        self.unlocks = None
        self.unlock_models = None
        self.unlock_hints = []
        self.augment_hint = ""
        self.last_prep = None
        if self.active_brain == "ppo" and self.ppo_brain.total_neurons == 24576:
            from tft_unlocks import UnlockTracker
            self.unlocks = UnlockTracker(self.catalog)
            try:
                from tft_unlock_models import UnlockModels
                self.unlock_models = UnlockModels()
                print("[解鎖學習] 已驗證 32 個門檻、4 個單步及 8 個多回合模型")
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                print(f"[解鎖學習] 僅保留門檻追蹤 {exc}")
        self.position_model = {}
        if self.think_mode and self.think_engine.power_search:
            try:
                from tft_position_learning import load_positions
                self.position_model = load_positions()
            except (OSError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                print(f"[站位學習] 沿用原有站位 {exc}")

    def persist_ppo(self, reason: str = "實戰自主學習") -> None:
        if self.ppo_brain is None:
            return
        try:
            bak = self.ppo_path.with_name(self.ppo_path.stem + ".backup.pt")
            if self.ppo_path.exists() and not bak.exists():
                shutil.copy2(self.ppo_path, bak)
            updates = self.ppo_learner.online_updates if self.ppo_learner is not None else 0
            save_brain(self.ppo_brain, self.ppo_path, {**self.ppo_extra, "online_updates": updates, "reason": reason})
            print(f"[PPO大腦][自主學習] 已安全更新權重至 {self.ppo_path.name}（{reason}，累計實戰進化 {updates} 場）")
        except Exception as exc:
            print(f"[PPO大腦][自主學習] 存檔失敗：{exc}")

    def persist_commander(self, reason: str = "持續學習") -> None:
        if self.commander is None:
            return
        try:
            bak = self.commander_path.with_name(self.commander_path.stem + ".backup.npz")
            if self.commander_path.exists() and not bak.exists():
                shutil.copy2(self.commander_path, bak)
            self.commander.save(self.commander_path)
            print(
                f"[指揮官][持續學習] 已自動存檔至 {self.commander_path.name}"
                f"（{reason}，累計微調 {getattr(self.commander, 'online_updates', 0)} 次）"
            )
        except Exception as exc:
            print(f"[指揮官][持續學習] 存檔失敗：{exc}")

    def check_dirty_match(
        self,
        rank: Optional[int],
        *,
        rank_confirmed: bool = True,
        final_gold: Optional[int] = None,
        sell_misses: Optional[int] = None,
        valid_steps: Optional[int] = None,
    ) -> tuple[bool, str]:
        """檢查對局是否受手腳故障或殘局汙染；回傳 (is_clean, skip_reason)。"""
        reasons: list[str] = []
        if not rank_confirmed or rank not in RANK_REWARDS:
            reasons.append(
                f"名次未經雙幀確認或無效(rank_confirmed={rank_confirmed}, rank={rank}, "
                "threshold=rank_confirmed=True且rank∈1..8)"
            )
        eff_misses = self.total_sell_misses if sell_misses is None else int(sell_misses)
        if eff_misses >= MAX_CLEAN_SELL_MISSES:
            reasons.append(f"賣出重認失敗過多(sell_misses={eff_misses}>={MAX_CLEAN_SELL_MISSES})")
        eff_gold = self.last_observed_gold if final_gold is None else int(final_gold)
        if eff_gold is not None and eff_gold > MAX_CLEAN_FINAL_GOLD:
            reasons.append(f"結算殘留金幣過高(gold={eff_gold}>{MAX_CLEAN_FINAL_GOLD}，疑似手腳鎖死)")
        eff_steps = (
            (len(self.ppo_learner.act_buf) if self.ppo_learner is not None else 0)
            if valid_steps is None
            else int(valid_steps)
        )
        if eff_steps < MIN_CLEAN_MATCH_STEPS:
            reasons.append(f"有效決策步數不足(steps={eff_steps}<{MIN_CLEAN_MATCH_STEPS})")

        draft_failures = self.draft_misses + self.draft_unconfirmed
        if ((self.draft_confirmed_hits == 0 and draft_failures >= DRAFT_ZERO_HIT_FAILURES)
                or draft_failures >= MAX_DRAFT_FAILURES):
            reasons.append(
                "選秀未通過("
                f"draft_confirmed_hits={self.draft_confirmed_hits}, "
                f"draft_misses={self.draft_misses}, "
                f"draft_unconfirmed={self.draft_unconfirmed}, "
                f"failures={draft_failures}, "
                f"threshold=zero_hit+{DRAFT_ZERO_HIT_FAILURES}或failures>={MAX_DRAFT_FAILURES})"
            )
        if self.orb_unconfirmed_episodes >= MAX_ORB_UNCONFIRMED_EPISODES:
            reasons.append(
                f"晶球流程未確認入帳(orb_unconfirmed_episodes={self.orb_unconfirmed_episodes}"
                f">={MAX_ORB_UNCONFIRMED_EPISODES})"
            )
        if self.gear_countdown_skips >= MAX_GEAR_COUNTDOWN_SKIPS:
            reasons.append(
                f"配裝倒數略過(gear_countdown_skips={self.gear_countdown_skips}"
                f">={MAX_GEAR_COUNTDOWN_SKIPS}，以回合＋配方去重)"
            )
        if self.event_source_gaps:
            reasons.append(
                "事件來源缺失(" + "; ".join(self.event_source_gaps)
                + "; threshold=event_source_gaps非空)"
            )
        return (not reasons, "；".join(reasons))

    def record_draft_outcome(self, verdict: str, *, event_id: Optional[str] = None) -> bool:
        """記錄選秀結果，允許同一事件由未確認升級為最終判定。"""
        if verdict == "指定棋子命中":
            outcome = "hit"
        elif str(verdict).startswith("未命中"):
            outcome = "miss"
        else:
            outcome = "unconfirmed"
        if event_id is None:
            if outcome == "hit":
                self.draft_confirmed_hits += 1
            elif outcome == "miss":
                self.draft_misses += 1
            else:
                self.draft_unconfirmed += 1
            return True
        event_key = str(event_id)
        prior = self._draft_event_outcomes.get(event_key)
        if prior in ("hit", "miss"):
            # A final verdict is sticky. A later OCR miss must not erase it.
            return False
        if prior == outcome:
            return False
        if prior == "unconfirmed":
            self.draft_unconfirmed -= 1
        if outcome == "hit":
            self.draft_confirmed_hits += 1
        elif outcome == "miss":
            self.draft_misses += 1
        else:
            self.draft_unconfirmed += 1
        self._draft_event_outcomes[event_key] = outcome
        return True

    def record_orb_episode(self, confirmed: bool, *, episode_id: Optional[str] = None,
                           flow_finished: bool = True) -> bool:
        """在既有拾取流程明确结束後記錄未確認入帳，絕不以點擊次數替代。"""
        if not flow_finished:
            return False
        key = ("orb", str(episode_id)) if episode_id is not None else None
        if key is not None and key in self._recorded_event_ids:
            return False
        if key is not None:
            self._recorded_event_ids.add(key)
        if not confirmed:
            self.orb_unconfirmed_episodes += 1
        return True

    def record_gear_countdown_skip(self, round_id: Optional[str], recipe: Optional[str]) -> bool:
        """記錄配裝倒數略過，只有既有回合與配方識別都存在才計數。"""
        if not round_id or not recipe:
            detail = "配裝倒數略過缺少回合或配方識別，未計數"
            if detail not in self.event_source_gaps:
                self.event_source_gaps.append(detail)
            return False
        key = (str(round_id), str(recipe))
        if key in self._gear_countdown_skip_keys:
            return False
        self._gear_countdown_skip_keys.add(key)
        self.gear_countdown_skips = len(self._gear_countdown_skip_keys)
        return True

    def gate_summary(
        self, rank: int, *, is_clean: bool, final_gold: Optional[int],
        sell_misses: int, valid_steps: int, updated: bool,
    ) -> str:
        """單行結算摘要。選秀依序為命中、未命中、未確認，缺失來源詳見 reason。"""
        reason = " ".join(self.last_skip_reason.splitlines()) or "-"
        return (
            f"[防污染閘門] rank={rank} clean={is_clean} "
            f"draft={self.draft_confirmed_hits}/{self.draft_misses}/{self.draft_unconfirmed} "
            f"orb={self.orb_unconfirmed_episodes} gear={self.gear_countdown_skips} "
            f"gaps={len(self.event_source_gaps)} sell_misses={sell_misses} "
            f"gold={final_gold} steps={valid_steps} updated={updated} reason={reason}"
        )

    def on_match_end(
        self,
        rank: int,
        *,
        rank_confirmed: bool = True,
        final_gold: Optional[int] = None,
        sell_misses: Optional[int] = None,
    ) -> Optional[float]:
        """完賽讀到正式名次 (1..8) 時經髒局過濾後觸發端到端 PPO 自主學習更新並存檔。"""
        if self._match_settled:
            return None
        if self.active_brain == "ppo" and self.ppo_learner is not None:
            # 更新和回滾都會清空軌跡，先保留本場實際送進閘門的數字。
            n_steps = len(self.ppo_learner.act_buf)
            updates_before = self.ppo_learner.online_updates
            final_gold = self.last_observed_gold if final_gold is None else int(final_gold)
            sell_misses = self.total_sell_misses if sell_misses is None else int(sell_misses)
            is_clean, reason = self.check_dirty_match(
                rank,
                rank_confirmed=rank_confirmed,
                final_gold=final_gold,
                sell_misses=sell_misses,
                valid_steps=n_steps,
            )
            self._match_settled = True
            self.last_skip_reason = reason
            try:
                if not is_clean:
                    print(f"[PPO大腦][防汙染] 跳過本場線上更新並回滾快照：{reason}")
                    self.ppo_learner.restore_snapshot()
                    return None
                term_r = RANK_REWARDS[rank] / 10.0
                loss = self.ppo_learner.finish_episode_update(
                    terminal_reward=term_r,
                    min_steps=MIN_CLEAN_MATCH_STEPS,
                    epochs=2,
                )
                self.persist_ppo(f"完賽第 {rank} 名 ({n_steps} 步決策)")
                return loss
            finally:
                print(self.gate_summary(
                    rank, is_clean=is_clean, final_gold=final_gold, sell_misses=sell_misses,
                    valid_steps=n_steps, updated=self.ppo_learner.online_updates > updates_before,
                ))
        if rank in RANK_REWARDS:
            self._match_settled = True
        return None

    def abort_match(self) -> None:
        """中途離開或未完賽：回滾本場未結算權重快照，嚴防殘局汙染大腦。"""
        if self.ppo_learner is not None and not self._match_settled:
            self.ppo_learner.restore_snapshot()

    def reset_match(self) -> None:
        self.unlock_hints = []
        self.augment_hint = ""
        self.last_prep = None
        if getattr(self, "unlocks", None) is not None:
            self.unlocks = type(self.unlocks)(self.catalog)
        if self.active_brain == "ppo" and self.ppo_learner is not None:
            if not self._match_settled:
                # 若上一場未讀到結算名次，安全丟棄未結算軌跡並回滾快照
                self.ppo_learner.restore_snapshot()
            self.ppo_learner.capture_snapshot()
        elif self.pvp_total > 0 and self.commander is not None:
            self.persist_commander(f"完賽存檔 勝場={self.pvp_wins}/{self.pvp_total}")

        self.last_level = 1
        self.last_hp = None
        self.last_stage = None
        self.pvp_wins = 0
        self.pvp_total = 0
        self.sell_failed_slots.clear()
        self.live_xp = 0
        self.failed_shop_slots.clear()
        self.just_bought_this_stage.clear()
        self.swap_pair_cooldown.clear()
        self.vayne_returns.clear()
        self.total_sell_misses = 0
        self._round_sell_misses_seen = 0
        self.last_observed_gold = None
        self.draft_confirmed_hits = 0
        self.draft_misses = 0
        self.draft_unconfirmed = 0
        self.orb_unconfirmed_episodes = 0
        self.gear_countdown_skips = 0
        self._gear_countdown_skip_keys.clear()
        self._recorded_event_ids.clear()
        self._draft_event_outcomes.clear()
        self.event_source_gaps.clear()
        self.last_skip_reason = ""
        self._last_recorded_sig = None
        self._match_settled = False
        if self.commander is not None and hasattr(self.commander, "reset_memory"):
            self.commander.reset_memory()
        self.catalog.combat_context = None
        self.think_engine.reset_match()
        self.last_think_summary = self.think_engine.build_ui_summary()

    def on_stage_change(self, stage: str, hp: Optional[int]) -> None:
        if stage and stage != self.last_stage:
            self.unlock_hints = []
            self.augment_hint = ""
            if getattr(self, "unlocks", None) is not None:
                self.unlocks.stage_transition(self.last_stage, stage, hp)
            if (
                self.last_stage
                and not self.last_stage.startswith("1-")
                and not self.last_stage.endswith(("-4", "-7"))
                and self.last_hp is not None
                and hp is not None
            ):
                self.pvp_total += 1
                if hp >= self.last_hp:
                    self.pvp_wins += 1
                    if self.active_brain == "ppo" and self.ppo_learner is not None:
                        self.ppo_learner.add_reward(0.03)
                    elif self.commander is not None and hasattr(self.commander, "online_learn"):
                        self.commander.online_learn(0.25)
                else:
                    drop = self.last_hp - hp
                    if 0 < drop <= 40:
                        if self.active_brain == "ppo" and self.ppo_learner is not None:
                            self.ppo_learner.add_reward(-0.0025 * drop)
                        elif self.commander is not None and hasattr(self.commander, "online_learn"):
                            self.commander.online_learn(-min(1.0, drop / 12.0))
                if self.active_brain != "ppo" and self.pvp_total % 4 == 0:
                    self.persist_commander(f"對局中第 {self.pvp_total} 回合")
            self.last_stage = stage
            self.sell_failed_slots.clear()
            self.live_xp = int(getattr(self, 'live_xp', 0)) + 2
            self.failed_shop_slots.clear()
            self.just_bought_this_stage.clear()
            self._round_sell_misses_seen = 0
            self._last_recorded_sig = None
        if hp is not None and 0 < hp <= 100:
            self.last_hp = int(hp)
        self.think_engine.on_stage_change(stage, hp)

    @property
    def recent_win_rate(self) -> float:
        return self.pvp_wins / float(self.pvp_total) if self.pvp_total > 0 else 0.5

    def on_level_click(self, clicks: int = 1) -> None:
        self.live_xp = int(getattr(self, "live_xp", 0)) + 4 * max(1, int(clicks))

    def sync_level(self, observed_level: Optional[int], board_len: int,
                   observed_xp: Optional[int] = None, observed_need: Optional[int] = None) -> int:
        prev_lv = int(getattr(self, "last_level", 1) or 1)
        if observed_level is not None and 1 <= int(observed_level) <= MAX_LEVEL:
            obs_lv = int(observed_level)
            if obs_lv > prev_lv:
                need = sum(self.catalog.xp_needed(lv) for lv in range(prev_lv, obs_lv))
                self.live_xp = max(0, int(getattr(self, "live_xp", 0)) - need)
            self.last_level = max(self.last_level, obs_lv)
            if (obs_lv == self.last_level and observed_xp is not None
                    and observed_need == self.catalog.xp_needed(obs_lv)
                    and 0 <= observed_xp < observed_need):
                self.live_xp = observed_xp
        return max(self.last_level, min(MAX_LEVEL, max(1, int(board_len))))

    # ------------------------------------------------------------------
    # PPO 端到端編碼與記錄工具
    # ------------------------------------------------------------------
    def _encode_ppo_state(self, state: GameState, used: Sequence[str]) -> np.ndarray:
        assert self.ppo_shared is not None
        st_str = state.stage or (self.last_stage or "2-1")
        s_idx, major, minor = stage_to_index(st_str)
        is_pve = (major == 1) or (minor == 7)
        is_carousel = (major >= 2) and (minor == 4)
        hp_val = state.hp if state.hp is not None else (self.last_hp if self.last_hp is not None else 100)
        return self.ppo_shared.encode_obs(
            hp=hp_val,
            gold=max(0, int(state.gold or 0)),
            level=state.level,
            xp=state.xp,
            streak=state.streak,
            s_idx=s_idx,
            major=major,
            minor=minor,
            is_pve=is_pve,
            is_carousel=is_carousel,
            actions_this_round=min(MAX_ACTIONS_PER_ROUND, len(used)),
            rolls_this_round=min(MAX_ROLLS_PER_ROUND, used.count("D_REROLL")),
            board=state.board[:MAX_BOARD],
            bench=state.bench[:MAX_BENCH],
            shop=state.shop[:5],
            win_rate=self.recent_win_rate,
            core_targets=state.core_targets,
            flex_targets=state.flex_targets,
            hide_guide=self.autonomous,
        )

    def _record_ppo_action(
        self,
        stage: str,
        used_len: int,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        action: int,
        logits_1d: torch.Tensor,
        val_scalar: float,
    ) -> None:
        if self.ppo_learner is None or action == A_END:
            return
        sig = (stage, used_len, action)
        if sig == self._last_recorded_sig:
            return
        self._last_recorded_sig = sig
        dist = Categorical(logits=logits_1d)
        lp = float(dist.log_prob(torch.tensor(action, device=self.device)).item())
        self.ppo_learner.record_step(obs_np, mask_np, action, lp, val_scalar)

    # ------------------------------------------------------------------
    def infer_weights(
        self,
        state: GameState,
        *,
        locked: bool,
        shop_hits: Optional[Sequence[float]] = None,
    ) -> tuple[StrategyWeights, list[float]]:
        pn = extract_macro_pn(
            state,
            self.catalog,
            locked=locked,
            shop_hits=shop_hits,
            recent_win_rate=self.recent_win_rate,
        )
        if self.commander is not None:
            weights, raw_mbon, neural_96 = self.commander.forward(pn)
            self.last_action_biases = self.commander.action_biases_from_raw(raw_mbon)
        else:
            weights = StrategyWeights()
            self.last_action_biases = {}
            pn_vis = np.clip(pn.reshape(8, 3).max(axis=1) * 1.15, 0.12, 1.0)
            neural_96 = np.concatenate([pn_vis, np.full(88, 0.35, dtype=np.float32)]).tolist()
        self.last_weights = weights
        if self.active_brain != "ppo":
            self.last_neural_24 = neural_96
        return weights, self.last_neural_24

    def format_routes(self) -> str:
        if self.think_mode:
            return self.think_engine.format_routes_brief()
        return "零攻略純自主" if self.autonomous else "傳統鎖陣"

    def deliberate_background(
        self,
        gold: Optional[int] = None,
        hp: Optional[int] = None,
        stage: str = "",
        *,
        force: bool = False,
    ) -> tuple[list[float], dict]:
        """戰鬥與待機期間執行 2~3 Hz 反事實背景推演，維持 神經元動態活化與思考摘要同步。"""
        activity_vec, summary = self.think_engine.background_deliberate(
            gold=gold,
            hp=hp,
            stage=stage or (self.last_stage or "2-1"),
            force=force,
        )
        self.last_think_summary = summary
        if self.active_brain == "ppo" and self.ppo_brain is not None:
            self.last_neural_24 = activity_vec
            return activity_vec, summary
        if self.commander is not None:
            st = GameState(
                level=self.last_level,
                gold=max(0, int(gold or 0)),
                stage=stage or (self.last_stage or "2-1"),
                hp=hp if hp is not None else self.last_hp,
            )
            pn = extract_macro_pn(st, self.catalog, recent_win_rate=self.recent_win_rate)
            self.last_neural_24 = self.commander.activity(pn)
        return list(self.last_neural_24), summary

    def pulse(self, gold: Optional[int] = None, hp: Optional[int] = None, stage: str = "") -> list[float]:
        """非決策畫面時回傳 大腦反事實推演或指揮官真實神經活化，供 FLYLOCK 3D 儀表板顯示。"""
        if self.think_mode:
            vec, _ = self.deliberate_background(gold=gold, hp=hp, stage=stage)
            return vec
        st = GameState(
            level=self.last_level,
            gold=max(0, int(gold or 0)),
            stage=stage or (self.last_stage or "2-1"),
            hp=hp if hp is not None else self.last_hp,
        )
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(st, ())
            obs_t = torch.as_tensor(obs_np[None], device=self.device)
            self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
            return self.last_neural_24
        if self.commander is None:
            return list(self.last_neural_24)
        pn = extract_macro_pn(st, self.catalog, recent_win_rate=self.recent_win_rate)
        self.last_neural_24 = self.commander.activity(pn)
        return self.last_neural_24

    def record_swap(self, bench_name: Optional[str], board_name: Optional[str], stage: str) -> None:
        """記錄剛完成的一對互換英雄，2 回合內禁止再把它們互換回去。"""
        if not bench_name or not board_name or bench_name == board_name:
            return
        cur_seq = stage_to_index(stage or (self.last_stage or "2-1"))[0]
        self.swap_pair_cooldown[frozenset((bench_name, board_name))] = cur_seq
        self.vayne_returns.pop((bench_name,board_name),None)
        self.vayne_returns.pop((board_name,bench_name),None)
        coach = getattr(getattr(self,"think_engine",None),"five",None)
        if (coach and coach.learning and coach.primary and coach.primary["name"]=="葛汎"
                and "汎" in coach.missing and board_name not in coach.primary["core"]
                and bench_name not in coach.primary["core"] and coach.finish_margin>3.
                and any(stars and bench_name in members and board_name not in members
                        for members,_,stars in coach.unlock_goals)):
            # record_swap is called only after both ends of the drag were verified.
            self.vayne_returns[board_name,bench_name] = cur_seq

    def can_restore_after_vayne(self, incoming, outgoing, stage, gain):
        """Allow a profitable reverse swap after the unlock, never within one round."""
        previous = self.vayne_returns.get((incoming,outgoing))
        return bool(previous is not None and stage and gain>=.5
                    and 0 < stage_to_index(stage)[0]-previous <= SWAP_COOLDOWN_ROUNDS
                    and self.unlocks and ("Vayne" in self.unlocks.opened or
                                          "Vayne" in self.unlocks.observed))

    def is_swap_on_cooldown(self, bench_name: Optional[str], board_name: Optional[str], stage: str) -> bool:
        if not bench_name or not board_name:
            return False
        key = frozenset((bench_name, board_name))
        prev_seq = self.swap_pair_cooldown.get(key)
        if prev_seq is None:
            return False
        cur_seq = stage_to_index(stage or (self.last_stage or "2-1"))[0]
        return 0 <= (cur_seq - prev_seq) <= SWAP_COOLDOWN_ROUNDS

    def _swap_net_gain(self, state: GameState, bi: int, fj: int, bn: str, fn: str) -> float:
        """計算以備戰席 bi (bn) 替換場上 fj (fn) 的客觀戰力＋目標契合淨增益（hysteresis 門檻用）。"""
        cur_p = objective_combat_power(state.board, self.catalog)
        bu = state.bench[bi]
        replaced_u = replace(bu, name=bn, slot_key=state.board[fj].slot_key)
        new_board = state.board[:fj] + (replaced_u,) + state.board[fj + 1:]
        new_p = objective_combat_power(new_board, self.catalog)
        target_bonus = 0.0
        if not self.autonomous:
            in_aff = 1.6 if bn in state.core_targets else (0.9 if bn in state.flex_targets else 0.0)
            out_aff = 1.6 if fn in state.core_targets else (0.9 if fn in state.flex_targets else 0.0)
            target_bonus = in_aff - out_aff
        return (new_p - cur_p) + target_bonus

    def _compute_place_dest(self, board_plan, name: Optional[str], safe_level: int, board, front, back, front_dest):
        if self.position_model:
            from tft_position_learning import placement
            dest = placement(self.position_model, board_plan, board, name)
            if dest:
                return dest
        suggested = board_plan.guide.position(name, safe_level)
        ranged = board_plan.stats.get(name, {}).get("range", 1) > 2
        place_dest = front_dest
        if ranged:
            place_dest = next(
                (
                    (u, 635)
                    for u in (1305, 607, 1195, 722, 1080, 836, 957)
                    if all(abs(u - v) > 85 for v, _ in back)
                ),
                None,
            )
        if suggested:
            row, col = suggested
            if ranged and row < 2:
                row = 3
            tx = (607, 722, 836, 957, 1080, 1195, 1305)[col]
            ty = (410, 480, 555, 635)[row]
            if all(abs(u - tx) > 85 or abs(v + 48 - ty) > 52 for u, v in board):
                place_dest = (tx, ty)
        if not place_dest:
            row_order = (635, 555, 480, 410) if ranged else (441, 480, 555, 635)
            col_order = (
                (1305, 607, 1195, 722, 1080, 836, 957)
                if ranged
                else (957, 1080, 836, 1195, 722, 1305, 607)
            )
            place_dest = next(
                (
                    (tx, ty)
                    for ty in row_order
                    for tx in col_order
                    if all(abs(u - tx) > 85 or abs(v + 48 - ty) > 52 for u, v in board)
                ),
                None,
            )
        return place_dest

    def choose_board_plan(
        self,
        board_plan,
        frame,
        level: Optional[int],
        used: Sequence[str],
        *,
        board_positions: Optional[Sequence[tuple[int, int]]] = None,
        bench_positions: Optional[Sequence[tuple[int, int]]] = None,
        has_open_space: Optional[bool] = None,
        stage: str = "",
        hp: Optional[int] = None,
        gold: Optional[int] = None,
        streak: int = 0,
        core_names: Iterable[str] = (),
        shop_names: Sequence[Optional[str]] = (),
        allow_equip: bool = True,
    ):
        """決定 BENCH / POSITION / SWAP / EQUIP，回傳與 BoardPlan.plan() 完全相容的 tuple。"""
        if board_positions is None or bench_positions is None:
            from tft_board import roster

            board, bench = roster(frame)
        else:
            board, bench = list(board_positions), list(bench_positions)

        if not bench or not board:
            return None
        population = board_plan.population_bars(board) if getattr(board_plan,"pinata",False) is True else board
        safe_level = self.sync_level(level, len(population))
        if not level or len(population) > safe_level:
            return None

        if has_open_space is None:
            from tft_board import has_space

            open_space = has_space(frame)
        else:
            open_space = bool(has_open_space)

        state = GameState.from_board_plan(
            board_plan,
            board_positions=population,
            bench_positions=bench,
            shop_names=shop_names,
            gold=gold,
            level=safe_level,
            stage=stage,
            hp=hp,
            streak=streak,
            core_names=core_names,
            catalog=self.catalog,
        )

        search = self.think_mode and self.think_engine.power_search
        occupied = sum(unit_slots(u, self.catalog) for u in state.board)
        # Live bars can disappear for an entire round. Counts alone are only
        # useful in simulations with no HUD. An actual drop needs a blue gap.
        can_deploy = (frame is None or open_space) and occupied < safe_level
        front = [p for p in board if p[1] < 475]
        back = [p for p in board if p[1] >= 475]

        def front_target():
            for x in (957, 1080, 836, 1195, 722, 1305, 607):
                if all(abs(x - u) > 85 for u, _ in front):
                    return (x, 441)
            return None

        front_dest = front_target()

        board_known_names = {
            (self.catalog.resolve(n) or n)
            for n in [u.name for u in state.board] + ([] if search else list(board_plan.roles.values()))
            if n
        }

        comp_ids = (
            [int(cid) for cid, _ in board_plan.components(frame)]
            if (frame is not None and callable(getattr(board_plan, "components", None)))
            else []
        )
        if self.think_mode:
            state = self._with_equipment(state, board_plan)
            if self.think_engine.power_search:
                self.think_engine.shop_tracker = getattr(self,"unlocks",None)
            routes = self.think_engine.update_comp_routes(state, component_ids=comp_ids)
            if self.think_engine.five:
                self.think_engine.five.bind(board_plan)
                board_plan.formation_level = safe_level
                board_plan.targets = set().union(*self.think_engine.dynamic_target_sets())
            c_set, f_set = self.think_engine.dynamic_target_sets()
            if not self.autonomous:
                state = replace(state, core_targets=c_set, flex_targets=f_set)
                if routes:
                    board_plan.targets = set(c_set | f_set)
                    guide_obj = getattr(board_plan, "guide", None)
                    if guide_obj is not None and callable(getattr(guide_obj, "choose", None)):
                        try:
                            guide_obj.choose(routes[0].name)
                        except Exception:
                            pass
            self.last_think_summary = self.think_engine.build_ui_summary(deliberating=False)

        # ==============================================================
        # 模式 T：ThinkEngine 統一價值評分＋動態路線棋盤規劃（共用工作記憶）
        # ==============================================================
        if self.think_mode:
            board_vals, bench_vals = self.think_engine.valuate_units(state)
            obs_np = None
            obs_t = None
            if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
                obs_np = self._encode_ppo_state(state, used)
                obs_t = torch.as_tensor(obs_np[None], device=self.device)

            # 1. 上棋（DEPLOY）：依統一保留價值 + 先驗挑最強非重複棋上場
            # A level or merge can open another slot after the old two-drag limit.
            deploy_limit = max(2, safe_level) if search else 2
            if can_deploy and used.count("BENCH") < deploy_limit:
                unique_dep: dict[int, tuple[int, int, Optional[str], int]] = {}
                unknown_dep: dict[int, tuple[int, int, Optional[str], int]] = {}
                dup_dep: dict[int, tuple[int, int, Optional[str], int]] = {}
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    bslot_i = _bench_slot_index(bx)
                    if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(
                        board_plan, "bench_failed_slots", ()
                    ):
                        continue
                    name = board_plan.known.get(bx) or bu.name
                    if occupied + unit_slots(bu, self.catalog) > safe_level or not board_plan.can_fit(name, safe_level, board):
                        continue
                    resolved_n = (self.catalog.resolve(name) or name) if name else None
                    if resolved_n is None:
                        unknown_dep[A_DEPLOY + bi] = (bx, by, name, bi)
                    elif resolved_n in board_known_names and (bu.star <= 1 or self.think_engine.power_search):
                        dup_dep[A_DEPLOY + bi] = (bx, by, name, bi)
                    else:
                        unique_dep[A_DEPLOY + bi] = (bx, by, name, bi)
                valid_dep_slots = unique_dep or unknown_dep or dup_dep
                if valid_dep_slots:
                    dep_mask = np.zeros(N_ACTIONS, dtype=bool)
                    for act_k in valid_dep_slots:
                        dep_mask[act_k] = True
                    logits_1d = None
                    val_s = 0.0
                    if obs_t is not None and self.ppo_brain is not None:
                        with torch.no_grad():
                            logits, val = self.ppo_brain(obs_t, torch.as_tensor(dep_mask[None], device=self.device))
                            self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                        logits_1d = logits[0]
                        val_s = float(val[0].item())
                        lp_dep = torch.log_softmax(logits_1d, dim=-1).cpu().numpy()
                    else:
                        lp_dep = np.zeros(N_ACTIONS, dtype=np.float32)

                    # Compare the actual combat delta of filling this slot, not just
                    # the reserve value of holding a pair for a later upgrade.
                    deploy_power = {}
                    if self.think_engine.power_search:
                        for ak, (_, _, _, idx) in valid_dep_slots.items():
                            deploy_power[ak] = objective_combat_power(state.board + (state.bench[idx],), self.catalog)
                            if self.think_engine.five:
                                deploy_power[ak] += self.think_engine.five.strong.get(state.bench[idx].name,0.)
                                deploy_power[ak] += self.think_engine.five.bonus.get(state.bench[idx].name,0.)
                                if self.think_engine.five.smeech_finish(state.board,state.board+(state.bench[idx],)):
                                    deploy_power[ak] += min(5.,.035*objective_combat_power(state.board,self.catalog))
                    # When filling a real gap, prefer a distinct final unlock
                    # helper over another already represented champion.
                    coach = self.think_engine.five
                    finishers = [ak for ak,(_,_,name,_) in valid_dep_slots.items()
                                 if search and coach and name in coach.unlock_finishers]
                    best_a = max(
                        finishers or valid_dep_slots.keys(),
                        key=lambda ak: (
                            deploy_power.get(ak, 0.),
                            bench_vals[valid_dep_slots[ak][3]].score + 0.45 * max(-3.0, float(lp_dep[ak]))
                        ),
                    )
                    bx, by, name, _ = valid_dep_slots[best_a]
                    if finishers:
                        print(f"[解鎖補位] {stage} 候選={name}{coach.unlock_trace} 等待實際上場覆核")
                    place_dest = self._compute_place_dest(
                        board_plan, name, safe_level, board, front, back, front_dest
                    )
                    if place_dest:
                        if obs_np is not None and logits_1d is not None:
                            self._record_ppo_action(stage, len(used), obs_np, dep_mask, best_a, logits_1d, val_s)
                        return "BENCH", (bx, by + 47), place_dest, len(board)

            # Finish the verified recipe before moving either the holder or its substitutes.
            pending = getattr(board_plan, "pending_pair", None)
            priority = used and used[-1] == "EQUIP_WINDOW"
            if search and (pending or priority) and allow_equip and frame is not None and used.count("EQUIP") < 4:
                finish = board_plan.equip(frame, board, strict=False)
                if finish:
                    return finish

            # 2. Both directions use the same verified empty-tile drag path.
            move = None
            if self.position_model:
                from tft_position_learning import correction
                move = correction(self.position_model, board_plan, board, used)
                if move and not search:
                    return move
            melee_back = [
                p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
            ]
            if not self.position_model and len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
                x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
                return "POSITION", (x, y + 48), front_dest, len(front)

            # 3. 滿人口替換（SWAP）：統一價值 + 淨戰力提升門檻 + 2 回合冷卻 + 禁重複 1★
            if (occupied == safe_level and (not pending or search)
                    and used.count("SWAP") < (2 if search else 1)):
                sw_mask = np.zeros(N_ACTIONS, dtype=bool)
                sw_mask[A_END] = True
                swap_meta: dict[int, tuple[int, int, int, int, str, str, float]] = {}
                pairs = (self.think_engine.lineup_pair_scores(state.board,state.bench,live=True)
                         if search and self.think_engine.five and "SWAP" not in used else {})
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    slot = _bench_slot_index(bx)
                    if search and (slot in getattr(board_plan, "ghost_bench_slots", ())
                                   or slot in getattr(board_plan, "bench_failed_slots", ())):
                        continue
                    bn = board_plan.known.get(bx) or bu.name
                    if not bn or unit_slots(bu, self.catalog) != 1 or board_plan.stats.get(bn, {}).get("slots", 1) != 1:
                        continue
                    res_bn = self.catalog.resolve(bn) or bn
                    for fj, fu in enumerate(state.board[:MAX_BOARD]):
                        if fu.slot_key is None:
                            continue
                        fx, fy = fu.slot_key
                        fn = board_plan.roles.get((fx, fy)) or fu.name
                        if pending and abs(pending[1][0] - fx) < 30 and abs(pending[1][1] - fy) < 32:
                            continue
                        if not fn or fn==bn:
                            continue
                        if search and getattr(board_plan,"gear_caution",None) and board_plan.missing_gear_evidence((fx,fy),fn):
                            continue
                        equipped=((fx,fy) in board_plan.itemized or fu.items>0
                                  or (fx,fy) in getattr(board_plan,"visible_items",()))
                        floor = self.think_engine.equipped_swap_floor(bu,fu,live=True) if equipped and search else None
                        if equipped and floor is None:
                            continue
                        if unit_slots(fu, self.catalog) != 1 or board_plan.stats.get(fn, {}).get("slots", 1) != 1:
                            continue
                        res_fn = self.catalog.resolve(fn) or fn
                        other_board_names = {
                            (self.catalog.resolve(u.name) or u.name)
                            for k_j, u in enumerate(state.board[:MAX_BOARD])
                            if k_j != fj and u.name
                        }
                        if not search:
                            other_board_names.update(self.catalog.resolve(rn) or rn
                                                     for rp, rn in board_plan.roles.items()
                                                     if rp != (fx, fy) and rn)
                        if res_bn == res_fn:
                            continue
                        if (bu.star <= 1 or self.think_engine.power_search) and res_bn in other_board_names:
                            continue
                        cooldown = self.is_swap_on_cooldown(res_bn,res_fn,stage)
                        if cooldown and not (search and bu.verified_live_star and fu.verified_live_star):
                            continue
                        net_gain = self._swap_net_gain(state, bi, fj, res_bn, res_fn)
                        if cooldown and not self.can_restore_after_vayne(res_bn,res_fn,stage,net_gain):
                            continue
                        if equipped and net_gain<floor:
                            continue
                        if (search and net_gain < 0 and self.think_engine.five
                                and (not fu.verified_live_star or not bu.verified_live_star)):
                            continue
                        val_diff = (
                            (bench_vals[bi].score if bi < len(bench_vals) else 0.0)
                            - (board_vals[fj].score if fj < len(board_vals) else 0.0)
                        )
                        combined_gain = net_gain + 0.12 * val_diff
                        replaces_duplicate = self.think_engine.power_search and res_fn in other_board_names
                        if search:
                            if (not self.think_engine.five
                                    and not self.think_engine.swap_worthwhile(net_gain, replaces_duplicate)):
                                continue
                            # Use the same bounded transition score as the offline planner.
                            combined_gain = net_gain + (0.75 if replaces_duplicate else 0.)
                            if self.think_engine.five:
                                trial = state.board[:fj] + (bu,) + state.board[fj+1:]
                                combined_gain = self.think_engine.transition_score(
                                    state.board,trial,res_bn,res_fn,net_gain,replaces_duplicate)
                                if (bi,fj) in pairs and net_gain>=0 and not equipped:
                                    combined_gain = max(combined_gain or 0.,pairs[bi,fj])
                                if combined_gain is None:
                                    continue
                        elif net_gain < MIN_SWAP_HYSTERESIS:
                            continue
                        pair_key = (_bench_slot_index(bx), round(fx / 40), round(fy / 40))
                        if (pair_key in board_plan.swap_failed
                                or (pair_key,bn,fn) in getattr(board_plan,"unchanged_swaps",{})):
                            continue
                        act_idx = A_SWAP + bi * MAX_BOARD + fj
                        sw_mask[act_idx] = True
                        swap_meta[act_idx] = (bx, by, fx, fy, bn, fn, combined_gain)
                if swap_meta:
                    logits_1d = None
                    val_s = 0.0
                    if obs_t is not None and self.ppo_brain is not None:
                        with torch.no_grad():
                            logits, val = self.ppo_brain(obs_t, torch.as_tensor(sw_mask[None], device=self.device))
                            self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                        logits_1d = logits[0]
                        val_s = float(val[0].item())
                        lp_sw = torch.log_softmax(logits_1d, dim=-1).cpu().numpy()
                    else:
                        lp_sw = np.zeros(N_ACTIONS, dtype=np.float32)

                    best_a = max(
                        swap_meta.keys(),
                        key=lambda ak: swap_meta[ak][6] + (0.08 if search else 0.35) * max(-3.0, float(lp_sw[ak])),
                    )
                    bx, by, fx, fy, bn, fn, _ = swap_meta[best_a]
                    if search and self.think_engine.five:
                        bi,fj = divmod(best_a-A_SWAP,MAX_BOARD)
                        coach = self.think_engine.five
                        delta = self._swap_net_gain(state,bi,fj,bn,fn)
                        gear = ",".join(state.board[fj].item_names) or "無"
                        print(f"[換人推演] {stage} {coach.primary['name']} {bn}換下{fn} "
                              f"戰力變化={delta:+.2f} 原棋帶回={gear} "
                              f"解鎖上場前={coach.unlock_trace or '無'} 等待交換覆核")
                    if obs_np is not None and logits_1d is not None:
                        self._record_ppo_action(stage, len(used), obs_np, sw_mask, best_a, logits_1d, val_s)
                    return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)

            if move:
                return move

            # 4. 裝備合成與穿戴：strict=False 優先合給當前最強過渡打工仔／主C，不苦等未抽到的高費卡
            if allow_equip and frame is not None and used.count("EQUIP") < 4:
                return board_plan.equip(frame, board, strict=False)
            return None

        # ==============================================================
        # 模式 A：神經元 PPO 端到端決策（不呼叫 UnifiedEvaluator）
        # ==============================================================
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(state, used)
            obs_t = torch.as_tensor(obs_np[None], device=self.device)

            # 1. 上棋（DEPLOY）：預設禁止上重複 1★ 同名棋，除非場上未滿且備戰席無其他不重複單位
            if can_deploy and used.count("BENCH") < 2:
                unique_dep: dict[int, tuple[int, int, Optional[str]]] = {}
                dup_dep: dict[int, tuple[int, int, Optional[str]]] = {}
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    bslot_i = _bench_slot_index(bx)
                    if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(
                        board_plan, "bench_failed_slots", ()
                    ):
                        continue
                    name = board_plan.known.get(bx) or bu.name
                    if not board_plan.can_fit(name, safe_level, board):
                        continue
                    resolved_n = (self.catalog.resolve(name) or name) if name else None
                    is_dup_1star = bool(resolved_n and resolved_n in board_known_names and bu.star <= 1)
                    if is_dup_1star:
                        dup_dep[A_DEPLOY + bi] = (bx, by, name)
                    else:
                        unique_dep[A_DEPLOY + bi] = (bx, by, name)
                valid_dep_slots = unique_dep if unique_dep else dup_dep
                if valid_dep_slots:
                    dep_mask = np.zeros(N_ACTIONS, dtype=bool)
                    for act_k in valid_dep_slots:
                        dep_mask[act_k] = True
                    with torch.no_grad():
                        logits, val = self.ppo_brain(obs_t, torch.as_tensor(dep_mask[None], device=self.device))
                        self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                    best_a = int(logits[0].argmax(-1).item())
                    bx, by, name = valid_dep_slots[best_a]
                    place_dest = self._compute_place_dest(
                        board_plan, name, safe_level, board, front, back, front_dest
                    )
                    if place_dest:
                        self._record_ppo_action(
                            stage, len(used), obs_np, dep_mask, best_a, logits[0], float(val[0].item())
                        )
                        return "BENCH", (bx, by + 47), place_dest, len(board)

            # 2. 前排近戰補位（POSITION）
            melee_back = [
                p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
            ]
            if len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
                x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
                return "POSITION", (x, y + 48), front_dest, len(front)

            # 3. 滿人口替換（SWAP）：禁止換上重複 1★、2 回合內禁止反向對換、且須通過淨戰力提升門檻
            if len(board) == safe_level and not board_plan.pending_pair and used.count("SWAP") < 1:
                sw_mask = np.zeros(N_ACTIONS, dtype=bool)
                sw_mask[A_END] = True
                swap_meta: dict[int, tuple[int, int, int, int, str, str]] = {}
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    bn = board_plan.known.get(bx) or bu.name
                    if not bn or board_plan.stats.get(bn, {}).get("slots", 1) != 1:
                        continue
                    res_bn = self.catalog.resolve(bn) or bn
                    for fj, fu in enumerate(state.board[:MAX_BOARD]):
                        if fu.slot_key is None:
                            continue
                        fx, fy = fu.slot_key
                        fn = board_plan.roles.get((fx, fy)) or fu.name
                        if not fn or fn == bn or (fx, fy) in board_plan.itemized:
                            continue
                        if board_plan.stats.get(fn, {}).get("slots", 1) != 1:
                            continue
                        res_fn = self.catalog.resolve(fn) or fn
                        # 換掉 fn 後場上其餘格子若已有同名 1★ bn，禁止換上造成重複
                        other_board_names = {
                            (self.catalog.resolve(u.name) or u.name)
                            for k_j, u in enumerate(state.board[:MAX_BOARD])
                            if k_j != fj and u.name
                        } | {
                            (self.catalog.resolve(rn) or rn)
                            for rp, rn in board_plan.roles.items()
                            if rp != (fx, fy) and rn
                        }
                        if bu.star <= 1 and res_bn in other_board_names:
                            continue
                        if self.is_swap_on_cooldown(res_bn, res_fn, stage):
                            continue
                        if self._swap_net_gain(state, bi, fj, res_bn, res_fn) < MIN_SWAP_HYSTERESIS:
                            continue
                        pair_key = (_bench_slot_index(bx), round(fx / 40), round(fy / 40))
                        if pair_key in board_plan.swap_failed:
                            continue
                        act_idx = A_SWAP + bi * MAX_BOARD + fj
                        sw_mask[act_idx] = True
                        swap_meta[act_idx] = (bx, by, fx, fy, bn, fn)
                if swap_meta:
                    with torch.no_grad():
                        logits, val = self.ppo_brain(obs_t, torch.as_tensor(sw_mask[None], device=self.device))
                        self.last_neural_24 = self.ppo_brain.activity_ui(obs_t)
                    best_a = int(logits[0].argmax(-1).item())
                    margin = float((logits[0, best_a] - logits[0, A_END]).item())
                    if best_a != A_END and best_a in swap_meta and margin >= MIN_SWAP_LOGIT_MARGIN:
                        bx, by, fx, fy, bn, fn = swap_meta[best_a]
                        self._record_ppo_action(
                            stage, len(used), obs_np, sw_mask, best_a, logits[0], float(val[0].item())
                        )
                        return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)

            # 4. 裝備合成與穿戴
            if allow_equip and frame is not None and used.count("EQUIP") < 4:
                return board_plan.equip(frame, board, strict=bool(board_plan.observed_stage))
            return None

        # ==============================================================
        # 模式 B：CommanderFly + UnifiedEvaluator 傳統模式
        # ==============================================================
        weights, _ = self.infer_weights(state, locked=bool(state.all_targets()))
        board_actions = self.evaluator.evaluate_actions(
            state,
            weights,
            include_board_moves=True,
            include_economy=False,
            min_swap_delta=0.65,
        )

        if can_deploy and used.count("BENCH") < 2:
            has_non_dup_bench = any(
                (board_plan.known.get(bx) not in board_known_names)
                and board_plan.can_fit(board_plan.known.get(bx), safe_level, board)
                and _bench_slot_index(bx) not in getattr(board_plan, "ghost_bench_slots", ())
                and _bench_slot_index(bx) not in getattr(board_plan, "bench_failed_slots", ())
                for bx, _ in bench
            )
            for cand in board_actions:
                if cand.kind != "DEPLOY" or cand.bench_key is None:
                    continue
                bx, by = cand.bench_key
                bslot_i = _bench_slot_index(bx)
                if bslot_i in getattr(board_plan, "ghost_bench_slots", ()) or bslot_i in getattr(
                    board_plan, "bench_failed_slots", ()
                ):
                    continue
                name = board_plan.known.get(bx)
                if not board_plan.can_fit(name, safe_level, board):
                    continue
                if has_non_dup_bench and name in board_known_names:
                    continue
                place_dest = self._compute_place_dest(board_plan, name, safe_level, board, front, back, front_dest)
                if place_dest:
                    return "BENCH", (bx, by + 47), place_dest, len(board)

        melee_back = [
            p for p in back if board_plan.stats.get(board_plan.roles.get(p), {}).get("range", 4) <= 2
        ]
        if len(front) < min(3, safe_level // 2) and melee_back and front_dest and used.count("POSITION") < 2:
            x, y = min(melee_back, key=lambda p: abs(p[0] - 1000))
            return "POSITION", (x, y + 48), front_dest, len(front)

        if len(board) == safe_level and not board_plan.pending_pair and used.count("SWAP") < 1:
            for cand in board_actions:
                if cand.kind != "SWAP" or cand.bench_key is None or cand.board_key is None:
                    continue
                if cand.delta < MIN_SWAP_HYSTERESIS:
                    continue
                bx, by = cand.bench_key
                fx, fy = cand.board_key
                bn = board_plan.known.get(bx)
                fn = board_plan.roles.get((fx, fy))
                if not bn or not fn or fn == bn or (fx, fy) in board_plan.itemized:
                    continue
                other_names = {v for k_pos, v in board_plan.roles.items() if k_pos != (fx, fy) and v}
                if bn in other_names or self.is_swap_on_cooldown(bn, fn, stage):
                    continue
                if (
                    board_plan.stats.get(bn, {}).get("slots", 1) != 1
                    or board_plan.stats.get(fn, {}).get("slots", 1) != 1
                ):
                    continue
                pair_key = (_bench_slot_index(bx), round(fx / 40), round(fy / 40))
                if pair_key in board_plan.swap_failed:
                    continue
                return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)

        if allow_equip and frame is not None and used.count("EQUIP") < 4:
            return board_plan.equip(frame, board, strict=bool(board_plan.observed_stage))
        return None

    def training_summary(self):
        models = self.unlock_models
        return dict(self.unlocks.summary(), thresholds=len(self.unlocks.model),
                    single=len(models.single.heads) if models else 0,
                    multi=len(models.multi) if models else 0,
                    hints=self.unlock_hints, augment=self.augment_hint)

    def observe_augments(self, titles, stage, hp, gold):
        """Read-only estimate using the most recent roster and the simulator's power curve."""
        self.augment_hint = ""
        if self.unlocks is None or not self.last_prep or not titles:
            return
        state = self.last_prep
        idx = stage_to_index(stage)[0]
        if idx - stage_to_index(state.stage)[0] not in (0, 1) or hp is None or gold is None:
            return
        try:
            from tft_augment_policy import passive_estimate
            card = passive_estimate(state, self.catalog, titles, stage, hp, gold,
                                    float(self.ppo_shared.base_curve[idx]))
            if card:
                self.augment_hint = "海克斯估計 " + card
        except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
            print(f"[海克斯模型] 跳過估計 {exc}")

    def _with_equipment(self, state, plan):
        ctx = getattr(getattr(self,"catalog",None),"combat_context",None)
        if ctx:
            major = (state.stage or "").split("-")[0]
            self.catalog.combat_context = replace(ctx, level=state.level,stage=int(major) if major.isdigit() else None,
                                                  hp=state.hp if state.hp is not None else ctx.hp)
        slots = getattr(plan,"equipment_slots",{})
        if not self.think_engine.five or not slots:
            return state
        def count(u):
            if u.slot_key is None:
                return u
            key = plan.same_tile(u.slot_key, slots)
            return replace(u,items=max(u.items,slots.get(key,0)))
        return replace(state,board=tuple(count(u) for u in state.board))

    def confirm_augment(self, title):
        """Only call after the click and same-stage shop recovery."""
        from tft_combat_augments import Context, resolve, category
        uid = resolve(title)
        if not self.catalog.combat_v2 or uid is None:
            return False
        ctx = self.catalog.combat_context or Context()
        self.catalog.combat_context = replace(ctx, cards=(*ctx.cards,uid))
        print(f"[海克斯戰力] {title} ID={uid} 模式={category(uid)}")
        return True

    def confirmed_purchase(self, name):
        if self.think_mode and self.think_engine.power_search and name:
            name = self.catalog.resolve(name) or name
            self.just_bought_this_stage.add(name)
            if self.think_engine.five:
                self.think_engine.five.bought(name)

    def confirmed_sale(self, name):
        if self.think_engine.five:
            self.think_engine.five.sold(self.catalog.resolve(name) or name)

    def observe_unlocks(self, state, shop_names, level, equipment=None):
        """Track evidence for the next draw. Never hide a visible shop offer."""
        tracker = getattr(self, "unlocks", None)
        if tracker is None:
            return
        prior = tracker.observed.copy()
        tracker.observed_shop(shop_names)
        new = set()
        if level is not None and 1 <= level <= 10 and state.board:
            tracker.prep = (state.stage, int(level), state.hp)
            # The live roster can still have unconfirmed stars and equipment.
            front = sum(u.slot_key[1] < 475 for u in state.board) if (
                len(state.board) == level and all(u.slot_key for u in state.board)) else None
            new = tracker.board(state.board, int(level), partial=True, front=front, equipment=equipment)
        if new or tracker.observed != prior:
            print(f"[解鎖追蹤] {state.stage} 推定新增={sorted(new)} 商店複讀新增={sorted(tracker.observed-prior)}")

    def decide_economy(
        self,
        board_plan,
        frame,
        shop_names: Sequence[Optional[str]],
        gold: Optional[int],
        level: Optional[int],
        used: Sequence[str],
        *,
        board_positions: Optional[Sequence[tuple[int, int]]] = None,
        bench_positions: Optional[Sequence[tuple[int, int]]] = None,
        stage: str = "",
        hp: Optional[int] = None,
        streak: int = 0,
        core_names: Iterable[str] = (),
        shop_hits: Optional[Sequence[float]] = None,
        blocked_orb: bool = False,
        allow_sell: bool = True,
        allow_reroll: bool = True,
        prep_seconds: Optional[int] = None,
        in_prep: bool = True,
        board_full_ui: Optional[bool] = None,
    ) -> LiveDecision:
        """決定本拍經濟動作（SHOP_1..5 / SELL / F_LEVEL / D_REROLL / WAIT）。"""
        self.economy_trace = ""
        if board_positions is None or bench_positions is None:
            from tft_board import roster

            board, bench = roster(frame)
        else:
            board, bench = list(board_positions), list(bench_positions)

        population = board_plan.population_bars(board) if getattr(board_plan,"pinata",False) is True else board
        safe_level = self.sync_level(level, len(population))
        state = GameState.from_board_plan(
            board_plan,
            board_positions=population,
            bench_positions=bench,
            shop_names=shop_names,
            gold=gold,
            level=safe_level,
            stage=stage,
            hp=hp,
            streak=streak,
            core_names=core_names,
            catalog=self.catalog,
        )
        # Shop OCR is refreshed during combat too. Pass no level for those
        # frames so survivors cannot change board progress or the prep snapshot.
        if in_prep or stage:
            self.observe_unlocks(state, shop_names, level if in_prep else None,
                                 getattr(board_plan, "equipment_slots", None) if in_prep else None)
        live_xp = int(getattr(self, "live_xp", 0))
        if live_xp > 0 and state.xp == 0:
            state = replace(state, xp=live_xp)
        self.unlock_hints = []
        if in_prep and getattr(self, "unlocks", None) is not None:
            self.last_prep = state if level == state.level else None
            if self.unlock_models and self.last_prep:
                self.unlock_hints = self.unlock_models.live(
                    state, self.unlocks, self.ppo_shared, used.count("D_REROLL"), gold_known=gold is not None)
        if self.think_mode and not in_prep:
            vec_bg, _ = self.deliberate_background(gold=gold, hp=hp, stage=stage)
            wait_c = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_deliberate")
            return LiveDecision("WAIT", vec_bg, self.last_weights, wait_c, summary="THINK:WAIT(戰鬥背景推演)")
        occupied = sum(unit_slots(u, self.catalog) for u in state.board)
        if board_full_ui and occupied < state.level:
            pad = tuple(UnitState(name=None) for _ in range(state.level - occupied))
            state = replace(state, board=state.board + pad)
        anvils = getattr(board_plan, "anvil_slots", ())
        if anvils:
            state = replace(state, max_bench=max(len(state.bench), MAX_BENCH-len(anvils)))

        if gold is not None:
            self.last_observed_gold = int(gold)
        bought_slots = _shop_slots_bought_since_roll(used)
        total_buys = sum(code.startswith("SHOP_") for code in used)
        sell_limit = 2 if ((gold or 0) >= 50 or len(bench) >= 9) else 1
        sells_done = used.count("SELL")
        sell_misses = used.count("SELL_MISS")
        if sell_misses > self._round_sell_misses_seen:
            self.total_sell_misses += sell_misses - self._round_sell_misses_seen
            self._round_sell_misses_seen = sell_misses
        sale_pending = "SELL_UNCONFIRMED" in used
        space_ready = sells_done > 0 and len(bench) < state.max_bench
        can_sell = (allow_sell and sells_done < sell_limit and sell_misses < 2
                    and not sale_pending and not space_ready)
        bench_full = len(bench) >= state.max_bench or bool(getattr(board_plan, "blocked", False))
        comp_ids = (
            [int(cid) for cid, _ in board_plan.components(frame)]
            if (frame is not None and callable(getattr(board_plan, "components", None)))
            else []
        )

        # ==============================================================
        # 模式 T：ThinkEngine 多步推演＋動態 Top-3 攻略參考＋工作記憶止血
        # ==============================================================
        if self.think_mode:
            state = self._with_equipment(state, board_plan)
            if not self.think_engine.five:
                self.think_engine.update_comp_routes(state, component_ids=comp_ids)
            c_set, f_set = self.think_engine.dynamic_target_sets()
            if not self.autonomous:
                state = replace(state, core_targets=c_set, flex_targets=f_set)
                if c_set or f_set:
                    board_plan.targets = set(c_set | f_set)

            if self.active_brain != "ppo":
                weights, fallback_neural = self.infer_weights(
                    state, locked=bool(state.all_targets()), shop_hits=shop_hits
                )
            else:
                weights = self.last_weights
                fallback_neural = self.last_neural_24

            if not in_prep:
                bg_vec, _ = self.deliberate_background(gold=gold, hp=hp, stage=stage)
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_or_transition")
                return LiveDecision("WAIT", bg_vec, weights, wait, summary="THINK:WAIT(戰鬥背景推演中)")

            if gold is None or not any(shop_names):
                bg_vec, _ = self.deliberate_background(gold=gold, hp=hp, stage=stage)
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="no_shop_or_gold")
                return LiveDecision("WAIT", bg_vec, weights, wait, summary="THINK:WAIT(無商店/金幣)")

            m = np.zeros(N_ACTIONS, dtype=bool)
            m[A_END] = True

            buy_trace = []
            shop_notes: dict[int, tuple[str, str]] = {}
            shop_after_sale = set()
            search = self.think_engine.power_search
            if search:
                self.think_engine.shop_tracker = getattr(self, 'unlocks', None)
            buy_limit = 10 if search else 6
            for si in range(min(5, len(state.shop))):
                prefix = f"{si+1}.{state.shop[si] or '?'}="
                if si in bought_slots or si in self.failed_shop_slots or total_buys >= buy_limit:
                    buy_trace.append(prefix + ("已買" if si in bought_slots else
                                               "該格失敗" if si in self.failed_shop_slots else "本輪買滿"))
                    continue
                cname = state.shop[si]
                info = self.catalog.get(cname) if cname else None
                if info and info.name not in getattr(board_plan, "merge_failed", set()):
                    shop_after_sale.add(si)
                if not info or gold < self.think_engine.shop_price(info):
                    buy_trace.append(prefix + ("未辨識或空" if not info else "金幣不足"))
                    continue
                res = simulate_add_unit(state.board, state.bench, UnitState(name=info.name, star=1), state.max_bench)
                if res is None:
                    buy_trace.append(prefix + "模擬無位")
                    continue
                is_merge = res[2] > 0
                if bench_full and not is_merge:
                    buy_trace.append(prefix + "滿席且不合星")
                    continue
                if bench_full and info.name in getattr(board_plan, "merge_failed", set()):
                    buy_trace.append(prefix + "合星曾失敗")
                    continue
                buy_trace.append(prefix + ("合星" if is_merge else "可買"))
                m[A_BUY + si] = True
                shop_notes[si] = (info.name, "merge_buy" if is_merge else "think_buy")

            sale_trace = []
            sell_meta: dict[int, tuple[int, int, str]] = {}
            if can_sell:
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if not bu.name or bu.slot_key is None:
                        sale_trace.append(f"{bi}.身分或座標缺失")
                        continue
                    bx, by = bu.slot_key
                    if search and (bu.items or bu.star >= 2):
                        sale_trace.append(f"{bi}.保護{bu.star}星/{bu.items}裝")
                        continue
                    if search and (_bench_slot_index(bx) in getattr(board_plan, "ghost_bench_slots", ())
                                   or bu.name in getattr(board_plan, "held", {})):
                        sale_trace.append(f"{bi}.疑似空格或持裝")
                        continue
                    if _bench_slot_index(bx) in self.sell_failed_slots:
                        sale_trace.append(f"{bi}.覆核曾失敗")
                        continue
                    if bu.name in self.just_bought_this_stage and (search or not blocked_orb):
                        sale_trace.append(f"{bi}.剛買入")
                        continue
                    sale_trace.append(f"{bi}.{bu.name}")
                    m[A_SELL_BENCH + bi] = True
                    sell_meta[bi] = (bx, by, bu.name)

            # Mirror the final input guard before scoring. A carousel overflow or
            # unreadable level must not win the same impossible XP action every tick.
            level_ok = level is not None and level == self.last_level and level >= occupied
            solo = (search and getattr(board_plan, "solo_start", None) == "2-1"
                    and board_plan.field_limit(stage, safe_level + 1) == 1)
            xp_time_ok = True
            xp_seconds = None
            if search and level_ok and safe_level < MAX_LEVEL and prep_seconds is not None:
                # The HUD only reports the final single-digit seconds. Budget for
                # verified XP chunks and one deployment, leaving shop buys legal.
                clicks = max(1, (self.catalog.xp_needed(safe_level) - state.xp + 3) // 4)
                xp_seconds = 5 + clicks
                if stage and stage[:1] in "456789" and 0 < (hp or 0) <= 30:
                    from tft_strategy import MAX_LEVEL_KEYS_PER_BURST
                    bursts = (clicks + MAX_LEVEL_KEYS_PER_BURST - 1) // MAX_LEVEL_KEYS_PER_BURST
                    # Each group needs a HUD check and payment confirmation,
                    # followed by a new decision. Keep five seconds to deploy.
                    if bursts > 1:
                        xp_seconds = max(xp_seconds, 5 + 6 * bursts)
                    xp_time_ok = clicks * 4 <= gold and clicks + used.count("F_LEVEL") <= 16
                if clicks * 4 <= gold:
                    xp_time_ok = xp_time_ok and prep_seconds >= xp_seconds
            if not solo and level_ok and xp_time_ok and gold >= 4 and safe_level < MAX_LEVEL and used.count("F_LEVEL") < 16:
                m[A_LEVEL] = True
            overflow = search and level is not None and occupied > level
            if (allow_reroll and not overflow and gold >= 2 and used.count("D_REROLL") < min(12, MAX_ROLLS_PER_ROUND)
                    and (not search or total_buys < buy_limit)):
                m[A_REROLL] = True

            if not search and blocked_orb and bench_full and can_sell and sell_meta:
                m[:] = False
                for bi in sell_meta:
                    m[A_SELL_BENCH + bi] = True

            rec, neural_ui = self.think_engine.deliberate_economy(
                state,
                used,
                m,
                component_ids=comp_ids,
                blocked_orb=blocked_orb,
                shop_after_sale=shop_after_sale,
                **({"deployment_cap": 1} if solo else {}),
            )
            if self.think_engine.five:
                self.think_engine.five.bind(board_plan)
                board_plan.targets = set().union(*self.think_engine.dynamic_target_sets())
            sale_gate = ("前次空位未確認" if sale_pending else "已騰位" if space_ready else
                         "未允許賣出" if not allow_sell else "本輪賣出上限" if sells_done >= sell_limit
                         else "重認失敗上限" if sell_misses >= 2 else "開放")
            roll_gate = ("開放" if m[A_REROLL] else "上場數超過等級" if overflow
                         else "倒數不足以刷後買入" if not allow_reroll
                         else "晶球騰位" if not search and blocked_orb and bench_full and sell_meta
                         else "金幣不足" if gold < 2 else "本輪買滿" if total_buys >= buy_limit else "本輪刷新上限")
            details = []
            for label, group in (("場",state.board),("備",state.bench)):
                for i,u in enumerate(group):
                    rank = "?" if u.star_source=="unknown" else str(u.star)
                    worn = ",".join((*u.item_names, *((u.component,) if u.component else ())))
                    details.append(f"{label}{i}{u.name or '?'}{rank}★({u.star_source})"
                                   + (f"{u.items}格[{worn or '?'}]" if u.items else ""))
            formation = self.think_engine.five.formation_trace(state) if self.think_engine.five else ""
            self.economy_trace = (
                f"棋盤={' '.join(details)} "
                f"推演席位={len(state.bench)}/{state.max_bench} 判滿={bench_full} "
                f"買格=[{','.join(buy_trace)}] 賣出={sale_gate} 可賣={len(sell_meta)} "
                f"候補索引=[{','.join(sale_trace)}] 刷新={roll_gate} 升等可用={bool(m[A_LEVEL])} "
                f"等級核對={level}/{self.last_level} 上場={len(board)} 衝突={not level_ok} 單人限制={solo} "
                f"升等補人時間足夠={xp_time_ok} 預算秒={prep_seconds} 升等含補人秒={xp_seconds} "
                f"已辨人口={occupied} 皮納塔扣除={len(board)-len(population)} {formation} "
                f"{getattr(self.think_engine, 'economy_trace', '')}"
            )
            out_neural = neural_ui if (self.active_brain == "ppo" and self.ppo_brain is not None) else fallback_neural
            self.last_neural_24 = out_neural
            self.last_think_summary = self.think_engine.build_ui_summary(deliberating=False)

            if (
                self.active_brain == "ppo"
                and self.think_engine._last_obs_np is not None
                and self.think_engine._last_logits_1d is not None
                and m[rec.ppo_action]
            ):
                self._record_ppo_action(
                    stage,
                    len(used),
                    self.think_engine._last_obs_np,
                    m,
                    rec.ppo_action,
                    self.think_engine._last_logits_1d,
                    self.think_engine._last_v_pred,
                )

            if rec.act_code.startswith("SHOP_") and rec.shop_slot is not None and rec.shop_slot in shop_notes:
                si = rec.shop_slot
                uname, note = shop_notes[si]
                if not search:
                    self.just_bought_this_stage.add(uname)
                cand = ActionCandidate(
                    kind="BUY",
                    score=rec.beam_score,
                    delta=rec.beam_score,
                    shop_slot=si,
                    unit_name=uname,
                    note=note,
                )
                return LiveDecision(
                    act_code=rec.act_code,
                    neural_24=out_neural,
                    weights=weights,
                    candidate=cand,
                    summary=f"THINK:{rec.act_code}({uname} | {rec.reason})",
                    review_board=rec.review_board,
                )
            if rec.act_code == "SELL" and rec.sell_bench_idx is not None and rec.sell_bench_idx in sell_meta:
                bi = rec.sell_bench_idx
                bx, by, uname = sell_meta[bi]
                cand = ActionCandidate(
                    kind="SELL",
                    score=rec.beam_score,
                    delta=rec.beam_score,
                    bench_idx=bi,
                    unit_name=uname,
                    bench_key=(bx, by),
                    note=rec.reason,
                )
                return LiveDecision(
                    act_code="SELL",
                    neural_24=out_neural,
                    weights=weights,
                    candidate=cand,
                    sell_target=(bx, by + 48, uname, rec.reason),
                    review_shop_for=rec.review_shop_for,
                    summary=f"THINK:SELL({uname} | {rec.reason})",
                )
            if rec.act_code == "F_LEVEL" and m[A_LEVEL]:
                cand = ActionCandidate(kind="F_LEVEL", score=rec.beam_score, delta=rec.beam_score, note="think_level")
                return LiveDecision(
                    act_code="F_LEVEL",
                    neural_24=out_neural,
                    weights=weights,
                    candidate=cand,
                    summary=f"THINK:F_LEVEL({rec.reason})",
                    level_clicks=max(1, (gold - rec.expected_gold) // 4),
                )
            if rec.act_code == "D_REROLL" and m[A_REROLL]:
                if not search:
                    self.just_bought_this_stage.clear()
                cand = ActionCandidate(kind="D_REROLL", score=rec.beam_score, delta=rec.beam_score, note="think_reroll")
                return LiveDecision(
                    act_code="D_REROLL",
                    neural_24=out_neural,
                    weights=weights,
                    candidate=cand,
                    summary=f"THINK:D_REROLL({rec.reason})",
                    review_board=rec.review_board,
                )

            cand = ActionCandidate(kind="WAIT", score=rec.beam_score, delta=0.0, note="think_wait")
            return LiveDecision(
                act_code="WAIT",
                neural_24=out_neural,
                weights=weights,
                candidate=cand,
                summary=f"THINK:WAIT({rec.reason})",
                review_board=rec.review_board,
            )

        # ==============================================================
        # 模式 A：神經元 PPO 端到端經濟決策（不呼叫 UnifiedEvaluator）
        # ==============================================================
        if self.active_brain == "ppo" and self.ppo_brain is not None and self.ppo_shared is not None:
            obs_np = self._encode_ppo_state(state, used)
            obs_t = torch.as_tensor(obs_np[None], device=self.device)
            neural_ui = self.ppo_brain.activity_ui(obs_t)
            self.last_neural_24 = neural_ui
            dummy_w = self.last_weights

            if not in_prep:
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_or_transition")
                return LiveDecision("WAIT", neural_ui, dummy_w, wait, summary="PPO:WAIT(戰鬥/轉場等待)")

            if gold is None or not any(shop_names):
                wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="no_shop_or_gold")
                return LiveDecision("WAIT", neural_ui, dummy_w, wait, summary="PPO:WAIT(無商店/金幣)")

            m = np.zeros(N_ACTIONS, dtype=bool)
            m[A_END] = True

            shop_notes: dict[int, tuple[str, str]] = {}
            for si in range(min(5, len(state.shop))):
                if si in bought_slots or si in self.failed_shop_slots or total_buys >= 6:
                    continue
                cname = state.shop[si]
                info = self.catalog.get(cname) if cname else None
                if not info or gold < info.cost:
                    continue
                res = simulate_add_unit(state.board, state.bench, UnitState(name=info.name, star=1), state.max_bench)
                if res is None:
                    continue
                is_merge = res[2] > 0
                if bench_full and not is_merge:
                    continue
                if bench_full and info.name in getattr(board_plan, "merge_failed", set()):
                    continue
                m[A_BUY + si] = True
                shop_notes[si] = (info.name, "merge_buy" if is_merge else "ppo_buy")

            sell_meta: dict[int, tuple[int, int, str]] = {}
            if can_sell:
                for bi, bu in enumerate(state.bench[:MAX_BENCH]):
                    if not bu.name or bu.slot_key is None:
                        continue
                    bx, by = bu.slot_key
                    if _bench_slot_index(bx) in self.sell_failed_slots:
                        continue
                    if bu.name in self.just_bought_this_stage and not blocked_orb:
                        continue
                    m[A_SELL_BENCH + bi] = True
                    sell_meta[bi] = (bx, by, bu.name)

            if gold >= 4 and safe_level < MAX_LEVEL and used.count("F_LEVEL") < 16:
                m[A_LEVEL] = True
            if allow_reroll and gold >= 2 and used.count("D_REROLL") < min(12, MAX_ROLLS_PER_ROUND):
                m[A_REROLL] = True

            if blocked_orb and bench_full and can_sell and sell_meta:
                m[:] = False
                for bi in sell_meta:
                    m[A_SELL_BENCH + bi] = True

            with torch.no_grad():
                logits, val = self.ppo_brain(obs_t, torch.as_tensor(m[None], device=self.device))
            l1d = logits[0]
            v_pred = float(val[0].item())
            best_a = int(l1d.argmax(-1).item())
            margin = float((l1d[best_a] - l1d[A_END]).item()) if m[A_END] else float(l1d[best_a].item())

            self._record_ppo_action(stage, len(used), obs_np, m, best_a, l1d, v_pred)

            if A_BUY <= best_a < A_SELL_BENCH:
                si = best_a - A_BUY
                uname, note = shop_notes[si]
                self.just_bought_this_stage.add(uname)
                code = f"SHOP_{si + 1}"
                cand = ActionCandidate(
                    kind="BUY", score=v_pred, delta=margin, shop_slot=si, unit_name=uname, note=note
                )
                return LiveDecision(
                    act_code=code,
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:{code}({uname}, {note}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )
            if A_SELL_BENCH <= best_a < A_SELL_BOARD:
                bi = best_a - A_SELL_BENCH
                bx, by, uname = sell_meta[bi]
                reason = "晶球空位" if blocked_orb else "PPO清倉/湊息"
                cand = ActionCandidate(
                    kind="SELL",
                    score=v_pred,
                    delta=margin,
                    bench_idx=bi,
                    unit_name=uname,
                    bench_key=(bx, by),
                    note=reason,
                )
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    sell_target=(bx, by + 48, uname, reason),
                    summary=f"PPO:SELL({uname}, 原因={reason}, adv={margin:+.2f})",
                )
            if best_a == A_LEVEL:
                cand = ActionCandidate(kind="F_LEVEL", score=v_pred, delta=margin, note="ppo_level")
                return LiveDecision(
                    act_code="F_LEVEL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:F_LEVEL(Lv{safe_level}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )
            if best_a == A_REROLL:
                self.just_bought_this_stage.clear()
                cand = ActionCandidate(kind="D_REROLL", score=v_pred, delta=margin, note="ppo_reroll")
                return LiveDecision(
                    act_code="D_REROLL",
                    neural_24=neural_ui,
                    weights=dummy_w,
                    candidate=cand,
                    summary=f"PPO:D_REROLL(金={gold}, adv={margin:+.2f}, V={v_pred:+.2f})",
                )

            cand = ActionCandidate(kind="WAIT", score=v_pred, delta=0.0, note="ppo_end")
            return LiveDecision(
                act_code="WAIT",
                neural_24=neural_ui,
                weights=dummy_w,
                candidate=cand,
                summary=f"PPO:WAIT({action_name(best_a)}, V={v_pred:+.2f})",
            )

        # ==============================================================
        # 模式 B：CommanderFly + UnifiedEvaluator 傳統模式
        # ==============================================================
        weights, neural_24 = self.infer_weights(
            state,
            locked=bool(state.all_targets()),
            shop_hits=shop_hits,
        )

        if not in_prep:
            wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="combat_or_transition")
            return LiveDecision("WAIT", neural_24, weights, wait, summary="WAIT(戰鬥/轉場等待)")

        if gold is None or not any(shop_names):
            wait = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="no_shop_or_gold")
            return LiveDecision("WAIT", neural_24, weights, wait, summary="WAIT(無商店/金幣)")

        candidates = self.evaluator.evaluate_actions(
            state,
            weights,
            include_board_moves=False,
            include_economy=True,
            allow_sell_unknown=False,
            action_biases=self.last_action_biases,
        )

        if blocked_orb and bench_full and can_sell:
            best_orb_sell = self._least_harmful_sell(state, weights)
            if best_orb_sell is not None:
                bx, by = best_orb_sell.bench_key
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=best_orb_sell,
                    sell_target=(bx, by + 48, best_orb_sell.unit_name, "晶球空位"),
                    summary=f"SELL({best_orb_sell.unit_name}, 原因=晶球空位)",
                )

        for cand in candidates:
            if cand.kind == "WAIT":
                return LiveDecision(
                    act_code="WAIT",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"WAIT(Δ=0.00, econ={weights.w_econ:.2f}, roll={weights.w_roll:.2f})",
                )
            if cand.kind == "BUY":
                if (
                    cand.shop_slot is None
                    or cand.shop_slot in bought_slots
                    or cand.shop_slot in self.failed_shop_slots
                    or total_buys >= 6
                ):
                    continue
                if bench_full and cand.note != "merge_buy":
                    continue
                if bench_full and cand.unit_name in getattr(board_plan, "merge_failed", set()):
                    continue
                code = f"SHOP_{cand.shop_slot + 1}"
                return LiveDecision(
                    act_code=code,
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"{code}({cand.unit_name}, {cand.note}, Δ={cand.delta:+.2f})",
                )
            if cand.kind in ("SELL_BUY", "SELL"):
                if not can_sell or cand.bench_key is None or not cand.unit_name:
                    continue
                bx, by = cand.bench_key
                if _bench_slot_index(bx) in self.sell_failed_slots:
                    continue
                reason = (
                    f"換買{cand.target_name}"
                    if cand.kind == "SELL_BUY" and cand.target_name
                    else "清倉/利息"
                )
                return LiveDecision(
                    act_code="SELL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    sell_target=(bx, by + 48, cand.unit_name, reason),
                    review_shop_for=cand.target_name if cand.kind == "SELL_BUY" else None,
                    summary=f"{cand.kind}({cand.unit_name}->{cand.target_name or '金幣'}, Δ={cand.delta:+.2f})",
                )
            if cand.kind == "F_LEVEL":
                if safe_level >= MAX_LEVEL or used.count("F_LEVEL") >= 8:
                    continue
                return LiveDecision(
                    act_code="F_LEVEL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"F_LEVEL(Lv{safe_level}, Δ={cand.delta:+.2f})",
                )
            if cand.kind == "D_REROLL":
                if used.count("D_REROLL") >= 12:
                    continue
                return LiveDecision(
                    act_code="D_REROLL",
                    neural_24=neural_24,
                    weights=weights,
                    candidate=cand,
                    summary=f"D_REROLL(金={gold}, Δ={cand.delta:+.2f})",
                )

        fallback = ActionCandidate(kind="WAIT", score=0.0, delta=0.0, note="fallback")
        return LiveDecision("WAIT", neural_24, weights, fallback, summary="WAIT(備援)")

    def _least_harmful_sell(
        self,
        state: GameState,
        weights: StrategyWeights,
    ) -> Optional[ActionCandidate]:
        from tft_evaluator import score_state, sell_value, unit_cost

        w = weights.effective(state.stage, state.hp, state.streak)
        base = score_state(state, self.catalog, w)["total"]
        best: Optional[ActionCandidate] = None
        for bi, bu in enumerate(state.bench):
            if not bu.name or bu.slot_key is None:
                continue
            bx, _ = bu.slot_key
            if _bench_slot_index(bx) in self.sell_failed_slots:
                continue
            refund = sell_value(unit_cost(bu, self.catalog), bu.star)
            ns = GameState(
                level=state.level,
                gold=state.gold + refund,
                board=state.board,
                bench=state.bench[:bi] + state.bench[bi + 1:],
                stage=state.stage,
                hp=state.hp,
                streak=state.streak,
                core_targets=state.core_targets,
                flex_targets=state.flex_targets,
                max_bench=state.max_bench,
            )
            sc = score_state(ns, self.catalog, w)["total"]
            cand = ActionCandidate(
                kind="SELL",
                score=sc,
                delta=sc - base,
                bench_idx=bi,
                unit_name=bu.name,
                bench_key=bu.slot_key,
                note="unblock_orb",
            )
            if best is None or cand.delta > best.delta:
                best = cand
        return best


def main() -> None:
    ap = argparse.ArgumentParser(description="TFT 實戰決策橋接器診斷工具")
    ap.add_argument("--brain", choices=("ppo", "commander", "auto"), default="ppo")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--autonomous", action="store_true", help="啟用零攻略純自主組陣模式")
    ap.add_argument("--think-mode", dest="think_mode", action="store_true", default=True, help="啟用多步推演思考大腦（預設開啟）")
    ap.add_argument("--no-think-mode", dest="think_mode", action="store_false", help="關閉多步推演思考大腦")
    args = ap.parse_args()
    bridge = LiveCommanderBridge(
        brain=args.brain,
        device=args.device,
        autonomous=args.autonomous,
        think_mode=args.think_mode,
    )
    vec = bridge.pulse(gold=32, hp=84, stage="3-2")
    print(
        f"active_brain={bridge.active_brain} think_mode={bridge.think_mode} "
        f"routes={bridge.format_routes()} neural_dim={len(vec)} sample={vec[:6]}"
    )


if __name__ == "__main__":
    main()
