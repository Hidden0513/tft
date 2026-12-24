"""獨立版一般連戰（--normal-session）的果蠅學習與族群演化串接。

原則（與 HANDOFF 第 5 節一致）：
* 演化 fitness 只看客觀結果：結算名次 + 存活回合數，於結算時一次寫入，不吃攻略買牌微賞。
* 對局中的回合扣血 / 未扣血只透過 DrosophilaBrain.learn() 調整權重（多巴胺訊號），不進 fitness。
* 只有真正送出且通過前景防呆的果蠅決策才寫入 eligibility（commit），避免未執行的建議被獎懲。
* 名次需連續兩次讀到相同值才結算，避免 OCR 誤讀單幀造成錯誤演化。
"""
from statistics import median

import numpy as np

from tft_auto_queue import RANK_REWARDS

SURVIVAL_PER_ROUND = 0.05   # 每存活一個回合的客觀適應度
ROUND_HOLD_REWARD = 0.05    # 回合間未扣血的學習獎勵
HP_LOSS_SCALE = 10.0        # 每扣 10 血 = -1.0 學習訊號（learn 內再夾到 ±2）
MAX_HP_DROP = 40            # 單回合扣血超過此值視為 OCR 誤讀
HP_SAMPLES = 5              # 每回合只取最前面幾次讀數（備戰期血量），取中位數
RANK_LR = 0.08
MIN_COMMITS = 3             # 果蠅本場至少親自執行幾次動作才計入演化
RESULT_PAGES = ("TFT 完賽", "TFT 一般戰績", "TFT 戰績")
RANK_WAIT_TIMEOUT = 6.0     # 結算頁等待連續兩次名次確認的最長秒數


def stage_index(stage):
    """回合轉成單調遞增序號：1-1..1-4 為 1..4，之後每階段 7 回合。"""
    try:
        a, b = (int(v) for v in str(stage).split("-"))
    except ValueError:
        return 0
    return b if a <= 1 else 4 + (a - 2) * 7 + b


def resting_pn(last_pn=None, hp=None, gold=None, controlling=False):
    """非決策畫面（大廳、選秀、鐵砧、上下棋）用的感官輸入，讓儀表板顯示真實網路活化而非全黑。"""
    if last_pn is not None:
        pn = np.array(last_pn, dtype=np.float32, copy=True).reshape(24)
    else:
        pn = np.zeros(24, dtype=np.float32)
        pn[7] = 0.25
    if controlling:
        pn[7] = 1.0
    elif last_pn is None:
        pn[7] = 0.25
    if gold is not None:
        pn[5] = min(1.0, gold / 50.0)
    if hp is not None:
        pn[6] = max(0.0, min(1.0, hp / 100.0))
    pn[16:24] = np.clip(np.random.normal(0.15, 0.05, size=8), 0.0, 1.0)
    return pn


class NormalSessionLearner:
    def __init__(self, pop, log=print):
        self.pop = pop
        self.log = log
        self.game = None
        self.active = False
        self.commits = 0
        self.stage = None
        self.max_stage = None
        self.reads = []
        self.round_hp = None
        self.pending_rank = None
        self.rank_wait_since = None
        self._snapshot = None
        self.dirty = False
        self.history = []  # (game, rank, fitness) 已結算紀錄

    @property
    def fly(self):
        return self.pop.active_fly

    def _reset_fly(self):
        fly = self.fly
        fly.fitness = 0.0
        fly.guide_hits = 0
        fly.eligibility.zero_()

    def _capture_snapshot(self):
        fly = self.fly
        if hasattr(fly, "W_kc_mbon"):
            self._snapshot = (fly.W_kc_mbon.detach().clone(), int(getattr(fly, "steps", 0)))
        else:
            self._snapshot = None

    def _restore_snapshot(self):
        fly = self.fly
        if self._snapshot is not None and hasattr(fly, "W_kc_mbon"):
            saved_w, saved_steps = self._snapshot
            fly.W_kc_mbon.copy_(saved_w)
            fly.steps = saved_steps
        self._snapshot = None

    def begin(self, game, stage, resumed=False):
        if self.active:
            self.log(f"[學習] 第 {self.game} 場未取得結算名次，捨棄該場分數，Fly #{self.pop.current_idx + 1} 重新計分")
            self._restore_snapshot()
        self._reset_fly()
        self._capture_snapshot()
        self.game = game
        self.active = True
        self.commits = 0
        self.stage = stage
        self.max_stage = stage
        self.reads = []
        self.round_hp = None
        self.pending_rank = None
        self.rank_wait_since = None
        self.dirty = False
        self.log(f"[學習] 第 {game} 場由 G{self.pop.gen} Fly #{self.pop.current_idx + 1} 學習"
                 f"{'（中途接回）' if resumed else ''}")

    def observe(self, stage, hp):
        """每幀回合 + 血量。換回合時比較兩回合備戰期血量，回傳本次施加的學習訊號。"""
        if not self.active or not stage:
            return 0.0
        reward = 0.0
        if stage != self.stage:
            settled = median(self.reads) if self.reads else None
            if settled is not None:
                drop = None if self.round_hp is None else self.round_hp - settled
                if drop is not None:
                    if 0 < drop <= MAX_HP_DROP:
                        reward = -min(1.0, drop / HP_LOSS_SCALE)
                    elif drop == 0:
                        reward = ROUND_HOLD_REWARD
                    if reward:
                        self.fly.learn(reward)
                        self.dirty = True
                if drop is None or drop <= MAX_HP_DROP:
                    # 單回合暴跌視為誤讀，不採用為新基準；血量回升則表示先前讀數偏低，改用新值。
                    self.round_hp = settled
            self.stage = stage
            self.reads = []
            if stage_index(stage) > stage_index(self.max_stage):
                self.max_stage = stage
        if hp is not None and 0 < hp <= 100 and len(self.reads) < HP_SAMPLES:
            self.reads.append(int(hp))
        return reward

    def commit(self, action_id):
        if not self.active:
            return
        self.fly.commit(action_id)
        self.commits += 1
        self.dirty = True

    def awaiting_rank(self, page, now, timeout=RANK_WAIT_TIMEOUT):
        """結算頁等待連續兩次名次確認，避免第一幀還沒讀完就點擊離開。"""
        if not self.active or page not in RESULT_PAGES:
            return False
        if self.rank_wait_since is None:
            self.rank_wait_since = float(now)
        return (float(now) - self.rank_wait_since) < timeout

    def abort(self):
        """未完賽即結束（如中途 F9）：還原單場未結算權重與步數，不汙染磁碟存檔。"""
        if not self.active:
            return
        self._restore_snapshot()
        self._reset_fly()
        self.active = False
        self.pending_rank = None
        self.rank_wait_since = None
        self.dirty = False

    def report(self, rank):
        """結算頁讀到名次；連續兩次一致才結算。回傳寫入的 fitness 或 None。"""
        if not self.active or rank not in RANK_REWARDS:
            return None
        if rank != self.pending_rank:
            self.pending_rank = rank
            return None
        return self.finish(rank)

    def finish(self, rank):
        self.active = False
        self.pending_rank = None
        self.rank_wait_since = None
        fly = self.fly
        if self.commits < MIN_COMMITS:
            self.log(f"[學習] 第 {self.game} 場第 {rank} 名，但果蠅僅執行 {self.commits} 次決策，不計入演化")
            self._restore_snapshot()
            self._reset_fly()
            self.dirty = False
            return None
        bonus = RANK_REWARDS[rank]
        survival = SURVIVAL_PER_ROUND * stage_index(self.max_stage)
        fly.learn(bonus, lr=RANK_LR)
        fly.fitness = 0.0
        fly.add_fitness(bonus + survival)
        fitness = fly.fitness
        self._snapshot = None
        self.history.append((self.game, rank, round(fitness, 2)))
        self.log(f"[學習] 第 {self.game} 場結算 第 {rank} 名 | 名次 {bonus:+.1f} + 存活至 {self.max_stage} {survival:+.2f}"
                 f" = 客觀適應度 {fitness:.2f} | 決策 {self.commits} 次")
        self.pop.finish_episode_and_rotate()
        self.dirty = False
        return fitness
