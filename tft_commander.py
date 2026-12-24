"""TFT 果蠅戰略指揮官 v4（總計 8192 顆神經元，比例 感知 1 : 隱藏 7 : 決策 2）。

結構配置（819 + 5734 + 1639 = 8192）：
- 感知展開層 (819 顆)  : 24 維真實局勢 -> 819 顆稀疏感受野神經元
- 隱藏蕈狀體 (5734 顆) : 稀疏樹突輸入 + 64 維短期記憶迴路，每次啟用 2867 顆 (50% 高活化)
- 決策投票層 (1639 顆) : 15 個功能神經群 (每群 ~109 顆) 群體投票輸出 9 策略權重 + 6 動作直覺
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np

from tft_evaluator import (
    Catalog,
    GameState,
    MAX_LEVEL,
    StrategyWeights,
    parse_stage,
    simulate_add_unit,
    total_trait_score,
    UnitState,
)

ACTION_BIAS_KEYS: tuple[str, ...] = ("BUY", "SELL", "F_LEVEL", "D_REROLL", "BOARD", "WAIT")


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def extract_macro_pn(
    state: GameState,
    catalog: Catalog,
    *,
    locked: Optional[bool] = None,
    shop_hits: Optional[Sequence[float]] = None,
    recent_win_rate: float = 0.5,
) -> np.ndarray:
    """萃取 24 維真實局勢感官向量（實戰與離線模擬完全共用）。"""
    pn = np.zeros(24, dtype=np.float32)

    if shop_hits is not None and len(shop_hits) >= 5:
        for i in range(5):
            pn[i] = _clamp01(float(shop_hits[i]))
    else:
        for i, raw in enumerate(state.shop[:5]):
            name = catalog.resolve(raw) if raw else None
            if name in state.core_targets:
                pn[i] = 1.0
            elif name in state.flex_targets:
                pn[i] = 0.6

    hp_val = 100.0 if state.hp is None else float(state.hp)
    major, minor = parse_stage(state.stage)
    lv = max(1, min(MAX_LEVEL, int(state.level)))
    all_targets = state.all_targets()
    is_locked = bool(all_targets) if locked is None else bool(locked)

    pn[5] = _clamp01(state.gold / 60.0)
    pn[6] = _clamp01(hp_val / 100.0)
    pn[7] = _clamp01(lv / float(MAX_LEVEL))
    pn[8] = _clamp01(len(state.board) / float(lv))
    pn[9] = _clamp01(len(state.bench) / float(max(1, state.max_bench)))
    pn[10] = _clamp01(major / 7.0)
    pn[11] = _clamp01(minor / 7.0)
    pn[12] = _clamp01(state.gold / 50.0)
    pn[13] = 1.0 if state.gold > 50 else 0.0
    pn[14] = _clamp01((state.streak + 5.0) / 10.0)
    pn[15] = 1.0 if is_locked else 0.0

    trait_sc = total_trait_score([u.name for u in state.board], catalog)
    pn[16] = _clamp01(trait_sc / 12.0)
    pn[17] = _clamp01(sum(1 for u in state.board if u.star >= 2) / float(lv))
    pn[18] = _clamp01(
        sum(1 for u in state.board if u.name and u.name in all_targets) / float(lv)
    )

    star_counts: Counter[tuple[str, int]] = Counter()
    for u in state.board + state.bench:
        if u.name and u.star < 3:
            star_counts[(u.name, u.star)] += 1
    pair_cnt = sum(1 for c in star_counts.values() if c >= 2)
    pn[19] = _clamp01(pair_cnt / 4.0)

    has_shop_merge = False
    for raw in state.shop:
        name = catalog.resolve(raw) if raw else None
        if not name:
            continue
        res = simulate_add_unit(state.board, state.bench, UnitState(name=name, star=1), state.max_bench)
        if res is not None and res[2] > 0:
            has_shop_merge = True
            break
    pn[20] = 1.0 if has_shop_merge else 0.0
    pn[21] = 1.0 if hp_val <= 30 else (0.5 if hp_val <= 55 else 0.0)
    xp_need = catalog.xp_needed(lv)
    pn[22] = 1.0 if lv >= MAX_LEVEL else _clamp01(state.xp / float(max(1, xp_need)))
    pn[23] = _clamp01(recent_win_rate)
    return pn


class CommanderFly:
    """8192 神經元稀疏高活化指揮官（819 感知 : 5734 隱藏 : 1639 決策群體投票）。"""

    def __init__(
        self,
        n_pn: int = 24,
        n_sens: int = 819,
        n_kc: int = 5734,
        n_dec: int = 1639,
        n_mbon: int = 15,
        k_active: int = 2867,
        n_mem: int = 64,
        kc_fan_in: int = 16,
        dec_fan_in: int = 24,
        seed: Optional[int] = None,
    ):
        self.n_pn = int(n_pn)
        self.n_sens = int(n_sens)
        self.n_kc = int(n_kc)
        self.n_dec = int(n_dec)
        self.n_mbon = int(n_mbon)
        self.k_active = int(min(k_active, n_kc))
        self.n_mem = int(n_mem)
        self.kc_fan_in = int(min(kc_fan_in, n_sens))
        self.dec_fan_in = int(min(dec_fan_in, n_kc))
        rng = np.random.default_rng(seed)

        # 1. 感知展開層（24 PN -> 819 感知神經元，每顆接 6 個感官特徵）
        w_pn = np.zeros((self.n_sens, self.n_pn), dtype=np.float32)
        pn_fan = min(6, self.n_pn)
        for i in range(self.n_sens):
            idx = rng.choice(self.n_pn, size=pn_fan, replace=False)
            w_pn[i, idx] = rng.uniform(-0.4, 1.0, size=pn_fan).astype(np.float32)
        self.W_pn_sens = w_pn
        self.b_sens = (rng.standard_normal(self.n_sens) * 0.08).astype(np.float32)

        # 2. 隱藏蕈狀體（819 -> 5734 KC 稀疏樹突連接 + 64 維短期記憶迴路）
        self.sens_idx = rng.integers(0, self.n_sens, size=(self.n_kc, self.kc_fan_in), dtype=np.int16)
        self.sens_w = (rng.standard_normal((self.n_kc, self.kc_fan_in)) * 0.35).astype(np.float32)
        self.W_mem_kc = (rng.standard_normal((self.n_kc, self.n_mem)) * 0.12).astype(np.float32)
        self.W_kc_mem = (rng.standard_normal((self.n_mem, self.n_kc)) * 0.06).astype(np.float32)

        # 3. 決策群體投票層（5734 KC -> 1639 決策神經元 -> 15 功能群平均投票）
        self.dec_idx = rng.integers(0, self.n_kc, size=(self.n_dec, self.dec_fan_in), dtype=np.int16)
        self.dec_w = (rng.standard_normal((self.n_dec, self.dec_fan_in)) * 0.45).astype(np.float32)
        self.b_dec = (rng.standard_normal(self.n_dec) * 0.12).astype(np.float32)
        self.b_mbon = (rng.standard_normal(self.n_mbon) * 0.10).astype(np.float32)

        self._group_slices = self._build_group_slices(self.n_dec, self.n_mbon)
        self.memory = np.zeros(self.n_mem, dtype=np.float32)
        self.eligibility = np.zeros_like(self.dec_w)
        self.gen = 1
        self.fitness = 0.0
        self.online_updates = 0

    @staticmethod
    def _build_group_slices(n_dec: int, n_mbon: int) -> list[tuple[int, int]]:
        base = n_dec // n_mbon
        rem = n_dec % n_mbon
        slices = []
        cur = 0
        for g in range(n_mbon):
            sz = base + (1 if g < rem else 0)
            slices.append((cur, cur + sz))
            cur += sz
        return slices

    @property
    def total_neurons(self) -> int:
        return self.n_sens + self.n_kc + self.n_dec

    def reset_memory(self) -> None:
        self.memory.fill(0.0)
        self.eligibility.fill(0.0)

    def _encode(self, pn: np.ndarray, *, update_memory: bool = True) -> tuple[np.ndarray, np.ndarray]:
        sens = np.maximum(0.0, self.W_pn_sens @ pn + self.b_sens)
        snorm = float(np.linalg.norm(sens))
        if snorm > 1e-6:
            sens = sens / (snorm / np.sqrt(self.n_sens * 0.25))

        kc_drive = np.sum(sens[self.sens_idx] * self.sens_w, axis=1) + 0.65 * (self.W_mem_kc @ self.memory)
        kc_raw = np.maximum(0.0, kc_drive)
        kc = np.zeros_like(kc_raw)
        if self.k_active < self.n_kc:
            top_idx = np.argpartition(kc_raw, -self.k_active)[-self.k_active:]
            kc[top_idx] = kc_raw[top_idx]
        else:
            kc[:] = kc_raw
        knorm = float(np.linalg.norm(kc))
        if knorm > 1e-6:
            kc /= knorm
        if update_memory:
            new_mem = np.tanh(self.W_kc_mem @ kc)
            self.memory = (0.65 * self.memory + 0.35 * new_mem).astype(np.float32)
        return sens, kc

    @staticmethod
    def _readout_96(sens: np.ndarray, kc: np.ndarray, dec: np.ndarray) -> list[float]:
        """將 8192 顆真實放電壓縮為 96 通道供 3D 腦部（24 感知 + 48 隱藏 + 24 決策）顯示。"""
        def pool_bins(arr: np.ndarray, bins: int, gain: float) -> np.ndarray:
            usable = (len(arr) // bins) * bins
            if usable <= 0:
                return np.full(bins, 0.2, dtype=np.float32)
            v = np.abs(arr[:usable]).reshape(bins, -1).max(axis=1) * gain
            return np.clip(v, 0.12, 1.0).astype(np.float32)

        s_vis = pool_bins(sens, 24, 1.1)
        k_vis = pool_bins(kc, 48, 22.0)
        d_vis = pool_bins(dec, 24, 1.25)
        return np.concatenate([s_vis, k_vis, d_vis]).tolist()

    def action_biases_from_raw(self, raw_mbon: np.ndarray) -> dict[str, float]:
        if len(raw_mbon) < 15:
            return {}
        return {
            key: float(np.tanh(raw_mbon[9 + idx]) * 3.2)
            for idx, key in enumerate(ACTION_BIAS_KEYS)
        }

    def forward(
        self,
        pn: np.ndarray,
        *,
        update_memory: bool = True,
    ) -> tuple[StrategyWeights, np.ndarray, list[float]]:
        pn_arr = np.asarray(pn, dtype=np.float32).reshape(self.n_pn)
        sens, kc = self._encode(pn_arr, update_memory=update_memory)
        kc_sel = kc[self.dec_idx]
        dec_act = np.tanh(np.sum(kc_sel * self.dec_w, axis=1) * 4.5 + self.b_dec)

        raw_mbon = np.empty(self.n_mbon, dtype=np.float32)
        for g, (a, b) in enumerate(self._group_slices):
            raw_mbon[g] = float(dec_act[a:b].mean()) * 2.4 + self.b_mbon[g]

        if update_memory:
            self.eligibility *= 0.80
            self.eligibility += (dec_act[:, None] * kc_sel).astype(np.float32) * 0.35

        weights = StrategyWeights.from_raw_outputs(raw_mbon[:9])
        return weights, raw_mbon, self._readout_96(sens, kc, dec_act)

    def online_learn(self, reward: float, lr: float = 0.03) -> None:
        """實戰持續學習：依血量/勝負回饋即時更新 1639 顆決策神經元突觸。"""
        r = float(np.clip(reward, -1.5, 1.5))
        if abs(r) < 1e-6:
            return
        self.dec_w += (lr * r) * self.eligibility
        np.clip(self.dec_w, -3.5, 3.5, out=self.dec_w)
        self.online_updates += 1

    def activity(self, pn: np.ndarray) -> list[float]:
        return self.forward(pn, update_memory=False)[2]

    def to_state_dict(self) -> dict:
        return {
            "n_pn": self.n_pn,
            "n_sens": self.n_sens,
            "n_kc": self.n_kc,
            "n_dec": self.n_dec,
            "n_mbon": self.n_mbon,
            "k_active": self.k_active,
            "n_mem": self.n_mem,
            "kc_fan_in": self.kc_fan_in,
            "dec_fan_in": self.dec_fan_in,
            "W_pn_sens": self.W_pn_sens,
            "b_sens": self.b_sens,
            "sens_idx": self.sens_idx,
            "sens_w": self.sens_w,
            "W_mem_kc": self.W_mem_kc,
            "W_kc_mem": self.W_kc_mem,
            "dec_idx": self.dec_idx,
            "dec_w": self.dec_w,
            "b_dec": self.b_dec,
            "b_mbon": self.b_mbon,
            "gen": self.gen,
            "fitness": self.fitness,
            "online_updates": self.online_updates,
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "CommanderFly":
        fly = cls(
            n_pn=int(d["n_pn"]),
            n_sens=int(d["n_sens"]),
            n_kc=int(d["n_kc"]),
            n_dec=int(d["n_dec"]),
            n_mbon=int(d["n_mbon"]),
            k_active=int(d["k_active"]),
            n_mem=int(d["n_mem"]),
            kc_fan_in=int(d["kc_fan_in"]),
            dec_fan_in=int(d["dec_fan_in"]),
        )
        fly.W_pn_sens = np.asarray(d["W_pn_sens"], dtype=np.float32).copy()
        fly.b_sens = np.asarray(d["b_sens"], dtype=np.float32).copy()
        fly.sens_idx = np.asarray(d["sens_idx"], dtype=np.int16).copy()
        fly.sens_w = np.asarray(d["sens_w"], dtype=np.float32).copy()
        fly.W_mem_kc = np.asarray(d["W_mem_kc"], dtype=np.float32).copy()
        fly.W_kc_mem = np.asarray(d["W_kc_mem"], dtype=np.float32).copy()
        fly.dec_idx = np.asarray(d["dec_idx"], dtype=np.int16).copy()
        fly.dec_w = np.asarray(d["dec_w"], dtype=np.float32).copy()
        fly.b_dec = np.asarray(d["b_dec"], dtype=np.float32).copy()
        fly.b_mbon = np.asarray(d["b_mbon"], dtype=np.float32).copy()
        fly.gen = int(d.get("gen", 1))
        fly.fitness = float(d.get("fitness", 0.0))
        fly.online_updates = int(d.get("online_updates", 0))
        fly.reset_memory()
        return fly

    def clone(self) -> "CommanderFly":
        return CommanderFly.from_state_dict(self.to_state_dict())

    def crossover(self, other: "CommanderFly", rng: np.random.Generator) -> "CommanderFly":
        child = self.clone()
        s_mask = rng.random(self.n_sens) > 0.5
        child.W_pn_sens[s_mask] = other.W_pn_sens[s_mask]
        child.b_sens[s_mask] = other.b_sens[s_mask]

        k_mask = rng.random(self.n_kc) > 0.5
        child.sens_idx[k_mask] = other.sens_idx[k_mask]
        child.sens_w[k_mask] = other.sens_w[k_mask]
        child.W_mem_kc[k_mask] = other.W_mem_kc[k_mask]
        child.W_kc_mem[:, k_mask] = other.W_kc_mem[:, k_mask]

        d_mask = rng.random(self.n_dec) > 0.5
        child.dec_idx[d_mask] = other.dec_idx[d_mask]
        child.dec_w[d_mask] = other.dec_w[d_mask]
        child.b_dec[d_mask] = other.b_dec[d_mask]

        b_mask = rng.random(self.n_mbon) > 0.5
        child.b_mbon[b_mask] = other.b_mbon[b_mask]
        child.fitness = 0.0
        child.reset_memory()
        return child

    def mutate(
        self,
        rng: np.random.Generator,
        *,
        sigma: float = 0.12,
        pn_sigma: float = 0.06,
        rewire_prob: float = 0.015,
    ) -> "CommanderFly":
        self.dec_w += (rng.standard_normal(self.dec_w.shape) * sigma).astype(np.float32)
        np.clip(self.dec_w, -3.5, 3.5, out=self.dec_w)
        self.b_dec += (rng.standard_normal(self.b_dec.shape) * (sigma * 0.8)).astype(np.float32)
        np.clip(self.b_dec, -2.5, 2.5, out=self.b_dec)
        self.b_mbon += (rng.standard_normal(self.b_mbon.shape) * (sigma * 1.2)).astype(np.float32)
        np.clip(self.b_mbon, -3.5, 3.5, out=self.b_mbon)

        self.sens_w += (rng.standard_normal(self.sens_w.shape) * (sigma * 0.6)).astype(np.float32)
        np.clip(self.sens_w, -2.5, 2.5, out=self.sens_w)
        self.W_mem_kc += (rng.standard_normal(self.W_mem_kc.shape) * (sigma * 0.5)).astype(np.float32)
        np.clip(self.W_mem_kc, -2.0, 2.0, out=self.W_mem_kc)
        self.W_kc_mem += (rng.standard_normal(self.W_kc_mem.shape) * (sigma * 0.5)).astype(np.float32)
        np.clip(self.W_kc_mem, -2.0, 2.0, out=self.W_kc_mem)

        active_pn = self.W_pn_sens != 0.0
        noise_pn = (rng.standard_normal(self.W_pn_sens.shape) * pn_sigma).astype(np.float32)
        self.W_pn_sens[active_pn] = np.clip(self.W_pn_sens[active_pn] + noise_pn[active_pn], -1.5, 1.5)

        if rewire_prob > 0.0:
            n_rew_d = int(rng.binomial(self.n_dec, rewire_prob))
            if n_rew_d > 0:
                d_ids = rng.integers(0, self.n_dec, size=n_rew_d)
                cols = rng.integers(0, self.dec_fan_in, size=n_rew_d)
                self.dec_idx[d_ids, cols] = rng.integers(0, self.n_kc, size=n_rew_d, dtype=np.int16)
        return self

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, **self.to_state_dict())

    @classmethod
    def load(cls, path: Path | str) -> "CommanderFly":
        data = np.load(Path(path))
        if "n_sens" not in data or "n_dec" not in data:
            raise ValueError("舊版指揮官權重格式不相容於 8192 v4，請重新演化 commander_best.npz")
        return cls.from_state_dict({k: data[k] for k in data.files})