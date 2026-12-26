"""可載入 8192 舊權重的 24576 神經元 PPO 決策大腦與線上學習器。
並結合戰棋槽位共享編碼（Slot-Equivariant Entity Perception）與因子化指標動作頭（Pointer Action Heads），
消除槽位排列過擬合、大幅提升無攻略（Zero-Guide Flex）泛化與自主強化學習效率。
"""
from __future__ import annotations

import copy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

try:
    import tft_runtime  # noqa: F401
except Exception:
    pass
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import torch.nn.functional as F

LEGACY_WIDTHS = (819, 5734, 1639)
DISTILLED_WIDTHS = (2458, 17203, 4915)
DEFAULT_WIDTHS = (8192, 5760, 10624)
N_SENS, N_HID, N_DEC = DEFAULT_WIDTHS
TOTAL_NEURONS = N_SENS + N_HID + N_DEC

_CACHED_DEFAULT_LAYOUT: Optional[dict[str, int]] = None


def _detect_default_layout(obs_dim: int, n_actions: int) -> Optional[dict[str, int]]:
    global _CACHED_DEFAULT_LAYOUT
    if n_actions != 136:
        return None
    if _CACHED_DEFAULT_LAYOUT is not None and _CACHED_DEFAULT_LAYOUT.get("obs_dim") == obs_dim:
        return _CACHED_DEFAULT_LAYOUT
    try:
        from tft_evaluator import Catalog

        cat = Catalog.from_source_file()
        n_c = len(cat.champs)
        n_t = len({t for c in cat.champs.values() for t in c.traits})
        exp = 32 + 5 * (n_c + 12) + 19 * (n_c + 14) + 2 * n_t
        if exp == obs_dim and n_c > 0:
            _CACHED_DEFAULT_LAYOUT = {
                "obs_dim": obs_dim,
                "n_champ": n_c,
                "n_trait": n_t,
                "global_dim": 32,
                "shop_extra": 12,
                "unit_extra": 14,
                "max_board": 10,
                "max_bench": 9,
            }
            return _CACHED_DEFAULT_LAYOUT
    except Exception:
        pass
    return None


class KWinners(nn.Module):
    def __init__(self, ratio: float = 0.5):
        super().__init__()
        self.ratio = ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = max(1, int(x.shape[-1] * self.ratio))
        if k == x.shape[-1]:
            # All channels compete on their learned zero crossings alone.
            return torch.relu(x)
        thr = torch.topk(x, k, dim=-1).values[..., -1:].detach()
        return torch.relu(x) * (x >= thr).to(x.dtype)


def _pool_region(vec_1d: torch.Tensor, bins: int) -> list[float]:
    """將單一腦區活化壓縮為 [0..1] 視覺化通道（保留峰值與動態對比）。"""
    chunks = torch.tensor_split(vec_1d.float(), bins)
    vals = torch.stack([c.mean() + 0.5 * c.max() if c.numel() > 0 else vec_1d.new_tensor(0.0) for c in chunks])
    hi = float(vals.max().item())
    if hi <= 1e-6:
        return [0.05] * bins
    norm = torch.clamp(vals / max(0.5, hi), 0.03, 1.0)
    return [round(float(v), 3) for v in norm.cpu().tolist()]


class PPOBrain(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        active_ratio: Optional[float] = None,
        layout: Optional[dict[str, int]] = None,
        champ_dropout: float = 0.25,
        widths: tuple[int, int, int] = DEFAULT_WIDTHS,
    ):
        super().__init__()
        self.widths = tuple(int(v) for v in widths)
        if len(self.widths) != 3 or min(self.widths) <= 0:
            raise ValueError("Expected three positive layer widths")
        ns, nh, nd = self.widths
        self.total_neurons = sum(self.widths)
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        if active_ratio is None:
            active_ratio = 1.0 if self.widths == DEFAULT_WIDTHS else 0.5
        if not 0.0 < active_ratio <= 1.0:
            raise ValueError("active_ratio must be in (0, 1]")
        self.active_ratio = float(active_ratio)
        self.champ_dropout = float(champ_dropout)
        self.layout = layout if layout is not None else _detect_default_layout(self.obs_dim, self.n_actions)

        if self.layout is not None:
            n_c = int(self.layout["n_champ"])
            n_t = int(self.layout["n_trait"])
            g_dim = int(self.layout["global_dim"])
            s_ext = int(self.layout["shop_extra"])
            u_ext = int(self.layout["unit_extra"])
            c_emb_dim = 12
            slot_dim = 48
            self.slot_dim = slot_dim

            # 共享英雄語義嵌入（各商店格、場上格、備戰格完全共用，杜絕特定格子記憶過擬合）
            self.champ_proj = nn.Linear(n_c, c_emb_dim, bias=False)
            self.shop_enc = nn.Sequential(
                nn.Linear(c_emb_dim + s_ext, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
                nn.Linear(slot_dim, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
            )
            self.board_enc = nn.Sequential(
                nn.Linear(c_emb_dim + u_ext, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
                nn.Linear(slot_dim, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
            )
            self.bench_enc = nn.Sequential(
                nn.Linear(c_emb_dim + u_ext, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
                nn.Linear(slot_dim, slot_dim),
                nn.LayerNorm(slot_dim),
                nn.GELU(),
            )
            # 聚合特徵（全局 + 全羈絆 + 5 商店池化/展開 + 場上池化 + 備戰池化）進入 感知神經元
            sens_in_dim = g_dim + 2 * n_t + 5 * slot_dim + 4 * slot_dim
            self.sens = nn.Sequential(nn.Linear(sens_in_dim, ns), nn.LayerNorm(ns), nn.ReLU())
            self.hid = nn.Sequential(nn.Linear(ns, nh), nn.LayerNorm(nh), KWinners(active_ratio))
            self.dec = nn.Sequential(nn.Linear(nh, nd), nn.LayerNorm(nd), nn.ReLU())

            # 因子化指標決策頭（由 決策神經元產生全局動作與各槽位對偶查詢向量）
            # 0:END, 1:REROLL, 2:LEVEL + 6 組動作族基準偏置 (BUY, SELL_BN, SELL_BD, DEPLOY, RETURN, SWAP)
            self.pi_global = nn.Linear(nd, 9)
            self.q_buy = nn.Linear(nd, slot_dim)
            self.k_buy = nn.Linear(slot_dim, slot_dim)

            self.q_sell_bn = nn.Linear(nd, slot_dim)
            self.k_sell_bn = nn.Linear(slot_dim, slot_dim)

            self.q_sell_bd = nn.Linear(nd, slot_dim)
            self.k_sell_bd = nn.Linear(slot_dim, slot_dim)

            self.q_deploy = nn.Linear(nd, slot_dim)
            self.k_deploy = nn.Linear(slot_dim, slot_dim)

            self.q_return = nn.Linear(nd, slot_dim)
            self.k_return = nn.Linear(slot_dim, slot_dim)

            self.q_swap_in = nn.Linear(nd, slot_dim)
            self.k_swap_in = nn.Linear(slot_dim, slot_dim)
            self.q_swap_out = nn.Linear(nd, slot_dim)
            self.k_swap_out = nn.Linear(slot_dim, slot_dim)
            self.swap_pair = nn.Linear(slot_dim, slot_dim, bias=False)

            nn.init.orthogonal_(self.pi_global.weight, 0.02)
            nn.init.zeros_(self.pi_global.bias)
        else:
            self.sens = nn.Sequential(nn.Linear(self.obs_dim, ns), nn.LayerNorm(ns), nn.ReLU())
            self.hid = nn.Sequential(nn.Linear(ns, nh), nn.LayerNorm(nh), KWinners(active_ratio))
            self.dec = nn.Sequential(nn.Linear(nh, nd), nn.LayerNorm(nd), nn.ReLU())
            self.pi = nn.Linear(nd, self.n_actions)
            nn.init.orthogonal_(self.pi.weight, 0.01)
            nn.init.zeros_(self.pi.bias)

        self.v = nn.Linear(nd, 1)
        nn.init.orthogonal_(self.v.weight, 0.1)
        nn.init.zeros_(self.v.bias)

    def _encode_structured(self, obs: torch.Tensor):
        lay = self.layout
        assert lay is not None
        n_c = lay["n_champ"]
        n_t = lay["n_trait"]
        g_dim = lay["global_dim"]
        s_dim = n_c + lay["shop_extra"]
        u_dim = n_c + lay["unit_extra"]
        mbd = lay["max_board"]
        mbn = lay["max_bench"]

        lead_shape = obs.shape[:-1]
        x = obs.reshape(-1, self.obs_dim)
        B = x.shape[0]

        g_feat = x[:, :g_dim]
        off = g_dim
        shop_raw = x[:, off:off + 5 * s_dim].reshape(B, 5, s_dim)
        off += 5 * s_dim
        board_raw = x[:, off:off + mbd * u_dim].reshape(B, mbd, u_dim)
        off += mbd * u_dim
        bench_raw = x[:, off:off + mbn * u_dim].reshape(B, mbn, u_dim)
        off += mbn * u_dim
        trait_feat = x[:, off:off + 2 * n_t]

        s_cid = self.champ_proj(shop_raw[:, :, :n_c])
        bd_cid = self.champ_proj(board_raw[:, :, :n_c])
        bn_cid = self.champ_proj(bench_raw[:, :, :n_c])

        if self.training and self.champ_dropout > 0.0:
            drop = (torch.rand((B, 1, 1), device=x.device) >= self.champ_dropout).to(x.dtype)
            s_cid = s_cid * drop
            bd_cid = bd_cid * drop
            bn_cid = bn_cid * drop

        shop_e = self.shop_enc(torch.cat([s_cid, shop_raw[:, :, n_c:]], dim=-1))      # [B, 5, D]
        board_e = self.board_enc(torch.cat([bd_cid, board_raw[:, :, n_c:]], dim=-1))  # [B, 10, D]
        bench_e = self.bench_enc(torch.cat([bn_cid, bench_raw[:, :, n_c:]], dim=-1))  # [B, 9, D]

        bd_occ = board_raw[:, :, n_c + 5:n_c + 6]  # occupied flag
        bn_occ = bench_raw[:, :, n_c + 5:n_c + 6]
        board_e = board_e * bd_occ
        bench_e = bench_e * bn_occ

        bd_mean = board_e.sum(dim=1) / bd_occ.sum(dim=1).clamp(min=1.0)
        bd_max = board_e.max(dim=1).values
        bn_mean = bench_e.sum(dim=1) / bn_occ.sum(dim=1).clamp(min=1.0)
        bn_max = bench_e.max(dim=1).values

        sens_in = torch.cat(
            [g_feat, trait_feat, shop_e.reshape(B, -1), bd_mean, bd_max, bn_mean, bn_max],
            dim=-1,
        )
        s = self.sens(sens_in)
        h = self.hid(s)
        d = self.dec(h)

        scale = self.slot_dim ** -0.5
        g_logits = self.pi_global(d)  # [B, 9]
        end_roll_lv = g_logits[:, :3]

        buy_l = (self.q_buy(d).unsqueeze(1) * self.k_buy(shop_e)).sum(-1) * scale + g_logits[:, 3:4]
        sell_bn_l = (self.q_sell_bn(d).unsqueeze(1) * self.k_sell_bn(bench_e)).sum(-1) * scale + g_logits[:, 4:5]
        sell_bd_l = (self.q_sell_bd(d).unsqueeze(1) * self.k_sell_bd(board_e)).sum(-1) * scale + g_logits[:, 5:6]
        dep_l = (self.q_deploy(d).unsqueeze(1) * self.k_deploy(bench_e)).sum(-1) * scale + g_logits[:, 6:7]
        ret_l = (self.q_return(d).unsqueeze(1) * self.k_return(board_e)).sum(-1) * scale + g_logits[:, 7:8]

        sw_in = (self.q_swap_in(d).unsqueeze(1) * self.k_swap_in(bench_e)).sum(-1) * scale    # [B, 9]
        sw_out = (self.q_swap_out(d).unsqueeze(1) * self.k_swap_out(board_e)).sum(-1) * scale  # [B, 10]
        sw_pair = torch.bmm(self.swap_pair(bench_e), board_e.transpose(1, 2)) * scale         # [B, 9, 10]
        swap_l = (sw_in.unsqueeze(2) + sw_out.unsqueeze(1) + sw_pair).reshape(B, mbn * mbd) + g_logits[:, 8:9]

        logits = torch.cat([end_roll_lv, buy_l, sell_bn_l, sell_bd_l, dep_l, ret_l, swap_l], dim=-1)
        value = self.v(d).squeeze(-1)

        logits = logits.reshape(*lead_shape, self.n_actions)
        value = value.reshape(lead_shape)
        s = s.reshape(*lead_shape, self.widths[0])
        h = h.reshape(*lead_shape, self.widths[1])
        d = d.reshape(*lead_shape, self.widths[2])
        return logits, value, (s, h, d)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None, return_acts: bool = False):
        if self.layout is not None:
            logits, value, acts = self._encode_structured(obs)
        else:
            s = self.sens(obs)
            h = self.hid(s)
            d = self.dec(h)
            logits = self.pi(d)
            value = self.v(d).squeeze(-1)
            acts = (s, h, d)

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        if return_acts:
            return logits, value, acts
        return logits, value

    @torch.no_grad()
    def activity(self, obs: torch.Tensor) -> torch.Tensor:
        """回傳完整神經元活化（供 3D UI 點雲與離線檢測使用）。"""
        _, _, (s, h, d) = self.forward(obs, return_acts=True)
        return torch.cat([s, h, d], dim=-1)

    @torch.no_grad()
    def activity_ui(self, obs: torch.Tensor) -> list[float]:
        """將 activity() 的全部真實神經元放電正規化至 [0.03..1.0]，1 對 1 驅動 FLYLOCK 3D 點雲。"""
        batched = obs if obs.dim() > 1 else obs.unsqueeze(0)
        raw = self.activity(batched[:1])[0].float()
        s, h, d = raw.split(self.widths)
        parts = []
        for seg in (s, h, d):
            scale = float(torch.quantile(seg, 0.98).item()) if seg.numel() > 0 else 1.0
            norm = torch.clamp(seg / max(0.25, scale), 0.03, 1.0)
            parts.append(norm)
        full = torch.cat(parts, dim=0).cpu().numpy().astype(np.float64)
        return np.round(full, 3).tolist()

    @torch.no_grad()
    def activity_channels(self, obs: torch.Tensor) -> list[float]:
        """回傳 96 通道 (24 SENS + 48 KC + 24 DEC) 正規化腦波供 FLYLOCK 3D 儀表板即時渲染。"""
        if obs.dim() > 1:
            obs = obs[0]
        _, _, (s, h, d) = self.forward(obs.unsqueeze(0), return_acts=True)
        return _pool_region(s[0], 24) + _pool_region(h[0], 48) + _pool_region(d[0], 24)


class PPOOnlineLearner:
    """實戰對局中的端到端線上自主學習器（支援未完賽快照回滾與 Clipped PPO 微調）。"""

    def __init__(
        self,
        model: PPOBrain,
        device: str = "cpu",
        *,
        lr: float = 8e-6,
        gamma: float = 0.995,
        lam: float = 0.95,
        clip: float = 0.12,
        anchor_model: Optional[PPOBrain] = None,
        kl_coef: float = 0.08,
    ):
        self.model = model
        self.device = device
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.kl_coef = float(kl_coef)
        self.anchor_model: Optional[PPOBrain] = None
        if anchor_model is not None:
            self.set_anchor(anchor_model)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.online_updates: int = 0
        self._snapshot: Optional[dict] = None
        self.clear_trajectory()

    def set_anchor(self, anchor: PPOBrain) -> None:
        self.anchor_model = copy.deepcopy(anchor).to(self.device)
        self.anchor_model.eval()
        for p in self.anchor_model.parameters():
            p.requires_grad_(False)

    def clear_trajectory(self) -> None:
        self.obs_buf: list[np.ndarray] = []
        self.mask_buf: list[np.ndarray] = []
        self.act_buf: list[int] = []
        self.logp_buf: list[float] = []
        self.val_buf: list[float] = []
        self.rew_buf: list[float] = []

    def capture_snapshot(self) -> None:
        self._snapshot = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def restore_snapshot(self) -> bool:
        if self._snapshot is None:
            self.clear_trajectory()
            return False
        self.model.load_state_dict({k: v.to(self.device) for k, v in self._snapshot.items()})
        self.model.eval()
        self.clear_trajectory()
        return True

    def record_step(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        action: int,
        logp: float,
        value: float,
    ) -> None:
        self.obs_buf.append(np.array(obs, dtype=np.float32, copy=True))
        self.mask_buf.append(np.array(mask, dtype=bool, copy=True))
        self.act_buf.append(int(action))
        self.logp_buf.append(float(logp))
        self.val_buf.append(float(value))
        self.rew_buf.append(0.0)

    def add_reward(self, reward: float) -> None:
        if self.rew_buf:
            self.rew_buf[-1] += float(reward)

    def finish_episode_update(self, terminal_reward: float = 0.0, min_steps: int = 3, epochs: int = 2) -> float:
        """完賽後依據整場真實軌跡與結算名次做安全 Clipped PPO 更新；步數不足自動還原。"""
        n = len(self.act_buf)
        if n < min_steps:
            self.restore_snapshot()
            return 0.0
        self.rew_buf[-1] += float(terminal_reward)

        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            next_v = self.val_buf[t + 1] if (t + 1) < n else 0.0
            delta = self.rew_buf[t] + self.gamma * next_v - self.val_buf[t]
            last = delta + self.gamma * self.lam * last
            adv[t] = last
        ret = adv + np.asarray(self.val_buf, dtype=np.float32)
        if n > 1 and float(adv.std()) > 1e-6:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        o_t = torch.as_tensor(np.stack(self.obs_buf), device=self.device)
        m_t = torch.as_tensor(np.stack(self.mask_buf), device=self.device)
        a_t = torch.as_tensor(self.act_buf, dtype=torch.long, device=self.device)
        lp_t = torch.as_tensor(self.logp_buf, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)

        self.model.train()
        last_loss = 0.0
        for _ in range(max(1, epochs)):
            logits, v = self.model(o_t, m_t)
            dist = Categorical(logits=logits)
            nlp = dist.log_prob(a_t)
            ratio = torch.exp(torch.clamp(nlp - lp_t, -5.0, 5.0))
            pg = -torch.min(
                ratio * adv_t,
                torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv_t,
            ).mean()
            vl = 0.5 * (ret_t - v).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + 0.5 * vl - 0.005 * ent
            if self.anchor_model is not None and self.kl_coef > 0.0:
                with torch.no_grad():
                    anc_logits, _ = self.anchor_model(o_t, m_t)
                    anc_logp = F.log_softmax(anc_logits, dim=-1)
                    anc_p = anc_logp.exp()
                cur_logp = F.log_softmax(logits, dim=-1)
                kl = (anc_p * (anc_logp - cur_logp) * m_t.float()).sum(dim=-1).mean()
                loss = loss + self.kl_coef * kl
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.opt.step()
            last_loss = float(loss.item())

        self.model.eval()
        self.online_updates += 1
        self._snapshot = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
        self.clear_trajectory()
        return last_loss


def save_brain(model: PPOBrain, path, extra: dict | None = None) -> None:
    payload = {
        "widths": model.widths,
        "obs_dim": model.obs_dim,
        "n_actions": model.n_actions,
        "active_ratio": getattr(model, "active_ratio", 0.5),
        "layout": getattr(model, "layout", None),
        "state": model.state_dict(),
        "extra": extra or {},
    }
    # Readers (including the dashboard) should only see complete checkpoints.
    dest = Path(path)
    with NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as file:
        tmp = Path(file.name)
    try:
        torch.save(payload, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def load_brain_checkpoint(path, device="cpu") -> tuple[PPOBrain, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    inferred = tuple(ck["state"][f"{layer}.0.weight"].shape[0] for layer in ("sens", "hid", "dec"))
    if tuple(ck.get("widths", inferred)) != inferred:
        raise ValueError("PPO layer sizes disagree with checkpoint tensors")
    m = PPOBrain(
        ck["obs_dim"],
        ck["n_actions"],
        active_ratio=float(ck.get("active_ratio", 0.5)),
        layout=ck.get("layout", None),
        widths=inferred,
    ).to(device)
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    return m, dict(ck.get("extra") or {})


def load_brain(path, device="cpu") -> PPOBrain:
    m, _ = load_brain_checkpoint(path, device=device)
    return m
