import argparse
import csv
import ctypes
import json
import random
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import mss
import numpy as np

# 強制啟用 DPI 感知，確保截圖與滑鼠座標對齊實體像素
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

try:
    from rapidocr_onnxruntime import RapidOCR
    HAS_OCR = True
except Exception:
    HAS_OCR = False


# === 1. 螢幕自動座標與 OP.GG 兩套陣容定義 ===
POP_DIR = Path("fly_population")
POP_SIZE = 4

SCREEN_W = ctypes.windll.user32.GetSystemMetrics(0)
SCREEN_H = ctypes.windll.user32.GetSystemMetrics(1)


def _pt(rx: float, ry: float) -> tuple[int, int]:
    return (int(SCREEN_W * rx), int(SCREEN_H * ry))


SHOP_SLOTS = [
    _pt(0.310, 0.935),  # 商店第 1 格
    _pt(0.416, 0.935),  # 商店第 2 格
    _pt(0.523, 0.935),  # 商店第 3 格
    _pt(0.630, 0.935),  # 商店第 4 格
    _pt(0.736, 0.935),  # 商店第 5 格
]
SHOP_RX = [0.310, 0.416, 0.523, 0.630, 0.736]

BENCH_SLOTS = [
    _pt(0.230, 0.740),
    _pt(0.295, 0.740),
    _pt(0.360, 0.740),
    _pt(0.425, 0.740),
    _pt(0.490, 0.740),
]
BOARD_HEXES = [
    _pt(0.380, 0.560),
    _pt(0.460, 0.560),
    _pt(0.540, 0.560),
    _pt(0.620, 0.560),
    _pt(0.500, 0.620),
]

VISION_ROI = (int(SCREEN_H * 0.15), int(SCREEN_H * 0.99), int(SCREEN_W * 0.14), int(SCREEN_W * 0.86))
HP_ROI = (int(SCREEN_H * 0.18), int(SCREEN_H * 0.72), int(SCREEN_W * 0.90), int(SCREEN_W * 0.99))

# 從 OP.GG 兩張攻略抽出的陣容清單
COMPS = {
    "jax": {
        "label": "賈克斯重抽",
        "core": ["賈克斯", "瑟菈紛", "凱能", "莉莉亞", "納瑟斯", "卡桑帝", "菲艾", "雷歐娜"],
        "early": ["希格斯"],
        "prefer_reroll": True,
        "prefer_xp": False,
    },
    "kayle": {
        "label": "爵士樂凱爾",
        "core": ["凱爾", "梅爾", "約瑞科", "巴德", "斯溫", "加里歐", "歐拉夫", "卡蜜兒", "斯米奇"],
        "early": ["凱能", "納瑟斯", "賈克斯", "希格斯"],
        "prefer_reroll": False,
        "prefer_xp": True,
    },
}

ALL_KNOWN_CHAMPS = sorted(
    set(COMPS["jax"]["core"] + COMPS["jax"]["early"] + COMPS["kayle"]["core"] + COMPS["kayle"]["early"])
)


# === 2. Windows 虛擬輸入引擎（已含 SetCursorPos 同步修正） ===
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

SCAN_CODES = {"d": 0x20, "f": 0x21}
ULONG_PTR = ctypes.c_size_t


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def get_cursor_pos() -> tuple[int, int]:
    pt = POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class VirtualInput:
    def __init__(self):
        self.user32 = ctypes.windll.user32
        self.screen_w = SCREEN_W
        self.screen_h = SCREEN_H

    def _check_failsafe(self):
        cx, cy = get_cursor_pos()
        if cx <= 8 and cy <= 8:
            raise KeyboardInterrupt("滑鼠移至螢幕左上角，觸發緊急停止。")

    def _send(self, inp: INPUT):
        self.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def _move_abs(self, x: int, y: int):
        self.user32.SetCursorPos(int(x), int(y))
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(1, 0, 0, MOUSEEVENTF_MOVE, 0, 0)))
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(-1, 0, 0, MOUSEEVENTF_MOVE, 0, 0)))

    def move_to(self, tx: int, ty: int, jitter: int = 6):
        self._check_failsafe()
        sx, sy = get_cursor_pos()
        tx = int(np.clip(tx + random.randint(-jitter, jitter), 15, self.screen_w - 15))
        ty = int(np.clip(ty + random.randint(-jitter, jitter), 15, self.screen_h - 15))

        steps = random.randint(10, 16)
        for i in range(1, steps + 1):
            self._check_failsafe()
            t = i / steps
            ease = t * t * (3 - 2 * t)
            cx = int(sx + (tx - sx) * ease)
            cy = int(sy + (ty - sy) * ease)
            self._move_abs(cx, cy)
            time.sleep(random.uniform(0.005, 0.011))

    def click(self, x: int, y: int):
        self.move_to(x, y)
        time.sleep(random.uniform(0.03, 0.06))
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)))
        time.sleep(random.uniform(0.04, 0.08))
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)))

    def drag(self, p1: tuple[int, int], p2: tuple[int, int]):
        self.move_to(*p1)
        time.sleep(0.06)
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)))
        time.sleep(0.08)
        self.move_to(*p2)
        time.sleep(0.07)
        self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)))

    def press_key(self, key: str):
        self._check_failsafe()
        code = SCAN_CODES.get(key.lower())
        if code is None:
            return
        self._send(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, code, KEYEVENTF_SCANCODE, 0, 0)))
        time.sleep(random.uniform(0.05, 0.09))
        self._send(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, code, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, 0)))


# === 3. 商店讀牌器（OCR 辨識英雄名 ＋ 湊對金光偵測） ===
class ShopPerception:
    def __init__(self, enable_ocr: bool = True):
        self.ocr = RapidOCR() if (enable_ocr and HAS_OCR) else None
        if enable_ocr and not HAS_OCR:
            print("[提示] 未安裝 rapidocr-onnxruntime，暫改用「發光湊對偵測＋純視覺」模式。")

    @staticmethod
    def _fuzzy_match(raw_text: str) -> str | None:
        cleaned = "".join(ch for ch in raw_text if "\u4e00" <= ch <= "\u9fff")
        if not cleaned:
            return None
        # 1. 優先精準包含比對
        for name in ALL_KNOWN_CHAMPS:
            if name in cleaned:
                return name
        # 2. 容錯比對（針對 3 字英雄名允許 1 字 OCR 誤判）
        best_name, best_hits = None, 0
        for name in ALL_KNOWN_CHAMPS:
            hits = sum(1 for ch in set(name) if ch in cleaned)
            min_need = 2 if len(name) >= 3 else 2
            if hits >= min_need and hits > best_hits:
                best_hits = hits
                best_name = name
        return best_name

    def scan(self, frame_bgr: np.ndarray, save_debug: bool = False) -> tuple[list[str | None], list[float], list[str]]:
        h, w = frame_bgr.shape[:2]
        names: list[str | None] = []
        glows: list[float] = []
        raw_texts: list[str] = []
        debug_img = frame_bgr.copy() if save_debug else None

        for rx in SHOP_RX:
            # 1) 偵測卡片外框是否有金色湊對發光
            gx1 = max(0, int(w * (rx - 0.051)))
            gx2 = min(w, int(w * (rx + 0.051)))
            gy1 = max(0, int(h * 0.860))
            gy2 = min(h, int(h * 0.992))
            card_roi = frame_bgr[gy1:gy2, gx1:gx2]
            hsv = cv2.cvtColor(card_roi, cv2.COLOR_BGR2HSV)
            gold_mask = cv2.inRange(hsv, (15, 130, 170), (35, 255, 255))
            glow_ratio = float(np.count_nonzero(gold_mask)) / max(1, gold_mask.size)
            glows.append(min(1.0, glow_ratio * 6.0))

            # 2) 裁切卡片底部名稱條做 OCR
            nx1 = max(0, int(w * (rx - 0.055)))
            nx2 = min(w, int(w * (rx + 0.036)))
            ny1 = max(0, int(h * 0.948))
            ny2 = min(h, int(h * 0.996))
            if debug_img is not None:
                cv2.rectangle(debug_img, (nx1, ny1), (nx2, ny2), (0, 255, 0), 2)

            matched = None
            raw_str = ""
            if self.ocr is not None and ny2 > ny1 and nx2 > nx1:
                strip = frame_bgr[ny1:ny2, nx1:nx2]
                strip_up = cv2.resize(strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                result, _ = self.ocr(strip_up)
                if result:
                    raw_str = "".join(item[1] for item in result)
                    matched = self._fuzzy_match(raw_str)

            names.append(matched)
            raw_texts.append(raw_str)

        if debug_img is not None:
            cv2.imwrite("debug_shop_ocr.png", debug_img[int(h * 0.80):, :])
        return names, glows, raw_texts


# === 4. OP.GG 多巴胺教練（具自動分流與逐步退場機制） ===
class OPGGCoach:
    def __init__(self, comp_mode: str = "auto", fade_steps: int = 1500):
        self.comp_mode = comp_mode  # auto | jax | kayle
        self.active_comp = comp_mode if comp_mode in COMPS else "both"
        self.fade_steps = max(1, fade_steps)
        self.comp_hits = {"jax": 0, "kayle": 0}
        self.early_rerolls = 0

    def coach_weight(self, total_steps: int) -> float:
        """隨訓練步數從 1.0 線性退場至 0.0，最後全權交給果蠅自主演化"""
        return max(0.0, 1.0 - (total_steps / self.fade_steps))

    def target_scores(self, shop_names: list[str | None]) -> list[float]:
        scores = []
        for name in shop_names:
            if name is None:
                scores.append(0.0)
                continue
            if self.active_comp == "both":
                in_jax = name in COMPS["jax"]["core"] or name in COMPS["jax"]["early"]
                in_kayle = name in COMPS["kayle"]["core"] or name in COMPS["kayle"]["early"]
                scores.append(1.0 if (in_jax or in_kayle) else 0.0)
            else:
                cfg = COMPS[self.active_comp]
                if name in cfg["core"]:
                    scores.append(1.0)
                elif name in cfg["early"]:
                    scores.append(0.5)
                else:
                    scores.append(0.0)
        return scores

    def evaluate_action(
        self,
        action_id: int,
        shop_names: list[str | None],
        target_flags: list[float],
        glows: list[float],
        total_steps: int,
    ) -> tuple[float, str]:
        """回傳 (多巴胺淨值 [-1 ~ +1], 教練評語)"""
        w = self.coach_weight(total_steps)
        if w <= 0.0:
            return 0.0, "教練已退場(全自主)"

        has_target = any(t >= 0.8 for t in target_flags)
        note = ""
        delta = 0.0

        if 1 <= action_id <= 5:
            idx = action_id - 1
            bought_name = shop_names[idx]
            t_val = target_flags[idx]
            g_val = glows[idx]

            # 記錄買到的專屬牌，在 auto 模式下累積 3 張後鎖定陣容方向
            if bought_name:
                jax_only = bought_name in COMPS["jax"]["core"] and bought_name not in COMPS["kayle"]["core"]
                kayle_only = bought_name in COMPS["kayle"]["core"] and bought_name not in COMPS["jax"]["core"]
                if jax_only:
                    self.comp_hits["jax"] += 1
                if kayle_only:
                    self.comp_hits["kayle"] += 1
                if self.comp_mode == "auto" and self.active_comp == "both":
                    if self.comp_hits["jax"] >= 3:
                        self.active_comp = "jax"
                    elif self.comp_hits["kayle"] >= 3:
                        self.active_comp = "kayle"

            if t_val >= 0.8:
                delta = +0.9 * w
                note = f"命中核心({bought_name})"
            elif t_val >= 0.4:
                delta = +0.45 * w
                note = f"命中過渡({bought_name})"
            elif g_val >= 0.35:
                delta = +0.35 * w
                note = "買進發光湊對"
            elif has_target:
                delta = -0.35 * w
                note = "放著目標牌買錯張"

        elif action_id == 6:  # REROLL_D
            if has_target:
                delta = -0.85 * w
                note = "把目標牌刷掉了(懲罰)"
            elif self.active_comp in ("jax", "both") and self.early_rerolls < 4:
                self.early_rerolls += 1
                delta = +0.25 * w
                note = f"重抽解鎖瑟菈紛({self.early_rerolls}/4)"

        elif action_id == 7:  # BUY_XP_F
            if self.active_comp == "kayle":
                delta = +0.20 * w
                note = "凱爾營運拉等"

        elif action_id == 8:  # DRAG_TO_BOARD
            delta = +0.18 * w
            note = "補兵上場"

        return delta, note


# === 5. 果蠅大腦（雙通道視覺＋攻略感官融入蕈狀體，支援族群演化） ===
class DrosophilaBrain:
    ACTION_NAMES = [
        "IDLE",
        "BUY_SLOT_1",
        "BUY_SLOT_2",
        "BUY_SLOT_3",
        "BUY_SLOT_4",
        "BUY_SLOT_5",
        "REROLL_D",
        "BUY_XP_F",
        "DRAG_TO_BOARD",
    ]

    def __init__(self, weights_path: Path, seed: int = 42):
        self.n_lum = 3335
        self.n_col = 811
        self.n_vis = self.n_lum + self.n_col
        self.n_cue = 10  # 5 格目標標記 + 5 格發光強度
        self.n_kc = 512
        self.n_actions = len(self.ACTION_NAMES)
        self.weights_path = weights_path

        rng = np.random.default_rng(seed)
        if weights_path.exists():
            data = np.load(weights_path)
            self.w_vis_kc = data["w_vis_kc"].astype(np.float32)
            self.w_cue_kc = data["w_cue_kc"].astype(np.float32)
            self.w_kc_mbon = data["w_kc_mbon"].astype(np.float32)
            self.total_steps = int(data["total_steps"])
            print(f"[果蠅大腦] 載入個體 {weights_path.stem}（累積步數：{self.total_steps}）")
        else:
            vis_mask = (rng.random((self.n_vis, self.n_kc)) < 0.05).astype(np.float32)
            self.w_vis_kc = rng.uniform(0.01, 0.05, (self.n_vis, self.n_kc)).astype(np.float32) * vis_mask
            cue_mask = (rng.random((self.n_cue, self.n_kc)) < 0.25).astype(np.float32)
            self.w_cue_kc = rng.uniform(0.30, 0.80, (self.n_cue, self.n_kc)).astype(np.float32) * cue_mask
            self.w_kc_mbon = rng.uniform(0.025, 0.055, (self.n_kc, self.n_actions)).astype(np.float32)
            self.total_steps = 0
            print(f"[果蠅大腦] 建立全新個體 {weights_path.stem}")

        self.eligibility = np.zeros_like(self.w_kc_mbon)

    def save(self):
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.weights_path,
            w_vis_kc=self.w_vis_kc,
            w_cue_kc=self.w_cue_kc,
            w_kc_mbon=self.w_kc_mbon,
            total_steps=np.array(self.total_steps),
        )

    def encode_vision(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        y1, y2, x1, x2 = VISION_ROI
        roi = frame_bgr[min(y1, h - 1):min(y2, h), min(x1, w - 1):min(x2, w)]
        if roi.size == 0:
            roi = frame_bgr

        gray = cv2.cvtColor(cv2.resize(roi, (67, 50)), cv2.COLOR_BGR2GRAY)
        r1_r6 = (gray.flatten()[: self.n_lum] / 255.0).astype(np.float32)

        hsv = cv2.cvtColor(cv2.resize(roi, (29, 28)), cv2.COLOR_BGR2HSV)
        r8 = (hsv[:, :, 1].flatten()[: self.n_col] / 255.0).astype(np.float32)
        return r1_r6, r8

    def decide(self, r1_r6: np.ndarray, r8: np.ndarray, cue_vec: np.ndarray) -> tuple[int, np.ndarray]:
        vis = np.concatenate([r1_r6, r8])
        vis_drive = vis @ self.w_vis_kc
        cue_drive = cue_vec @ self.w_cue_kc
        # 將視覺與攻略感官標準化後共同匯入蕈狀體 KC，經 APL 側抑制保留前 15% 活躍細胞
        raw_drive = (vis_drive / (float(vis_drive.max()) + 1e-6)) + 1.2 * cue_drive
        threshold = np.percentile(raw_drive, 85)
        drive = np.maximum(0.0, raw_drive - threshold)
        max_d = float(drive.max())
        i_kc = (drive / max_d) * 0.45 if max_d > 1e-6 else drive

        v_kc = np.zeros(self.n_kc, dtype=np.float32)
        v_mbon = np.zeros(self.n_actions, dtype=np.float32)
        kc_spikes = np.zeros(self.n_kc, dtype=np.float32)
        mbon_spikes = np.zeros(self.n_actions, dtype=np.float32)

        for _ in range(20):
            v_kc = 0.85 * v_kc + i_kc
            s_kc = (v_kc >= 1.0).astype(np.float32)
            v_kc[s_kc > 0] = 0.0
            kc_spikes += s_kc

            v_mbon = 0.85 * v_mbon + (s_kc @ self.w_kc_mbon)
            s_mbon = (v_mbon >= 1.0).astype(np.float32)
            v_mbon[s_mbon > 0] = 0.0
            mbon_spikes += s_mbon

        # 記錄本次決策所動用的突觸資格跡
        self.eligibility = 0.65 * self.eligibility + np.outer(kc_spikes, mbon_spikes) / 220.0
        self.total_steps += 1

        rates = mbon_spikes + np.random.normal(0.0, 0.14, size=self.n_actions)
        action_id = int(np.argmax(rates))
        return action_id, mbon_spikes

    def apply_dopamine(self, dopamine: float):
        """正值 = PAM 獎賞增強突觸；負值 = PPL101 懲罰抑制突觸"""
        if abs(dopamine) < 1e-5:
            return
        lr = 0.010
        self.w_kc_mbon = np.clip(self.w_kc_mbon + lr * dopamine * self.eligibility, 0.005, 0.18)


# === 6. 族群演化管理（4 隻果蠅淘汰與突變繁殖） ===
class EvolutionManager:
    def __init__(self, pop_dir: Path = POP_DIR, pop_size: int = POP_SIZE):
        self.pop_dir = pop_dir
        self.pop_size = pop_size
        self.meta_path = pop_dir / "population.json"
        self.pop_dir.mkdir(parents=True, exist_ok=True)
        self.meta = self._load_or_init()

    def _load_or_init(self) -> dict:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        meta = {
            "generation": 1,
            "flies": [{"id": i, "played": False, "fitness": 0.0, "steps": 0} for i in range(self.pop_size)],
        }
        self._save_meta(meta)
        return meta

    def _save_meta(self, meta: dict):
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def select_fly(self, force_id: int | None = None) -> tuple[int, Path, int]:
        if force_id is not None:
            fid = force_id % self.pop_size
        else:
            unplayed = [f["id"] for f in self.meta["flies"] if not f["played"]]
            fid = unplayed[0] if unplayed else 0
        return fid, self.pop_dir / f"fly_{fid}.npz", self.meta["generation"]

    def record_and_maybe_evolve(self, fly_id: int, session_steps: int, fitness: float):
        if session_steps < 12:
            print(f"[演化管理] 本場僅執行 {session_steps} 步（未滿 12 步），不計入世代評分。")
            return

        for f in self.meta["flies"]:
            if f["id"] == fly_id:
                f["played"] = True
                f["fitness"] = round(fitness, 2)
                f["steps"] = session_steps
                break
        self._save_meta(self.meta)
        print(f"[演化管理] 第 {self.meta['generation']} 代 fly_{fly_id} 評分登錄：Fitness={fitness:.2f}")

        if all(f["played"] for f in self.meta["flies"]):
            self._evolve_next_generation()

    def _evolve_next_generation(self):
        ranked = sorted(self.meta["flies"], key=lambda x: x["fitness"], reverse=True)
        parents = ranked[:2]
        losers = ranked[2:]
        next_gen = self.meta["generation"] + 1
        print(f"\n=== 觸發世代進化！Gen {self.meta['generation']} -> Gen {next_gen} ===")
        print(f"晉級親代：fly_{parents[0]['id']} ({parents[0]['fitness']})、fly_{parents[1]['id']} ({parents[1]['fitness']})")

        rng = np.random.default_rng()
        for idx, loser in enumerate(losers):
            parent = parents[idx % len(parents)]
            src = np.load(self.pop_dir / f"fly_{parent['id']}.npz")
            # 複製親代突觸並施加隨機突變（同時微調感官連結與決策連結）
            mut_mbon = np.clip(
                src["w_kc_mbon"] + rng.normal(0.0, 0.004, src["w_kc_mbon"].shape).astype(np.float32),
                0.005,
                0.18,
            )
            mut_cue = np.clip(
                src["w_cue_kc"] + rng.normal(0.0, 0.03, src["w_cue_kc"].shape).astype(np.float32),
                0.0,
                1.2,
            )
            np.savez(
                self.pop_dir / f"fly_{loser['id']}.npz",
                w_vis_kc=src["w_vis_kc"],
                w_cue_kc=mut_cue,
                w_kc_mbon=mut_mbon,
                total_steps=src["total_steps"],
            )
            print(f"淘汰 fly_{loser['id']} -> 由 fly_{parent['id']} 突變繁衍新子代")

        self.meta["generation"] = next_gen
        self.meta["flies"] = [{"id": i, "played": False, "fitness": 0.0, "steps": 0} for i in range(self.pop_size)]
        self._save_meta(self.meta)


def estimate_hp_ratio(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    y1, y2, x1, x2 = HP_ROI
    roi = frame_bgr[min(y1, h - 1):min(y2, h), min(x1, w - 1):min(x2, w)]
    if roi.size == 0:
        return 1.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (25, 80, 80), (90, 255, 255))
    return float(np.count_nonzero(mask)) / mask.size


def execute_action(vin: VirtualInput, action_id: int):
    if action_id == 0:
        return
    elif 1 <= action_id <= 5:
        vin.click(*SHOP_SLOTS[action_id - 1])
    elif action_id == 6:
        vin.press_key("d")
    elif action_id == 7:
        vin.press_key("f")
    elif action_id == 8:
        vin.drag(random.choice(BENCH_SLOTS), random.choice(BOARD_HEXES))


def run_debug_ocr():
    print("3 秒後截取商店 5 格名稱測試 OCR，請切回《聯盟戰棋》全螢幕...")
    time.sleep(3)
    shop = ShopPerception(enable_ocr=True)
    with mss.mss() as sct:
        raw = np.array(sct.grab(sct.monitors[1]))
        frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    names, glows, raws = shop.scan(frame, save_debug=True)
    for i in range(5):
        print(f"商店第 {i + 1} 格 | 原始辨識='{raws[i]}' | 對應攻略牌={names[i]} | 發光值={glows[i]:.2f}")
    print("已輸出裁切框預覽圖：debug_shop_ocr.png（請打開確認綠框是否框住 5 張牌的名字）")


def main():
    parser = argparse.ArgumentParser(description="PC TFT Drosophila + OP.GG Coach + Evolution")
    parser.add_argument("--comp", choices=["auto", "jax", "kayle"], default="auto", help="攻略目標陣容")
    parser.add_argument("--vision", choices=["intact", "blank", "frozen"], default="intact")
    parser.add_argument("--fade-steps", type=int, default=1500, help="教練完全退場的累積步數（0=純自主無教練）")
    parser.add_argument("--fly-id", type=int, default=None, help="手動指定出戰果蠅編號 (0~3)")
    parser.add_argument("--interval", type=float, default=2.0, help="平均決策間隔秒數")
    parser.add_argument("--debug-ocr", action="store_true", help="測試商店讀牌並輸出綠框預覽圖")
    args = parser.parse_args()

    if not is_admin():
        print("[警告] 非系統管理員權限，請用系統管理員開啟 CMD。")

    if args.debug_ocr:
        run_debug_ocr()
        return

    evo = EvolutionManager()
    fly_id, weights_path, gen = evo.select_fly(args.fly_id)
    brain = DrosophilaBrain(weights_path=weights_path, seed=100 + fly_id)
    shop_eye = ShopPerception(enable_ocr=(args.vision == "intact"))
    coach = OPGGCoach(comp_mode=args.comp, fade_steps=max(1, args.fade_steps))
    if args.fade_steps == 0:
        coach.fade_steps = 1
        brain.total_steps = max(brain.total_steps, 10)

    vin = VirtualInput()
    log_file = Path("pc_fly_evo_log.csv").open("a", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    if log_file.tell() == 0:
        writer.writerow([
            "timestamp", "gen", "fly_id", "step", "active_comp",
            "coach_w", "hp_ratio", "dopamine", "action", "shop_targets", "note",
        ])

    prev_hp = None
    safe_streak = 0
    frozen_frame = None
    session_steps = 0
    hp_sum = 0.0
    target_hits = 0
    punish_count = 0

    print(
        f"第 {gen} 代 | 出戰個體：fly_{fly_id} | 攻略={args.comp} | "
        f"目前教練權重={coach.coach_weight(brain.total_steps):.2f}"
    )
    print("倒數 5 秒啟動（請切回戰棋全螢幕；滑鼠甩至螢幕左上角立刻停止並結算）...")
    time.sleep(5)

    try:
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            while True:
                raw = np.array(sct.grab(monitor))
                frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

                hp = estimate_hp_ratio(frame)
                hp_drop = prev_hp is not None and (prev_hp - hp) > 0.04
                prev_hp = hp

                if args.vision == "blank":
                    vis_frame = np.zeros_like(frame)
                    shop_names, glows = [None] * 5, [0.0] * 5
                elif args.vision == "frozen":
                    if frozen_frame is None:
                        frozen_frame = frame.copy()
                    vis_frame = frozen_frame
                    shop_names, glows, _ = shop_eye.scan(vis_frame)
                else:
                    vis_frame = frame
                    shop_names, glows, _ = shop_eye.scan(vis_frame)

                target_flags = coach.target_scores(shop_names)
                cue_vec = np.array(target_flags + glows, dtype=np.float32)

                r1_r6, r8 = brain.encode_vision(vis_frame)
                action_id, spikes = brain.decide(r1_r6, r8, cue_vec)
                action_name = brain.ACTION_NAMES[action_id]
                execute_action(vin, action_id)

                # 計算「環境真實獎懲（永不退場）」＋「OP.GG 教練獎懲（隨步數退場）」
                env_dopamine = 0.0
                if hp_drop:
                    env_dopamine = -1.0
                    safe_streak = 0
                    punish_count += 1
                else:
                    safe_streak += 1
                    if safe_streak % 8 == 0:
                        env_dopamine = +0.25

                coach_dopa, note = coach.evaluate_action(
                    action_id, shop_names, target_flags, glows, brain.total_steps
                )
                total_dopa = env_dopamine + coach_dopa
                brain.apply_dopamine(total_dopa)

                if coach_dopa > 0.4:
                    target_hits += 1
                session_steps += 1
                hp_sum += hp

                shown_targets = [n for n, t in zip(shop_names, target_flags) if n and t > 0]
                cw = coach.coach_weight(brain.total_steps)
                print(
                    f"[G{gen}-F{fly_id} #{brain.total_steps:04d} | 陣容:{coach.active_comp:<5} 教練:{cw:.2f}] "
                    f"動作={action_name:<13} | 多巴胺={total_dopa:+.2f} | 商店目標={shown_targets} {note}"
                )
                writer.writerow([
                    f"{time.time():.1f}", gen, fly_id, brain.total_steps, coach.active_comp,
                    f"{cw:.3f}", f"{hp:.4f}", f"{total_dopa:.3f}", action_name,
                    "|".join(shown_targets), note,
                ])
                log_file.flush()

                if session_steps % 20 == 0:
                    brain.save()

                time.sleep(max(0.8, args.interval + random.uniform(-0.4, 0.7)))

    except KeyboardInterrupt as e:
        print(f"\n停止執行（{e or '使用者中斷'}），正在結算與存檔...")
    finally:
        brain.save()
        log_file.close()
        avg_hp = hp_sum / max(1, session_steps)
        fitness = session_steps * 0.4 + avg_hp * 40.0 + target_hits * 2.5 - punish_count * 3.0
        evo.record_and_maybe_evolve(fly_id, session_steps, fitness)
        print(f"存檔完成：fly_{fly_id}（本場步數={session_steps}，命中目標牌={target_hits} 次）")


if __name__ == "__main__":
    main()