import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import random
import re
import threading
import time
from collections import deque
from pathlib import Path

from tft_runtime import resolve_device
import cv2
import mss
import numpy as np
import psutil
import requests
import torch
from ultralytics import YOLO

from tft_auto_queue import AutoQueueManager, load_ocr_engine, normalize, observe_lobby, read_ocr, select_monitor
from tft_carousel import carousel_visible, ring_units, intercept, tactician, contact, on_ring
from tft_auto_queue import NormalSession, end_dialog
from tft_strategy import reserve as bank_reserve

# =========================
# 0. DPI 感知與 Windows 原生虛擬輸入（適用 2K 全螢幕）
# =========================
user32 = ctypes.windll.user32
try:
    user32.SetProcessDPIAware()
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
BEST_PT = BASE_DIR / "runs" / "tft_yolo" / "weights" / "best.pt"
if not BEST_PT.is_file():
    BEST_PT = BASE_DIR / "models" / "vision" / "best.pt"
META_FILE = BASE_DIR / "choko_meta.json"
FLYLOCK_URL = "http://127.0.0.1:8765/api/update"

# 15 個動作，與 FLYLOCK 3D 鍵盤 1:1 對應
ACTIONS = [
    ("SHOP_1", "SHOP 1"), ("SHOP_2", "SHOP 2"), ("SHOP_3", "SHOP 3"),
    ("SHOP_4", "SHOP 4"), ("SHOP_5", "SHOP 5"),
    ("D_REROLL", "D REROLL"), ("F_LEVEL", "F LEVEL"), ("LOOT_ORB", "LOOT ORB"),
    ("AUGMENT", "AUGMENT"), ("CAROUSEL", "CAROUSEL"),
    ("POSITION", "POSITION"), ("SCOUT", "SCOUT"), ("BENCH", "BENCH"),
    ("SELL", "SELL"), ("WAIT", "IDLE"),
]
ACT_IDX = {a[0]: i for i, a in enumerate(ACTIONS)}
YOLO_INPUT_SIZE = 512  # Roboflow v1 使用 Stretch to 512×512

# 按鍵虛擬碼與掃描碼輸入結構（64-bit DirectX 全螢幕相容）
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

VK_F6, VK_F7, VK_F8, VK_F9 = 0x75, 0x76, 0x77, 0x78
VK_MAP = {
    "d": 0x44, "f": 0x46, "e": 0x45, "w": 0x57,
    "1": 0x31, "2": 0x32, "3": 0x33, "space": 0x20,
}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint),
        ("dwFlags", ctypes.c_uint),
        ("time", ctypes.c_uint),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_uint),
        ("time", ctypes.c_uint),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT_UNION(ctypes.Union):
    # 必須同時包含 MOUSEINPUT，64 位元 Windows 的 sizeof(INPUT) 才會是正確的 40 bytes
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("union", INPUT_UNION)]


def key_pressed_once(vk: int, prev_state: dict) -> bool:
    now = bool(user32.GetAsyncKeyState(vk) & 0x8000)
    was = prev_state.get(vk, False)
    prev_state[vk] = now
    return now and not was


def tft_window_foreground(mon, hwnd=None):
    hwnd = hwnd or user32.GetForegroundWindow()
    pid = wintypes.DWORD()
    rect = wintypes.RECT()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    x, y = (rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2
    if not (mon['left'] <= x < mon['left'] + mon['width'] and mon['top'] <= y < mon['top'] + mon['height']):
        return None
    try:
        process = psutil.Process(pid.value).name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    if process == "league of legends.exe":
        return "game"
    if process == "tftclient-win64-shipping.exe":
        return "tft"
    if process in {"leagueclientux.exe", "leagueclient.exe"}:
        return "client"
    return None


def client_bounds(hwnd):
    rect = wintypes.RECT()
    origin = wintypes.POINT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)) or not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    if rect.right <= 0 or rect.bottom <= 0 or user32.GetForegroundWindow() != hwnd:
        return None
    return {"left": origin.x, "top": origin.y, "width": rect.right, "height": rect.bottom}


def match_stage(frame, engine):
    h, w = frame.shape[:2]
    strip = frame[:int(.043*h), int(.39*w):int(.465*w)]
    if not strip.size:
        return None
    for raw, _, score in read_ocr(engine, cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)):
        if score >= .8 and re.fullmatch(r"[1-9][-－][1-9]", raw.strip()):
            return raw.strip().replace("－", "-")
    return None


def read_balance(frame,engine):
    h,w = frame.shape[:2]
    tile = frame[int(.812*h):int(.851*h),int(.493*w):int(.519*w)]
    text = extract_ocr_text(engine,cv2.resize(tile,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)).strip()
    return int(text) if text.isdecimal() and int(text)<=999 else None


def shop_visible(frame, engine):
    h, w = frame.shape[:2]
    area = frame[int(.805*h):, int(.145*w):int(.25*w)]
    if not area.size:
        return False
    labels = {normalize(t) for t, _, p in read_ocr(engine, cv2.resize(area, None, fx=2, fy=2,
                                                        interpolation=cv2.INTER_CUBIC)) if p >= .75}
    return {"購買經驗值", "重抽"} <= labels


def observe_client(sct, hwnd, engine):
    region = client_bounds(hwnd)
    if region is None:
        return None
    frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
    if user32.GetForegroundWindow() != hwnd:
        return None
    # 出局後上方仍保留回合，先判斷灰階結算遮罩。
    h,w = frame.shape[:2]
    field = frame[int(.19*h):int(.70*h):6,int(.25*w):int(.75*w):6]
    if field.size and np.mean(np.ptp(field,axis=2)<12) > .68:
        buttons = end_dialog(frame, engine)
        if buttons:
            return None, "TFT 完賽", buttons
        return None, "結算或等待載入", {}
    stage = match_stage(frame, engine)
    if stage:
        return stage, frame, region
    page, menu, buttons, rank = observe_lobby(frame, engine)
    print(f"[觀察] {page} 內容區 {region['width']}x{region['height']} 原點 ({region['left']}, {region['top']}) "
          f"選單 {menu} 按鈕 {buttons} 名次 {rank}", flush=True)
    return None, page, buttons


def tap_key(key_name: str, hold: float = 0.05):
    vk = VK_MAP.get(key_name.lower())
    if vk is None:
        return
    scan = user32.MapVirtualKeyW(vk, 0)
    extra = ctypes.pointer(ctypes.c_ulong(0))
    down = INPUT(INPUT_KEYBOARD, INPUT_UNION(ki=KEYBDINPUT(0, scan, KEYEVENTF_SCANCODE, 0, extra)))
    up = INPUT(INPUT_KEYBOARD, INPUT_UNION(ki=KEYBDINPUT(0, scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, extra)))
    if user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))!=1:
        print(f"[輸入] 按鍵 {key_name} 未送出")
        return False
    time.sleep(hold)
    return user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))==1


def move_and_click(x: int, y: int, right: bool = False, guard=lambda: True):
    if not guard():
        return False
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.03)
    cursor = wintypes.POINT()
    if not guard() or not user32.GetCursorPos(ctypes.byref(cursor)) or (cursor.x,cursor.y)!=(int(x),int(y)):
        return False
    flags = (MOUSEEVENTF_RIGHTDOWN,MOUSEEVENTF_RIGHTUP) if right else (MOUSEEVENTF_LEFTDOWN,MOUSEEVENTF_LEFTUP)
    for flag in flags:
        event = INPUT(0,INPUT_UNION(mi=MOUSEINPUT(dwFlags=flag)))
        if user32.SendInput(1,ctypes.byref(event),ctypes.sizeof(INPUT))!=1:
            print(f"[輸入] 滑鼠事件失敗 flag={flag} 錯誤={ctypes.windll.kernel32.GetLastError()}")
            return False
        time.sleep(.10)
    return True


def drag_unit(x1: int, y1: int, x2: int, y2: int, guard=lambda: True):
    if not guard():
        return
    user32.SetCursorPos(int(x1), int(y1))
    time.sleep(0.09)
    if not guard():
        return
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    try:
        time.sleep(.11)
        for step in range(1, 13):
            if not guard():
                return
            user32.SetCursorPos(round(x1+(x2-x1)*step/12), round(y1+(y2-y1)*step/12))
            time.sleep(.024)
        time.sleep(.10)
    finally:
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


# =========================
# 1. RapidOCR 與攻略庫防汙染把關器
# =========================
def extract_ocr_text(ocr_engine, crop_bgr) -> str:
    return " ".join(text for text, _, score in read_ocr(ocr_engine, crop_bgr) if score >= 0.55)


def _clean_kw(raw) -> str:
    s = re.sub(r"[\s·•\-_—:：,，。/]+", "", normalize(raw or ""))
    # 過濾單字元雜訊，避免 OCR 誤匹配汙染感官輸入
    return s if len(s) >= 2 else ""


class ChokoMetaGuard:
    """
    防止攻略清單汙染果蠅數據：
    1. 僅接受按陣容分組，每場最多鎖定 1 套主陣容（最多 12 個關鍵字）。
    2. 偵測商店亮燈率異常過高時發出警告。
    3. 有載入外部攻略時，自動將權重隔離至 fly_population_choko/。
    """

    def __init__(self, meta_path: Path | None):
        self.enabled = False
        self.meta_version = "baseline_none"
        self.pop_dir = BASE_DIR / "fly_population"
        self.comps = []
        self.locked_idx = None
        self.comp_scores = []
        self.ocr_reads = 0
        self.last_shop_signature = None
        self.recent_hit_ratios = deque(maxlen=20)
        self.high_rate_warned = False

        if meta_path is None or not meta_path.exists():
            print("[META] 未偵測到 choko_meta.json，使用純果蠅基準資料夾：fly_population/")
            return

        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[防汙染警告] choko_meta.json 讀取失敗（{e}），退回純果蠅基準模式")
            return

        if isinstance(data, dict) and isinstance(data.get("comps"), list) and data["comps"]:
            for idx, c in enumerate(data["comps"]):
                if not isinstance(c, dict):
                    continue
                if not isinstance(c.get("core"), list) or not isinstance(c.get("flex"), list):
                    continue
                core = [k for k in (_clean_kw(x) for x in c["core"] if isinstance(x, str)) if k]
                flex = [k for k in (_clean_kw(x) for x in c["flex"] if isinstance(x, str)) if k]
                # 單套去重並限制上限，避免一套塞太多牌變雜訊
                merged = list(dict.fromkeys(core + flex))
                if len(merged) > 12:
                    print(f"[防汙染警告] 陣容「{c.get('name', idx)}」關鍵字達 {len(merged)} 筆，已截斷至 12 筆")
                active_kws = merged[:12]
                if active_kws:
                    self.comps.append({
                        "name": str(c.get("name", f"Comp_{idx + 1}")),
                        "tier": str(c.get("tier", "?")),
                        "core": core[:12],
                        "keywords": active_kws,
                    })
            if self.comps:
                self.enabled = True
                self.meta_version = str(data.get("meta_version", "choko_custom"))
                fingerprint = hashlib.sha256(json.dumps([self.meta_version, self.comps], ensure_ascii=False).encode()).hexdigest()[:16]
                self.pop_dir = BASE_DIR / "fly_population_choko" / fingerprint
                self.comp_scores = [0] * len(self.comps)
                print(
                    f"[META] 已載入攻略庫 v={self.meta_version}（共 {len(self.comps)} 套陣容），"
                    f"權重已隔離至：{self.pop_dir.name}/"
                )
                return

        print("[防汙染警告] 攻略格式無效，必須使用按陣容分組的 comps；退回純基準模式。")

    def reset_match(self):
        self.locked_idx = None
        self.comp_scores = [0] * len(self.comps)
        self.ocr_reads = 0
        self.last_shop_signature = None
        self.recent_hit_ratios.clear()
        self.high_rate_warned = False

    @property
    def active_comp_name(self) -> str:
        if not self.enabled:
            return "無（純演化）"
        if self.locked_idx is None:
            return "觀察進牌定陣中"
        c = self.comps[self.locked_idx]
        return f"[{c['tier']}] {c['name']}"

    def match_shop(self, shop_names: list) -> list:
        hits = [0.0] * 5
        if not self.enabled:
            return hits

        cleaned = [_clean_kw(s) for s in shop_names]
        signature = tuple(cleaned)
        new_shop = bool(any(cleaned)) and signature != self.last_shop_signature
        if new_shop:
            self.ocr_reads += 1
            self.last_shop_signature = signature

        if self.locked_idx is None:
            if new_shop:
                for idx, comp in enumerate(self.comps):
                    self.comp_scores[idx] += sum(txt in comp["core"] for txt in cleaned if txt)

            best_overall = int(np.argmax(self.comp_scores))
            if self.comp_scores[best_overall] >= 2 or (self.ocr_reads >= 12 and self.comp_scores[best_overall] >= 1):
                self.locked_idx = best_overall
                c = self.comps[best_overall]
                print(f"[META] 已依自然進牌鎖定單一陣容：[{c['tier']}] {c['name']}（目標牌 {len(c['keywords'])} 隻）")
                target_idx = best_overall
            else:
                target_idx = None
        else:
            target_idx = self.locked_idx

        if target_idx is not None:
            kws = self.comps[target_idx]["keywords"]
            for i, txt in enumerate(cleaned[:5]):
                if txt and txt in kws:
                    hits[i] = 1.0

        hit_ratio = sum(hits) / 5.0
        self.recent_hit_ratios.append(hit_ratio)
        if (
            not self.high_rate_warned
            and len(self.recent_hit_ratios) >= 20
            and (sum(self.recent_hit_ratios) / len(self.recent_hit_ratios)) > 0.65
        ):
            avg = sum(self.recent_hit_ratios) / len(self.recent_hit_ratios)
            print(f"[防汙染警告] 近 20 次商店平均亮燈率達 {avg:.0%}，關鍵字可能過寬或 OCR 誤抓，請檢查 choko_meta.json")
            self.high_rate_warned = True

        return hits


# =========================
# 2. 果蠅神經網路（24 PN -> 512 KC 稀疏編碼 -> 15 MBON）
# =========================
class DrosophilaBrain:
    def __init__(self, n_pn=24, n_kc=512, n_mbon=15, k_active=48, device="cpu"):
        self.n_pn = n_pn
        self.n_kc = n_kc
        self.n_mbon = n_mbon
        self.k_active = k_active
        self.device = torch.device(device)

        # 稀疏投影矩陣：每顆 KC 隨機連接約 6 顆 PN（仿真實果蠅蕈狀體）
        projection = np.zeros((n_kc, n_pn), dtype=np.float32)
        for i in range(n_kc):
            idx = np.random.choice(n_pn, size=6, replace=False)
            projection[i, idx] = np.random.uniform(0.35, 1.0, size=6)
        self.W_pn_kc = torch.as_tensor(projection, device=self.device)

        # 可塑性輸出權重（KC -> MBON，接受多巴胺獎懲調控）
        self.W_kc_mbon = torch.randn((n_mbon, n_kc), device=self.device) * 0.08
        self.eligibility = torch.zeros_like(self.W_kc_mbon)
        self.steps = 0
        self.fitness = 0.0    # 客觀演化適應度（存活 + 結算名次），不吃攻略刷分
        self.guide_hits = 0   # 僅統計紀錄用

    def forward(self, pn: np.ndarray, valid_mask: np.ndarray, coach_bias: np.ndarray, eps: float = 0.12, *, record=True):
        pn = torch.as_tensor(pn, dtype=torch.float32, device=self.device)
        valid_mask = torch.as_tensor(valid_mask, dtype=torch.float32, device=self.device) > 0.5
        coach_bias = torch.as_tensor(coach_bias, dtype=torch.float32, device=self.device)
        kc_raw = torch.relu(self.W_pn_kc @ pn)

        kc = torch.zeros_like(kc_raw)
        top_values, top_idx = torch.topk(kc_raw, self.k_active)
        kc[top_idx] = top_values
        kc = kc / (torch.linalg.vector_norm(kc) + 1e-6)

        # 教練偏置隨步數指數遞減，避免永遠依賴攻略
        coach_weight = max(0.0, 0.65 * math.exp(-self.steps / 180.0))
        logits = (self.W_kc_mbon @ kc) + coach_weight * coach_bias
        logits = logits.masked_fill(~valid_mask, -1e4)

        if not valid_mask.any():
            action_id = ACT_IDX["WAIT"]
        elif random.random() < eps:
            valid_indices = torch.nonzero(valid_mask).flatten()
            action_id = int(valid_indices[torch.randint(len(valid_indices), (1,), device=self.device)].item())
        else:
            probs = torch.softmax((logits * 2.5).masked_fill(~valid_mask, -torch.inf), dim=0)
            action_id = int(torch.multinomial(probs, 1).item())

        if record:
            self.eligibility *= 0.72
            self.eligibility[action_id] += kc
            self.steps += 1

        pn_vis = pn[:8].clamp(0.05, 1.0)
        kc_groups = (kc.reshape(8, -1).amax(dim=1) * 3.2).clamp(0.05, 1.0)
        mbon_norm = ((logits - logits.min()) / (logits.max() - logits.min() + 1e-6)).clamp(0.05, 1.0)
        neural_24 = torch.cat([pn_vis, kc_groups, mbon_norm[:8]]).cpu().tolist()
        return action_id, neural_24

    def learn(self, reward: float, lr: float = 0.045):
        self.W_kc_mbon += lr * float(np.clip(reward, -2.0, 2.0)) * self.eligibility
        self.W_kc_mbon.clamp_(-2.5, 2.5)

    def add_fitness(self, val: float):
        self.fitness += float(val)

    def save(self, path: Path):
        np.savez(
            path,
            W_pn_kc=self.W_pn_kc.cpu().numpy(),
            W_kc_mbon=self.W_kc_mbon.cpu().numpy(),
            steps=self.steps,
            fitness=self.fitness,
            guide_hits=self.guide_hits,
        )

    def load(self, path: Path):
        data = np.load(path)
        if data["W_pn_kc"].shape != (self.n_kc, self.n_pn) or data["W_kc_mbon"].shape != (self.n_mbon, self.n_kc):
            raise ValueError("果蠅權重與 v3 神經網路維度不符")
        self.W_pn_kc = torch.as_tensor(data["W_pn_kc"], dtype=torch.float32, device=self.device)
        self.W_kc_mbon = torch.as_tensor(data["W_kc_mbon"], dtype=torch.float32, device=self.device)
        self.steps = int(data["steps"])
        self.fitness = float(data["fitness"])
        self.guide_hits = int(data["guide_hits"]) if "guide_hits" in data else 0


# =========================
# 3. 四隻果蠅族群世代演化管理器（支援資料夾與版本隔離）
# =========================
class FlyPopulationManager:
    def __init__(self, pop_dir: Path, meta_version: str, pop_size=4, device="cpu"):
        self.pop_dir = pop_dir
        self.meta_version = meta_version
        self.pop_size = pop_size
        self.device = device
        self.meta_path = self.pop_dir / "population_meta.json"
        self.gen = 1
        self.current_idx = 0
        self.scores = [0.0] * pop_size
        self.guide_hits = [0] * pop_size
        self.flies = [DrosophilaBrain(device=device) for _ in range(pop_size)]
        self._load_all()

    def _load_all(self):
        if self.meta_path.exists():
            try:
                m = json.loads(self.meta_path.read_text(encoding="utf-8"))
                saved_ver = str(m.get("meta_version", self.meta_version))
                if saved_ver != self.meta_version:
                    print(
                        f"[防汙染警告] 存檔版本（{saved_ver}）與目前攻略版本（{self.meta_version}）不同！"
                        "建議手動備份並清空此資料夾重開世代，避免新舊版本分數混算。"
                    )
                self.gen = int(m.get("gen", 1))
                self.current_idx = int(m.get("current_idx", 0)) % self.pop_size
                self.scores = list(m.get("scores", [0.0] * self.pop_size))
                self.guide_hits = list(m.get("guide_hits", [0] * self.pop_size))
            except Exception:
                pass
        for i in range(self.pop_size):
            p = self.pop_dir / f"v3_fly_{i + 1}.npz"
            if p.exists():
                try:
                    self.flies[i].load(p)
                except Exception:
                    pass

    def save_all(self):
        self.pop_dir.mkdir(parents=True, exist_ok=True)
        for i, fly in enumerate(self.flies):
            fly.save(self.pop_dir / f"v3_fly_{i + 1}.npz")
        meta = {
            "meta_version": self.meta_version,
            "gen": self.gen,
            "current_idx": self.current_idx,
            "scores": self.scores,
            "guide_hits": self.guide_hits,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @property
    def active_fly(self) -> DrosophilaBrain:
        return self.flies[self.current_idx]

    def finish_episode_and_rotate(self):
        fly = self.active_fly
        self.scores[self.current_idx] = round(fly.fitness, 2)
        self.guide_hits[self.current_idx] = int(fly.guide_hits)
        print(
            f"[演化] 第 {self.gen} 代 Fly #{self.current_idx + 1} 結算 | "
            f"客觀適應度：{self.scores[self.current_idx]:.2f} | 攻略命中：{fly.guide_hits} 次"
        )
        fly.eligibility[:] = 0.0
        self.current_idx += 1

        if self.current_idx >= self.pop_size:
            self._evolve_next_generation()
            self.current_idx = 0

        self.save_all()
        print(f"[演化] 切換至第 {self.gen} 代 Fly #{self.current_idx + 1}")

    def _evolve_next_generation(self):
        order = np.argsort(self.scores)[::-1]
        e1, e2 = self.flies[order[0]], self.flies[order[1]]
        print(
            f"=== 第 {self.gen} 代完成！菁英：Fly #{order[0] + 1} ({self.scores[order[0]]:.2f})、"
            f"Fly #{order[1] + 1} ({self.scores[order[1]]:.2f}) ==="
        )

        new_flies = []
        for elite in (e1, e2):
            clone = DrosophilaBrain(device=self.device)
            clone.W_pn_kc = elite.W_pn_kc.clone()
            clone.W_kc_mbon = elite.W_kc_mbon.clone()
            clone.steps = elite.steps
            new_flies.append(clone)

        for _ in range(self.pop_size - 2):
            child = DrosophilaBrain(device=self.device)
            mask = torch.rand_like(e1.W_kc_mbon) > 0.5
            child.W_pn_kc = e1.W_pn_kc.clone()
            child.W_kc_mbon = torch.where(mask, e1.W_kc_mbon, e2.W_kc_mbon)
            child.W_kc_mbon += torch.randn_like(child.W_kc_mbon) * 0.06
            child.steps = (e1.steps + e2.steps) // 2
            new_flies.append(child)

        self.flies = new_flies
        self.gen += 1
        self.scores = [0.0] * self.pop_size
        self.guide_hits = [0] * self.pop_size


# =========================
# 4. 畫面感知（YOLO + 商店 OCR）與動作執行
# =========================
def push_flylock(action_code: str, action_label: str, neural_24: list, hp, gold, gen: int, fly_id: int, *, controlling=False, lobby_buttons=None):
    payload = {
        "action": action_code,
        "action_label": action_label,
        "neural": [round(float(v), 3) for v in neural_24[:24]],
        "hp": int(hp) if hp is not None else None,
        "gold": int(gold) if gold is not None else None,
        "gen": int(gen),
        "fly_id": int(fly_id),
        "controlling": controlling,
        "lobby_buttons": lobby_buttons or {},
    }

    def _send():
        try:
            requests.post(FLYLOCK_URL, json=payload, timeout=1.0)
        except Exception:
            pass

    threading.Thread(target=_send, daemon=True).start()


def parse_shop_and_hud(frame_bgr, ocr_engine, prev_hp, prev_gold):
    h, w = frame_bgr.shape[:2]
    shop_names = [""] * 5

    def crop(x1, y1, x2, y2):
        area = frame_bgr[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        return cv2.resize(area, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 現有 1280×720 原始圖是等比例縮放自 2K；文字位於每格底端。
    for i in range(5):
        left = 0.250 + 0.105 * i
        shop_names[i] = normalize(extract_ocr_text(ocr_engine, crop(left, 0.965, left + 0.078, 0.999)))

    gold_text = extract_ocr_text(ocr_engine, crop(0.493, 0.812, 0.519, 0.851)).strip()
    gold = int(gold_text) if gold_text.isdecimal() and int(gold_text) <= 999 else prev_gold

    # 自身血量徽章會隨排行榜位置改變，但比對手的數字更靠左、字體更大。
    hp_area = crop(0.925, 0.145, 0.954, 0.765)
    hp_candidates = []
    for text, box, score in read_ocr(ocr_engine, hp_area):
        points = box.reshape(-1, 2)
        center_x = points[:, 0].mean()
        height = np.ptp(points[:, 1])
        if text.isdigit() and 0 <= int(text) <= 100 and score >= 0.70 and center_x < hp_area.shape[1] * 0.80 and height >= h * 0.018 * 2:
            hp_candidates.append(int(text))
    hp = hp_candidates[0] if len(hp_candidates) == 1 else prev_hp

    return shop_names, hp, gold


def execute_action(action_code: str, dets: dict, mon_left: int, mon_top: int, scr_w: int, scr_h: int, guard=lambda:True):
    if not guard():
        return False
    def to_xy(nx, ny):
        return mon_left + int(nx * scr_w), mon_top + int(ny * scr_h)

    shop_xs = [0.302, 0.407, 0.512, 0.617, 0.722]
    if action_code.startswith("SHOP_"):
        idx = int(action_code.split("_")[1]) - 1
        return move_and_click(*to_xy(shop_xs[idx], 0.905),guard=guard)
    elif action_code == "D_REROLL":
        return tap_key("d")
    elif action_code == "F_LEVEL":
        return tap_key("f")
    elif action_code == "AUGMENT" and dets["augment_card"]:
        best = max(dets["augment_card"], key=lambda b: b[2])
        return move_and_click(*to_xy(best[0], best[1]),guard=guard)
    elif action_code == "CAROUSEL" and dets["carousel_unit"]:
        best = max(dets["carousel_unit"], key=lambda b: b[2])
        move_and_click(*to_xy(best[0], best[1]), right=True)
    elif action_code == "LOOT_ORB" and dets["loot_orb"]:
        best = max(dets["loot_orb"], key=lambda b: b[2])
        move_and_click(*to_xy(best[0], best[1]), right=True)
    elif action_code == "POSITION" and dets["my_unit"]:
        unit = random.choice(dets["my_unit"])
        tx = random.uniform(0.32, 0.66)
        ty = random.uniform(0.48, 0.68)
        drag_unit(*to_xy(unit[0], unit[1]), *to_xy(tx, ty))
    elif action_code == "SCOUT":
        tap_key(random.choice(["1", "3"]))
        time.sleep(0.45)
        tap_key("space")
    elif action_code == "BENCH":
        user32.SetCursorPos(*to_xy(random.uniform(0.24, 0.68), 0.755))
        time.sleep(0.05)
        tap_key("w")
    elif action_code == "SELL":
        user32.SetCursorPos(*to_xy(0.68, 0.755))
        time.sleep(0.05)
        tap_key("e")


def streak_value(frame,engine):
    h,w = frame.shape[:2]
    icon = frame[int(.81*h):int(.848*h),int(.532*w):int(.554*w)]
    hsv = cv2.cvtColor(icon,cv2.COLOR_BGR2HSV)
    win = cv2.countNonZero(cv2.inRange(hsv,(0,120,130),(22,255,255)))
    loss = cv2.countNonZero(cv2.inRange(hsv,(90,105,120),(119,255,255)))
    if max(win,loss)<icon.shape[0]*icon.shape[1]*.04:
        return 0
    digits = frame[int(.81*h):int(.845*h),int(.555*w):int(.578*w)]
    raw = extract_ocr_text(engine,cv2.resize(digits,None,fx=2,fy=2)).strip()
    return int(raw)*(1 if win>loss else -1) if raw.isdecimal() and int(raw)<=30 else 0


def match_choices(valid, coach, stage, used, gold, hp, shop_names, dets, streak=0):
    """單場接管只開放可辨識的操作，每回合限制花費與重試。"""
    choices = np.zeros_like(valid)
    choices[ACT_IDX["WAIT"]] = 1
    for kind, action, limit in (("augment_card", "AUGMENT", 2),):
        targets = [b for b in dets[kind] if b[2] >= .6 and .16 < b[0] < .84 and .12 < b[1] < .74]
        if not targets or used.count(action) >= limit:
            continue
        if action == "AUGMENT" and len(targets) < 2:
            continue
        dets[kind] = targets
        choices[ACT_IDX[action]] = 1
        return choices
    if gold is None or not any(shop_names) or dets["augment_card"] or dets["carousel_unit"]:
        return choices
    reserve = bank_reserve(stage,gold,hp,streak)
    if gold > reserve and sum(code.startswith("SHOP_") for code in used) < 2:
        for i, name in enumerate(shop_names):
            if name and ACTIONS[i][0] not in used:
                choices[i] = valid[i]
                coach[i] += .6
    if gold >= reserve + 4 and used.count("F_LEVEL") < (5 if gold >= 70 else 2 if gold >= 50 else 1):
        choices[ACT_IDX["F_LEVEL"]] = 1
    if gold>=reserve+2 and (gold >= 52 or (hp is not None and hp < 30 and gold >= 4)) and "D_REROLL" not in used:
        choices[ACT_IDX["D_REROLL"]] = 1
    return choices


def main():
    parser = argparse.ArgumentParser(description="TFT 果蠅代理 v3")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observe-only", action="store_true", help="鎖定觀察模式，停用 F6、F7、F8")
    mode.add_argument("--test-match", type=int, metavar="HWND", help="限指定前景 TFT 對局，測一次買棋與升級後鎖定觀察")
    mode.add_argument("--play-match", type=int, metavar="HWND", help="限本場獨立版 TFT，離開前景停止，不續排")
    parser.add_argument("--recycle-test",action="store_true",help="一般連戰測試一次裝備回收，保留局部驗證圖")
    parser.add_argument("--equipped-only",action="store_true",help="測試只用已持有組件的候補，不另放測試組件")
    mode.add_argument("--normal-session", type=int, metavar="HWND", help="獨立版 TFT 一般對戰，自動續排")
    parser.add_argument("--resume-stage",help="重啟一般連戰時，僅接回已確認的同一回合或下一回合")
    parser.add_argument("--wait-opening", action="store_true", help="僅等待手動進入第一階段，限一場")
    parser.add_argument("--image", type=Path, help="離線單張截圖測試（不操作、不學習）")
    parser.add_argument("--baseline", action="store_true", help="忽略攻略，使用純基準族群")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    recycle = None
    if args.equipped_only and not args.recycle_test:
        parser.error("--equipped-only 需搭配 --recycle-test")
    if args.recycle_test:
        if not args.normal_session:
            parser.error("--recycle-test 只支援一般連戰")
        from tft_recycle import RecycleTrial
        recycle = RecycleTrial(BASE_DIR/"recycle_proof"/time.strftime("%Y%m%d-%H%M%S"))
        recycle.equipped_only=args.equipped_only
    if args.wait_opening and not args.play_match:
        parser.error("--wait-opening 需搭配 --play-match")
    session = NormalSession() if args.normal_session is not None else None
    if args.resume_stage and (not session or not re.fullmatch(r"[1-9]-[1-7]",args.resume_stage)):
        parser.error("--resume-stage 需搭配 --normal-session 並指定一般場回合")
    if session:
        args.play_match = args.normal_session
    if args.test_match is not None:
        if args.test_match <= 0 or args.image:
            parser.error("請指定有效的對局視窗")
    if args.play_match is not None and (args.play_match <= 0 or args.image):
        parser.error("請指定有效的對局視窗")
    if args.play_match or args.test_match:
        # 只允許一個單場代理擁有此視窗，控制代碼由系統於程序結束時釋放。
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        mutex = kernel.CreateMutexW
        mutex.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        mutex.restype = wintypes.HANDLE
        match_handle = mutex(None, False, f"Local\\TFTFlyMatch_{args.play_match or args.test_match}")
        if not match_handle or ctypes.get_last_error() == 183:
            parser.error("無法取得獨佔權，請確認沒有另一個單場代理正在執行")
    locked = args.observe_only or args.test_match is not None or args.play_match is not None
    if not BEST_PT.exists():
        raise FileNotFoundError(f"找不到 {BEST_PT}，請先確認訓練已完成")

    device = resolve_device(args.device)
    yolo = YOLO(str(BEST_PT))
    ocr_engine = load_ocr_engine(args.device)
    if ocr_engine is None:
        raise RuntimeError("無法載入 RapidOCR")
    meta_guard = ChokoMetaGuard(None if args.baseline else META_FILE)
    pop = FlyPopulationManager(pop_dir=meta_guard.pop_dir, meta_version=meta_guard.meta_version, pop_size=4, device=device)
    queue_mgr = AutoQueueManager()

    if args.image:
        print(f"[運算] YOLO 與果蠅大腦：{device}")
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"無法開啟截圖：{args.image}")
        model_frame = cv2.resize(frame, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
        result = yolo.predict(model_frame, imgsz=640, conf=0.32, device=device, verbose=False)[0]
        names, hp, gold = parse_shop_and_hud(frame, ocr_engine, None, None)
        print(f"[離線測試] YOLO：{[result.names[int(box.cls[0])] for box in result.boxes]}")
        print(f"[離線測試] 商店：{names} | HP：{hp} | 金幣：{gold}")
        pn = np.zeros(24, dtype=np.float32)
        pn[5] = min(1.0, (gold or 0) / 50.0)
        pn[6] = (hp or 0) / 100.0
        valid = np.zeros(15, dtype=np.float32)
        valid[ACT_IDX["WAIT"]] = 1.0
        _, neural = pop.active_fly.forward(pn, valid, np.zeros(15), record=False)
        push_flylock("WAIT", "IDLE", neural, hp, gold, pop.gen, pop.current_idx + 1)
        time.sleep(0.5)
        return

    print("==========================================")
    print("  TFT 果蠅神經網路代理 v3 (YOLO + FLYLOCK + 續排 + 防汙染)")
    print(f"  模型：{BEST_PT.name} | 裝置：{device}")
    print(f"  族群資料夾：{meta_guard.pop_dir.name}/ | 第 {pop.gen} 代 Fly #{pop.current_idx + 1}")
    print("  快捷鍵：")
    if session:
        print("    [一般連戰] 只配對一般對戰，切出暫停，F6 停止接管，F9 結束")
    elif args.play_match:
        print("    [單場] 僅目前對局，F6 停止接管，F9 結束，不續排不學習")
    elif args.test_match:
        print("    [單場測試] 最多各買一張棋與一次經驗，不續排不學習。F9 結束。")
    elif args.observe_only:
        print("    [觀察鎖定] F6、F7、F8 已停用")
    else:
        print("    [F6] 切換 AI 接管滑鼠鍵盤（預設：僅觀察，不記分不操作）")
        print("    [F7] 結算目前這隻果蠅並切換／演化下一隻")
        print("    [F8] 切換自動開下一把（需同時開啟 F6 才會實際點擊）")
    print("    [F9] 安全存檔並結束程式")
    print("==========================================")

    control_enabled = False
    auto_queue_enabled = False
    key_state = {}
    hp, gold = None, None
    last_shop_hits = [0.0] * 5
    shop_names = [""] * 5
    step_count = 0
    episode_steps = 0
    dirty = False
    incomplete_episode = bool(pop.active_fly.fitness or pop.active_fly.guide_hits)
    pending_guide_buy = None
    trial = ["SHOP", "F_LEVEL"] if args.test_match else []
    deadline = time.monotonic() + 60
    previous_stage = None
    resumed_stage = None
    carousel_heading = None
    last_carousel = 0.
    playing = bool(args.play_match)
    used = []
    last_hud = time.monotonic()
    stop_at = float('inf') if session else last_hud + 3600
    started = threading.Event()
    stopped = threading.Event()
    interrupted = threading.Event()
    lost_at = 0.
    quit_requested = threading.Event()

    def watch_session():
        nonlocal lost_at
        # 前景暫失時中斷本幀；F6/F9 或超過三秒時不再恢復。
        while not quit_requested.wait(.04):
            if user32.GetAsyncKeyState(VK_F9) & 0x8000:
                stopped.set()
                quit_requested.set()
            if user32.GetAsyncKeyState(VK_F6) & 0x8000:
                print("[單場] F6 停止")
                stopped.set()
                return
            if started.is_set() and user32.GetForegroundWindow() != args.play_match:
                if not interrupted.is_set():
                    lost_at = time.monotonic()
                    interrupted.set()
                    print("[單場] TFT 已離開前景，暫停操作")
                if not session and time.monotonic()-lost_at > 3:
                    stopped.set()
                    return

    if playing:
        from tft_board import canonical, correct_teams, BoardPlan, get_level, roster, preparation, has_space, find_anvil, anvil_choice
        from tft_orbs import OrbDetector, crossing, coins
        board_plan = BoardPlan(args.play_match)
        print(f"[配裝] 本版可用模型資料共 {len(board_plan.guide.cards)} 位棋子")
        orbs = OrbDetector() if (BASE_DIR / "orb_model.npz").exists() else None
        orb_tries = {}
        anvil_pending = False
        opening_hits = 0
        if args.wait_opening:
            print("[單場] 等待手動進入新對局，不操作大廳")
        threading.Thread(target=watch_session, daemon=True).start()

    with mss.MSS() as sct:
        mon = select_monitor(sct)
        mon_left, mon_top = mon["left"], mon["top"]
        scr_w, scr_h = mon["width"], mon["height"]

        while True:
            t0 = time.time()

            # 快捷鍵偵測
            if quit_requested.is_set() or key_pressed_once(VK_F9, key_state):
                if dirty:
                    pop.save_all()
                print("\n[系統] 安全結束。")
                break
            if not locked and key_pressed_once(VK_F6, key_state):
                control_enabled = not control_enabled and ocr_engine is not None
                if control_enabled and incomplete_episode:
                    pop.active_fly.fitness = 0.0
                    pop.active_fly.guide_hits = 0
                    meta_guard.reset_match()
                    incomplete_episode = False
                if not control_enabled:
                    print("[控制] 已停止新的學習與輸入。")
                    pending_guide_buy = None
                print(f"\n[控制] AI 滑鼠鍵盤接管：{'>>> 開啟 (LIVE) <<<' if control_enabled else '暫停 (僅觀察)'}")
            if not locked and key_pressed_once(VK_F8, key_state):
                auto_queue_enabled = not auto_queue_enabled
                print(f"\n[續排] 自動開下一把：{'>>> 開啟 <<<' if auto_queue_enabled else '關閉'}")
            if control_enabled and episode_steps and key_pressed_once(VK_F7, key_state):
                pop.finish_episode_and_rotate()
                meta_guard.reset_match()
                pending_guide_buy = None
                episode_steps = 0
                dirty = False
                hp, gold = None, None
                last_shop_hits = [0.0] * 5

            # 1. 截圖與 YOLO 偵測
            stage = None
            mon_left, mon_top = mon["left"], mon["top"]
            scr_w, scr_h = mon["width"], mon["height"]
            if locked:
                hwnd = user32.GetForegroundWindow()
                window_kind = tft_window_foreground(mon, hwnd)
                if session:
                    if stopped.is_set() or not playing or not user32.IsWindow(args.play_match):
                        print("[一般連戰] 已停止")
                        break
                    if hwnd!=args.play_match or window_kind!="tft":
                        session.last = None
                        push_flylock("WAIT","切出暫停，等待 TFT",[0.0]*24,None,None,pop.gen,pop.current_idx+1)
                        time.sleep(.5)
                        continue
                    if interrupted.is_set():
                        interrupted.clear()
                        session.last = None
                        time.sleep(.25)
                        continue
                if playing and args.wait_opening and not started.is_set():
                    if stopped.is_set() or time.monotonic() - last_hud > 600:
                        playing = False
                        print("[觀察鎖定] 取消等待新對局")
                    else:
                        bounds = client_bounds(hwnd) if hwnd == args.play_match and window_kind=="tft" else None
                        opening = None
                        if bounds and bounds["width"]>0 and bounds["height"]>0:
                            snapshot = cv2.cvtColor(np.array(sct.grab(bounds)), cv2.COLOR_BGRA2BGR)
                            if client_bounds(hwnd)==bounds:
                                opening = match_stage(snapshot,ocr_engine)
                        opening_hits = opening_hits+1 if opening and opening.startswith("1-") else 0
                        if opening_hits < 2:
                            push_flylock("WAIT","等待手動進入新對局",[0.0]*24,None,None,pop.gen,pop.current_idx+1)
                            time.sleep(.75)
                            continue
                        last_hud = time.monotonic()
                        print(f"[單場] 連續確認新對局 {opening}")
                if playing and not started.is_set() and not stopped.is_set():
                    if hwnd == args.play_match and window_kind == "tft":
                        started.set()
                        print("[單場] 已連接指定 TFT 視窗，等待回合辨識")
                    elif time.monotonic() < last_hud + 60:
                        push_flylock("WAIT", "等待本場 TFT 回到前景", [0.0] * 24, None, None, pop.gen, pop.current_idx + 1)
                        time.sleep(.4)
                        continue
                if playing and not session and interrupted.is_set() and not stopped.is_set():
                    if time.monotonic()-lost_at>3 or not previous_stage:
                        stopped.set()
                    elif hwnd!=args.play_match or window_kind!="tft":
                        time.sleep(.08)
                        continue
                    else:
                        resumed = observe_client(sct,hwnd,ocr_engine)
                        if resumed and resumed[0]==previous_stage and client_bounds(hwnd)==resumed[2] and time.monotonic()-lost_at<=3:
                            interrupted.clear()
                            print(f"[單場] 已重新確認相同回合 {previous_stage}")
                            continue
                        stopped.set()
                if playing and (hwnd != args.play_match or window_kind != "tft"
                                or stopped.is_set()
                                or key_pressed_once(VK_F6, key_state)
                                or (not session and time.monotonic() > min(stop_at, last_hud + 80))):
                    playing = False
                    print("[觀察鎖定] 停止本場接管")
                if trial and (hwnd != args.test_match or window_kind != "tft" or time.monotonic() >= deadline):
                    trial.clear()
                    print("[觀察鎖定] 視窗變更或測試逾時")
                if window_kind is None:
                    push_flylock("WAIT", "等待遊戲視窗", [0.0] * 24, None, None, pop.gen, pop.current_idx + 1)
                    time.sleep(1)
                    continue
                if window_kind == "tft":
                    bounds = client_bounds(hwnd)
                    observation = observe_client(sct, hwnd, ocr_engine)
                    if observation is None:
                        if not session:
                            playing = False
                        trial.clear()
                        time.sleep(.25)
                        continue
                    stage, frame, region = observation
                    if not stage:
                        page, buttons = frame, region
                        if session:
                            def menu_safe():
                                return (playing and not stopped.is_set() and not interrupted.is_set()
                                        and bounds and bounds==client_bounds(hwnd) and tft_window_foreground(mon,hwnd)=="tft")
                            action = session.arm(page,buttons,bounds,time.monotonic()) if menu_safe() else None
                            if action:
                                label,x,y = action
                                if move_and_click(bounds["left"]+x,bounds["top"]+y,guard=menu_safe):
                                    session.sent(label,time.monotonic())
                                    print(f"[一般連戰] {page} 已送出 {label} ({x},{y})")
                                else:
                                    session.until = time.monotonic()+10
                            push_flylock("WAIT",page,[0.0]*24,None,None,pop.gen,pop.current_idx+1,
                                         controlling=playing,lobby_buttons=buttons)
                            time.sleep(.28 if buttons else .52)
                            continue
                        if page != "未辨識":
                            if playing:
                                print(f"[觀察鎖定] 已離開對局：{page}")
                            playing = False
                            trial.clear()
                            meta_guard.reset_match()
                            hp, gold = None, None
                            previous_stage = None
                        push_flylock("WAIT", page, [0.0] * 24, None, None, pop.gen, pop.current_idx + 1,
                                     lobby_buttons=buttons)
                        time.sleep(1.5)
                        continue
                    mon_left, mon_top = region["left"], region["top"]
                    scr_w, scr_h = region["width"], region["height"]
                    if session:
                        if args.resume_stage:
                            a,b = map(int,args.resume_stage.split("-"))
                            next_stage = f"{a}-{b+1}" if b<7 else f"{a+1}-1"
                            if stage not in (args.resume_stage,next_stage) or time.monotonic()-last_hud>60:
                                print(f"[一般連戰] 回合不符，停止接回 {stage}")
                                break
                            if client_bounds(hwnd)!=region or match_stage(cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR),ocr_engine)!=stage:
                                continue
                            session.state,session.games = "match",1
                            resumed_stage = args.resume_stage
                            args.resume_stage = None
                            print(f"[一般連戰] 已接回先前一般場 {stage}")
                        status = session.stage(stage)
                        if not status:
                            time.sleep(.4)
                            continue
                        if status=="new":
                            if recycle and recycle.state not in ("stop","done"):
                                if recycle.state=="search" and not recycle.equipped_only:
                                    recycle=RecycleTrial(recycle.path)
                                else:
                                    recycle.state="stop"
                            resumed_stage = None
                            previous_stage = hp = gold = None
                            used.clear()
                            board_plan = BoardPlan(hwnd)
                            meta_guard.reset_match()
                            anvil_pending = False
                            print(f"[一般連戰] 第 {session.games} 場開始，回合 {stage}")
                    if previous_stage and stage < previous_stage:
                        if session:
                            time.sleep(.2)
                            continue
                        trial.clear()
                        playing = False
                    if stage != previous_stage:
                        used.clear()
                        carousel_heading = None
                        if playing:
                            orb_tries.clear()
                    if resumed_stage and resumed_stage!=stage:
                        resumed_stage = None
                    last_hud = time.monotonic()
                    previous_stage = stage
                    shop_open = shop_visible(frame, ocr_engine)
                    if (playing and stage!=resumed_stage and stage[0] != "1" and stage.endswith("-4")
                            and not shop_open and not anvil_pending and carousel_visible(frame)):
                        # 轉盤一直旋轉，不能沿用商店與金幣的靜態畫面比對。
                        def carousel_sample():
                            if stopped.is_set() or interrupted.is_set() or client_bounds(hwnd) != region:
                                return [],0.
                            stamp = time.monotonic()
                            raw_frame = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                            if not carousel_visible(raw_frame):
                                return [],stamp
                            small = cv2.resize(raw_frame,(YOLO_INPUT_SIZE,YOLO_INPUT_SIZE),interpolation=cv2.INTER_AREA)
                            result = yolo.predict(small,imgsz=640,conf=.32,device=device,verbose=False)[0]
                            return ring_units(result, YOLO_INPUT_SIZE), stamp

                        before, first = carousel_sample()
                        if before:
                            time.sleep(max(0.,first+.16-time.monotonic()))
                        now, second = carousel_sample() if before else ([],first)
                        if second-last_carousel>2.5:
                            carousel_heading = None
                        pick = intercept(before,now,second-first,carousel_heading)
                        player = tactician(frame)
                        if on_ring(player) and "RELEASED" not in used:
                            used.append("RELEASED")
                            print(f"[選秀] {stage} 已離開出生區")
                        if ("RELEASED" in used and "PICK_DONE" not in used and
                                "CAROUSEL" in used and contact(player,before)):
                            used.append("PICK_DONE")
                            print(f"[選秀] {stage} 已接近棋子，停止追選")
                        if "RELEASED" in used and "PICK_DONE" not in used and "CAROUSEL" in used and carousel_heading is not None and now:
                            from tft_carousel import angle,delta
                            if min(abs(delta(angle(u),carousel_heading)) for u in now)>.56:
                                used.append("PICK_DONE")
                                print("[選秀] 目標消失，停止追選")
                        label = "選秀追蹤"
                        released = "RELEASED" in used
                        if (pick and second-last_carousel>=(.42 if released else 1.65)
                                and "PICK_DONE" not in used
                                and time.monotonic()-second<.55 and time.monotonic()-last_hud<4
                                and not stopped.is_set() and client_bounds(hwnd)==region):
                            target,carousel_heading = pick
                            px,py = int(target[0]*scr_w),int(target[1]*scr_h)
                            last_frame = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                            if (carousel_visible(last_frame) and not stopped.is_set() and not interrupted.is_set() and
                                    client_bounds(hwnd)==region and tft_window_foreground(mon,hwnd)=="tft"):
                                if not move_and_click(mon_left+px,mon_top+py,right=True,
                                                      guard=lambda: not interrupted.is_set() and not stopped.is_set() and client_bounds(hwnd)==region):
                                    continue
                                last_carousel = time.monotonic()
                                used.append("CAROUSEL" if released else "APPROACH")
                                label = "選秀移動"
                                print(f"[選秀] {stage} 執行=CAROUSEL 右鍵=({px},{py}) 信心={target[2]:.2f} 已解鎖={released} 第{used.count('CAROUSEL' if released else 'APPROACH')}次")
                        if label == "選秀追蹤":
                            print(f"[選秀] {stage} 追蹤候選={len(before)}/{len(now)} 間隔={second-first:.2f}s")
                        push_flylock("CAROUSEL" if label=="選秀移動" else "WAIT",stage+" "+label,
                                     [0.0]*24,hp,None,pop.gen,pop.current_idx+1,controlling=not stopped.is_set())
                        time.sleep(.15)
                        continue
                    if (playing and not shop_open and not anvil_pending and "AUGMENT" in used
                            and "BONUS_CHOICE" not in used and anvil_choice(frame,ocr_engine,board_plan.guide)):
                        used.append("BONUS_CHOICE")
                        print("[海克斯] 辨識到追加的裝備選擇")
                        anvil_pending = True
                    if playing and anvil_pending:
                        if not shop_open:
                            selected = anvil_choice(frame,ocr_engine,board_plan.guide) if anvil_pending is True else None
                            if selected and client_bounds(hwnd)==region and not stopped.is_set():
                                (name,x,y),cards = selected
                                fresh = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                                if (anvil_choice(fresh,ocr_engine,board_plan.guide)==selected and client_bounds(hwnd)==region
                                        and not stopped.is_set() and not interrupted.is_set() and time.monotonic()-last_hud<6):
                                    move_and_click(mon_left+x,mon_top+y)
                                    anvil_pending = "clicked"
                                    print(f"[鐵砧] 候選={cards} 已選={name}")
                                    time.sleep(.65)
                                    continue
                            push_flylock("WAIT", "鐵砧：等待選擇裝備", [0.0]*24, hp,gold,pop.gen,pop.current_idx+1)
                            time.sleep(.5)
                            continue
                        print(f"[鐵砧] 商店已恢復，發出選擇={anvil_pending=='clicked'}")
                        anvil_pending = False
                    if playing and not stopped.is_set() and (shop_open or stage=="1-2"):
                        original = frame
                        frame = canonical(original)
                        def screen(x,y):
                            return mon_left+round(x*scr_w/1920),mon_top+round(y*scr_h/1057)
                        def safe():
                            return (not stopped.is_set() and not interrupted.is_set() and client_bounds(hwnd) == region and
                                    time.monotonic() < min(stop_at, last_hud + 8))

                        def current():
                            return canonical(cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR))

                        def near(p, q):
                            return abs(p[0]-q[0]) < .026 and abs(p[1]-q[1]) < .046

                        def indicate(code, label):
                            push_flylock(code, stage+" "+label, [0.0]*24, hp, gold,
                                         pop.gen, pop.current_idx+1, controlling=True)

                        board, bench = roster(frame)
                        home = board_plan.observe(frame,stage)

                        def inspect_slot(x,y,field=False,verify_only=False):
                            if not safe():
                                return
                            before = current()
                            if not preparation(before) or (not verify_only and (x,y-48) not in roster(before)[0 if field else 1]):
                                return
                            offset=14 if field or y-48<675 else 0
                            if not move_and_click(*screen(x,y+offset),right=True,guard=safe):
                                return
                            time.sleep(.32)
                            if not safe():
                                return
                            detail = current()
                            name = board_plan.inspect_name(before,detail,ocr_engine)
                            inspect_slot.panel = detail
                            if safe() and preparation(detail):
                                move_and_click(*screen(955,235),guard=safe)
                            location = "場上詳情" if field else "候補詳情"
                            print(f"[{location}] {stage} x={x} 棋名={name} 右欄差異={cv2.absdiff(detail[32:812,1390:],before[32:812,1390:]).mean():.1f}")
                            if name and safe():
                                if verify_only:
                                    return name
                                if field:
                                    board_plan.roles[(x,y-48)] = name
                                else:
                                    board_plan.known[x] = name
                                    if recycle and recycle.state=="search":
                                        from tft_recycle import inspect_component
                                        component=inspect_component(board_plan,detail)
                                        if component:
                                            board_plan.held[name]=component
                                            print(f"[候補裝備] {name} 組件={component[0]}")
                                        else:
                                            board_plan.held.pop(name,None)
                                return name
                        anvil = find_anvil(frame) if shop_open and stage!=resumed_stage and "ANVIL" not in used and not board_plan.collapsed(bench) else None
                        if anvil and safe() and find_anvil(current()) == anvil and safe():
                            ax,ay = anvil
                            indicate("SELL", "開啟鐵砧")
                            user32.SetCursorPos(*screen(ax,ay))
                            time.sleep(.15)
                            cursor = wintypes.POINT()
                            user32.GetCursorPos(ctypes.byref(cursor))
                            if safe() and (cursor.x,cursor.y)==screen(ax,ay):
                                used.append("ANVIL")
                                tap_key("e")
                                print(f"[鐵砧] {stage} 雙重確認 {anvil} 已送出 E")
                                anvil_pending = True
                                time.sleep(1)
                                continue
                        # 1-2 是己方開局野怪回合，當時還沒有商店。其餘回合要求己方備戰。
                        def can_collect(img):
                            return stage=="1-2" or (home and preparation(img) and not board_plan.collapsed(roster(img)[1]))
                        loot = []
                        transferring = board_plan.recovery or (recycle and recycle.state not in ("search","stop","done"))
                        if not transferring and can_collect(frame) and used.count("LOOT_ORB")<7:
                            loot.extend(("金幣",p,coins) for p in coins(frame))
                            if orbs:
                                loot.extend(("晶球",p,orbs.find) for p in orbs.find(frame))
                        moved = False
                        for kind,ball,detect in loot:
                            key = next((p for p in orb_tries if p[2]==kind and near(p,ball)), (*ball[:2],kind))
                            if kind=="晶球" and board_plan.blocked and orb_tries.get(key,0):
                                if "FULL_ORB" not in used:
                                    print(f"[晶球] {stage} 疑似沒有獎勵空位，先處理候補")
                                    used.append("FULL_ORB")
                                continue
                            if orb_tries.get(key,0) >= 2 or not safe():
                                continue
                            fresh = current()
                            if not can_collect(fresh) or not any(near(ball,p) for p in detect(fresh)) or not safe():
                                continue
                            x,y = round(ball[0]*1920), round(ball[1]*1057)
                            route = crossing(fresh,ball) if orb_tries.get(key,0) else ((x,y),)
                            if not route:
                                continue
                            before_gold = read_balance(original,ocr_engine) if kind=="金幣" and shop_open else None
                            indicate("LOOT_ORB", "拾取"+kind)
                            if not safe():
                                break
                            for i,(px,py) in enumerate(route):
                                if i:
                                    time.sleep(.85)
                                if not safe():
                                    break
                                fresh = current()
                                if not can_collect(fresh) or not any(near(ball,p) for p in detect(fresh)) or not safe():
                                    break
                                if not move_and_click(*screen(px,py), right=True,guard=safe): break
                                moved = True
                                print(f"[{kind}] 己方場地 {stage} 路徑點 {(px,py)}")
                            if not moved:
                                break
                            orb_tries[key] = orb_tries.get(key,0)+1
                            print(f"[{kind}] {stage} 嘗試 ({x},{y}) 相似度={ball[2]:.2f}")
                            used.append("LOOT_ORB")
                            time.sleep(1.18)
                            if safe():
                                after = current()
                                missing = not any(near(ball,p) for p in detect(after))
                                if missing and can_collect(after) and match_stage(after, ocr_engine)==stage:
                                    time.sleep(.4)
                                    if not safe():
                                        break
                                    confirm = current()
                                    if can_collect(confirm) and not any(near(ball,p) for p in detect(confirm)):
                                        print(f"[{kind}] {stage} ({x},{y}) 同回合連續兩幀消失")
                                        if kind=="金幣" and safe() and shop_open:
                                            ending = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                                            balance = read_balance(ending,ocr_engine) if match_stage(ending,ocr_engine)==stage else None
                                            gain = before_gold is not None and balance is not None and balance>before_gold
                                            print(f"[金幣] {stage} 餘額 {before_gold}→{balance} 增加確認={gain}")
                                        orb_tries[key] = 2
                            break
                        else:
                            if shop_open and stage!=resumed_stage and home and bench and safe():
                                level = get_level(frame,ocr_engine)
                                if board_plan.recovery and board_plan.recovery.state in ("done","stop"):
                                    board_plan.recovery = None
                                job = board_plan.recovery or recycle
                                if job and job.state not in ("stop","done"):
                                    def ready(recheck=False):
                                        return safe() and (not recheck or (match_stage(current(),ocr_engine)==stage and safe()))
                                    def handoff(src,dst):
                                        indicate("WAIT","裝備轉交")
                                        drag_unit(*screen(*src),*screen(*dst),guard=safe)
                                        time.sleep(.75)
                                    def sell_holder(pos):
                                        x,y=pos
                                        target=screen(x,y+48)
                                        if not safe():
                                            return False
                                        user32.SetCursorPos(*target)
                                        time.sleep(.18)
                                        cursor=wintypes.POINT()
                                        user32.GetCursorPos(ctypes.byref(cursor))
                                        if not safe() or (cursor.x,cursor.y)!=target:
                                            return False
                                        a,b=roster(current())
                                        if not a or len(b)!=len(bench) or not board_plan.same_tile(pos,b) or not safe():
                                            return False
                                        indicate("SELL","回收裝備")
                                        if not safe():
                                            return False
                                        tap_key("e")
                                        time.sleep(1.05)
                                        return True
                                    def tooltip(y,path):
                                        if safe():
                                            user32.SetCursorPos(*screen(32,y))
                                            time.sleep(.58)
                                            if safe():
                                                cv2.imwrite(str(path),current()[max(0,y-214):y+170,0:640])
                                                user32.SetCursorPos(*screen(955,235))
                                                time.sleep(.18)
                                    if job.run(board_plan,stage,frame,used,inspect_slot,current,ready,handoff,sell_holder,tooltip):
                                        continue
                                plan = board_plan.plan(frame, level, used)
                                print(f"[備戰] 等級={level} 已上場={len(board)} 候補={len(bench)} 裝備={list(board_plan.items(frame))} 血條={bench}")
                                if plan and plan[0]=="EQUIP" and recycle and not recycle.equipped_only and recycle.state=="search" and not stage.startswith(("4-","5-","6-","7-")):
                                    plan=None
                                if plan and safe():
                                    fresh = current()
                                    if plan != board_plan.plan(fresh,level,used) or not safe():
                                        continue
                                    code,(x,y),(tx,ty),key = plan
                                    label = {"BENCH":"上棋", "POSITION":"調整站位", "EQUIP":"分配裝備"}[code]
                                    indicate(code if code!="EQUIP" else "WAIT", label)
                                    used.append(code)
                                    drag_unit(*screen(x,y),*screen(tx,ty),guard=safe)
                                    time.sleep(.65)
                                    ok = safe() and board_plan.verify(plan,current())
                                    print(f"[棋盤] {stage} {label} {plan} 變化符合={ok}")
                                    continue
                                if recycle and recycle.state=="search" and "FIELD_INFO" not in used and safe():
                                    unscanned = [p for p in board if p not in board_plan.roles]
                                    if unscanned:
                                        prefer_back = any(k==1 for k,_ in board_plan.components(frame))
                                        x,y = unscanned[-1 if prefer_back else 0]
                                        used.append("FIELD_INFO")
                                        inspect_slot(x,y+48,True)
                                        continue
                                if len(bench)>=(3 if recycle and recycle.state=="search" else 5) and used.count("INSPECT")<2 and safe():
                                    unknown = board_plan.next_inspection(bench,stage)
                                    if unknown:
                                        x,y = unknown
                                        used.append("INSPECT")
                                        inspect_slot(x,y+48)
                                        continue
                        if moved:
                            continue
                        frame = original
            if not stage:
                raw = np.array(sct.grab(mon))
                frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            disp = cv2.resize(frame, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), interpolation=cv2.INTER_AREA)

            res = yolo.predict(disp, imgsz=640, conf=0.32, device=device, verbose=False)[0]
            dets = {
                "augment_card": [], "carousel_unit": [], "enemy_unit": [],
                "item_component": [], "my_unit": [], "loot_orb": [],
            }
            for b in res.boxes:
                name = res.names[int(b.cls[0])]
                if name in dets:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    cx = ((x1 + x2) * 0.5) / YOLO_INPUT_SIZE
                    cy = ((y1 + y2) * 0.5) / YOLO_INPUT_SIZE
                    dets[name].append((cx, cy, float(b.conf[0])))

            if playing and stage:
                correct_teams(canonical(frame),dets)
            # 2. 自動續排與結算偵測
            has_game_objs = sum(len(v) for v in dets.values()) > 0
            foreground = tft_window_foreground(mon)
            if not stage and (foreground == "client" or not has_game_objs or step_count % 3 == 0 or queue_mgr.in_lobby) and ocr_engine is not None:
                in_lobby, ep_ended, bonus, q_msg = queue_mgr.update(
                    frame, ocr_engine, has_game_objs, move_and_click,
                    mon_left, mon_top, scr_w, scr_h, allow_click=control_enabled and auto_queue_enabled and foreground in {"client", "game"},
                )
                if ep_ended:
                    if control_enabled and episode_steps:
                        pop.active_fly.learn(bonus, lr=0.08)
                        pop.active_fly.add_fitness(bonus)
                        print(f"\n[結算] 偵測到對局結束！名次獎勵：{bonus:+.1f}")
                        pop.finish_episode_and_rotate()
                        meta_guard.reset_match()
                        pending_guide_buy = None
                        episode_steps = 0
                        dirty = False
                        hp, gold = None, None
                        last_shop_hits = [0.0] * 5
                    else:
                        print("\n[結算(觀察模式)] 偵測到對局結束，未開啟 F6 不計入演化分數")
                        incomplete_episode = bool(episode_steps)
                        episode_steps = 0
                        pending_guide_buy = None
                if q_msg:
                    print(f"[續排] {q_msg}")
                if locked and foreground == "client":
                    print(f"[觀察] 用戶端按鈕 {queue_mgr.buttons} | 大廳判定 {in_lobby}", flush=True)
                if in_lobby or (locked and foreground == "client"):
                    hp, gold = None, None
                    shop_names = [""] * 5
                    last_shop_hits = [0.0] * 5
                    push_flylock("WAIT", "IDLE", [0.0] * 24, None, None, pop.gen, pop.current_idx + 1,
                                 lobby_buttons=queue_mgr.buttons)
                    step_count += 1
                    time.sleep(1.5)
                    continue

            # 3. 商店與金幣 OCR（每 2 拍更新一次，奇數拍沿用快取避免閃爍）
            previous_hp = hp
            refresh_shop = bool(stage) or step_count % 2 == 0 or pending_guide_buy is not None
            if refresh_shop:
                shop_names, hp, gold = parse_shop_and_hud(frame, ocr_engine, hp, None if stage else gold)
            if stage:
                if shop_open and playing:
                    dets["augment_card"] = []
                    dets["carousel_unit"] = []
                if not shop_open:
                    shop_names, gold = [""] * 5, None
                    if playing and stage.endswith("-4") and dets["carousel_unit"]:
                        print(f"[選秀] {stage} 未通過選秀介面確認，略過移動")
                if playing and shop_open:
                    shop_names = board_plan.shop(shop_names)
                last_shop_hits = meta_guard.match_shop(shop_names)
            acting = control_enabled and foreground == "game" and not queue_mgr.in_lobby and (has_game_objs or any(shop_names))
            if acting:
                queue_mgr.mark_match_started()
                if pending_guide_buy is not None:
                    slot, before_gold = pending_guide_buy
                    if not shop_names[slot] and gold is not None and gold < before_gold and any(shop_names):
                        pop.active_fly.learn(0.08)
                        pop.active_fly.guide_hits += 1
                    pending_guide_buy = None
                if refresh_shop:
                    last_shop_hits = meta_guard.match_shop(shop_names)
            else:
                pending_guide_buy = None

            # 4. 組合 24 維果蠅感官輸入（PN）
            pn = np.zeros(24, dtype=np.float32)
            pn[0:5] = last_shop_hits
            pn[5] = min(1.0, (gold or 0) / 50.0)
            pn[6] = (hp or 0) / 100.0
            pn[7] = 1.0 if control_enabled else 0.25
            pn[8] = min(1.0, len(dets["my_unit"]) / 8.0)
            pn[9] = min(1.0, len(dets["enemy_unit"]) / 8.0)
            pn[10] = min(1.0, len(dets["carousel_unit"]) / 6.0)
            pn[11] = min(1.0, len(dets["item_component"]) / 6.0)
            pn[12] = 1.0 if len(dets["augment_card"]) > 0 else 0.0
            pn[13] = min(1.0, len(dets["loot_orb"]) / 4.0)
            pn[14] = 1.0 if gold is not None and gold >= 50 else 0.0
            pn[15] = 1.0 if gold is not None and gold >= 10 else 0.0
            pn[16:24] = np.clip(np.random.normal(0.15, 0.05, size=8), 0.0, 1.0)

            # 5. 動作合法遮罩與漸退式教練偏置
            valid = np.ones(len(ACTIONS), dtype=np.float32)
            for i, name in enumerate(shop_names):
                if not name or gold is None or gold == 0:
                    valid[i] = 0.0
            if not any(shop_names):
                valid[ACT_IDX["D_REROLL"]] = 0.0
                valid[ACT_IDX["F_LEVEL"]] = 0.0
            if not dets["my_unit"]:
                valid[ACT_IDX["BENCH"]] = 0.0
                valid[ACT_IDX["SELL"]] = 0.0
            coach = np.zeros(len(ACTIONS), dtype=np.float32)

            if not dets["augment_card"]:
                valid[ACT_IDX["AUGMENT"]] = 0.0
            else:
                coach[ACT_IDX["AUGMENT"]] = 3.5

            if not dets["carousel_unit"]:
                valid[ACT_IDX["CAROUSEL"]] = 0.0
            else:
                coach[ACT_IDX["CAROUSEL"]] = 2.8

            if not dets["loot_orb"] or stage:
                valid[ACT_IDX["LOOT_ORB"]] = 0.0
            else:
                coach[ACT_IDX["LOOT_ORB"]] = 2.5

            if not dets["my_unit"]:
                valid[ACT_IDX["POSITION"]] = 0.0

            for i, hit in enumerate(last_shop_hits):
                if hit > 0.5:
                    coach[i] = 1.8
            if gold is not None and gold >= 50:
                coach[ACT_IDX["F_LEVEL"]] += 1.2
                coach[ACT_IDX["D_REROLL"]] += 0.9
            if gold is None or gold < 4:
                valid[ACT_IDX["F_LEVEL"]] = 0.0
            if gold is None or gold < 2:
                valid[ACT_IDX["D_REROLL"]] = 0.0
            if gold is None or gold > 20:
                valid[ACT_IDX["SELL"]] = 0.0

            # 6. 果蠅大腦前向決策
            fly = pop.active_fly
            if playing and stage:
                streak = streak_value(frame,ocr_engine) if shop_open and gold else 0
                valid = match_choices(valid, coach, stage, used, gold, hp, shop_names, dets,streak)
                if meta_guard.locked_idx is not None:
                    board_plan.guide.choose(meta_guard.comps[meta_guard.locked_idx]["name"])
                if valid[ACT_IDX["AUGMENT"]] and board_plan.guide.augments:
                    cards = dets["augment_card"]
                    labels = []
                    for cx,cy,_ in cards:
                        crop = frame[int(max(.08,cy-.21)*scr_h):int(min(.76,cy+.22)*scr_h),
                                     int((cx-.094)*scr_w):int((cx+.094)*scr_w)]
                        words = [normalize(t) for t,_,p in read_ocr(ocr_engine,crop) if p>.78]
                        labels.append(next((word for word in words if board_plan.guide.augment(stage,[word])==0),""))
                    preferred = board_plan.guide.augment(stage,labels)
                    if preferred is not None:
                        dets["augment_card"] = [cards[preferred]]
                        print(f"[海克斯] 攻略匹配 {labels[preferred]}")
                if shop_open:
                    board_plan.targets = set(meta_guard.comps[meta_guard.locked_idx]["keywords"]) if meta_guard.locked_idx is not None else set()
                    savings = bank_reserve(stage,gold,hp,streak)
                    for slot,name in enumerate(shop_names):
                        if (not gold or name not in board_plan.stats or board_plan.stats[name]["cost"]>gold-savings or board_plan.blocked or
                                board_plan.capacity>=9 or (board_plan.capacity>=6 and board_plan.targets and name not in board_plan.targets)):
                            valid[slot] = 0
                        else:
                            coach[slot] += .5*board_plan.priority(name)
                    if any(valid[i] and name in board_plan.targets for i,name in enumerate(shop_names)):
                        for i,name in enumerate(shop_names):
                            if name not in board_plan.targets:
                                valid[i]=0
                    if board_plan.blocked:
                        valid[ACT_IDX["D_REROLL"]]=0
                    if (stage!=resumed_stage and board_plan.capacity>=9 and "SELL" not in used and safe()
                            and (not recycle or recycle.state in ("stop","done","search"))):
                        blocked_orb = bool("FULL_ORB" in used and orbs and orbs.find(canonical(frame)))
                        budget = max(0,(gold or 0)-savings)
                        sale = board_plan.replaceable(canonical(frame),shop_names,budget,blocked_orb)
                        if sale and sale==board_plan.replaceable(current(),shop_names,budget,blocked_orb) and safe():
                            x,y,name = sale
                            if inspect_slot(x,y)!=name or not safe():
                                used.append("SELL")
                                print("[賣出] 本格身分無法重認，取消")
                                continue
                            time.sleep(.15)
                            if not safe() or match_stage(current(),ocr_engine)!=stage or not safe():
                                continue
                            user32.SetCursorPos(*screen(x,y))
                            time.sleep(.16)
                            cursor = wintypes.POINT()
                            user32.GetCursorPos(ctypes.byref(cursor))
                            before_sale = current() if safe() else None
                            if before_sale is not None and (cursor.x,cursor.y)==screen(x,y) and sale==board_plan.replaceable(before_sale,shop_names,budget,blocked_orb) and safe():
                                used.append("SELL")
                                tap_key("e")
                                time.sleep(.5)
                                if safe():
                                    after=current()
                                    board_plan.observe(after)
                                    freed = board_plan.verify_sale(after,x)
                                    if freed:
                                        time.sleep(.35)
                                        freed = safe() and board_plan.verify_sale(current(),x)
                                    print(f"[賣出] {name} 空位確認={freed} 原因={'晶球' if blocked_orb else '目標牌'}")
                                    if freed:
                                        if safe():
                                            from tft_recycle import RecycleTrial
                                            refreshed=current()
                                            changes = board_plan.returned_slots(before_sale,refreshed)
                                            if changes:
                                                board_plan.recovery=RecycleTrial.from_sale(board_plan,inspect_slot.panel,before_sale,refreshed)
                                            print(f"[賣出] 裝備欄新增候選格={changes}")
                                        board_plan.blocked = False
                                        board_plan.known.pop(x,None)
                                        if blocked_orb:
                                            orb_tries.clear()
                                            used[:] = [k for k in used if k not in ("LOOT_ORB","FULL_ORB")]
                                continue
                if shop_open and board_plan.bad_shop>=3:
                    push_flylock("WAIT","商店文字受遮擋，暫停消費",[0.0]*24,hp,gold,pop.gen,pop.current_idx+1)
                    time.sleep(.45)
                    continue
                if resumed_stage==stage:
                    # 無法復原舊程序已執行次數，接回的同一回合不重複花費。
                    valid[:ACT_IDX["AUGMENT"]] = 0
            testing = bool(trial and stage and gold is not None and gold >= (5 if trial[0] == "SHOP" else 4)
                           and sum(bool(s) for s in shop_names) >= 2
                           and not dets["augment_card"] and not dets["carousel_unit"])
            if testing:
                if trial[0] == "SHOP":
                    valid[5:] = 0
                else:
                    valid[:] = 0
                    valid[ACT_IDX["F_LEVEL"]] = 1
            act_id, neural_24 = fly.forward(pn, valid, coach, eps=0.12 if acting else 0.08, record=acting)
            act_code, act_label = ACTIONS[act_id]
            if (testing or playing) and stage and act_code != "WAIT" and hwnd == (args.test_match or args.play_match) and client_bounds(hwnd) == region:
                # 推論期間可能換回合或開啟遮罩，送出前再比較回合、金幣、商店三個區域。
                recent = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                stable = all(cv2.absdiff(frame[y1:y2, x1:x2], recent[y1:y2, x1:x2]).mean() < 2.0
                             for x1, y1, x2, y2 in (
                                 (int(.398*scr_w), 0, int(.46*scr_w), int(.034*scr_h)),
                                 (int(.49*scr_w), int(.81*scr_h), int(.52*scr_w), int(.85*scr_h)),
                                 (int(.25*scr_w), int(.965*scr_h), int(.76*scr_w), scr_h),
                                 (int(.15*scr_w), int(.86*scr_h), int(.206*scr_w), int(.92*scr_h))))
                if not stable and playing and shop_open and act_code!="AUGMENT":
                    # 商店閃光、升等提示動畫可能導致像素變動。再以文字核對。
                    if (match_stage(recent,ocr_engine)==stage and shop_visible(recent,ocr_engine)
                            and read_balance(recent,ocr_engine)==gold):
                        current_names,_,_ = parse_shop_and_hud(recent,ocr_engine,None,None)
                        stable = board_plan.shop(current_names)==shop_names and any(shop_names)
                if playing and act_code=="AUGMENT":
                    stable = False
                    if not shop_open and stage==match_stage(recent,ocr_engine) and not shop_visible(recent,ocr_engine):
                        aug = cv2.resize(recent,(512,512),interpolation=cv2.INTER_AREA)
                        check = yolo.predict(aug,imgsz=640,conf=.6,device=device,verbose=False)[0]
                        cards = [b.xywh[0].tolist() for b in check.boxes if check.names[int(b.cls[0])]=="augment_card"]
                        cx,cy,_ = max(dets["augment_card"],key=lambda b:b[2])
                        stable = len(cards)>=2 and any(abs(x/512-cx)<.035 and abs(y/512-cy)<.05 for x,y,_,_ in cards)
                if stable and time.monotonic() < (min(stop_at, last_hud+8) if playing else deadline) and tft_window_foreground(mon) == "tft":
                    if key_pressed_once(VK_F9, key_state):
                        break
                    if client_bounds(hwnd)!=region:
                        continue
                    if playing:
                        if key_pressed_once(VK_F6, key_state):
                            playing = False
                            continue
                    else:
                        trial.pop(0)
                    push_flylock(act_code, act_label, neural_24, hp, gold, pop.gen, pop.current_idx + 1, controlling=True)
                    if interrupted.is_set():
                        continue
                    if client_bounds(hwnd) != region or stopped.is_set():
                        if not session:
                            playing = False
                        trial.clear()
                        continue
                    sent = execute_action(act_code, dets, mon_left, mon_top, scr_w, scr_h,
                                          guard=lambda: client_bounds(hwnd)==region and not interrupted.is_set() and not stopped.is_set())
                    if not sent:
                        print(f"[輸入] {stage} {act_code} 未完成，等待重新辨識")
                        time.sleep(.6)
                        continue
                    if playing:
                        used.append(act_code)
                        print(f"[單場] {stage} 執行={act_code} HP={hp} 金幣={gold} 商店={shop_names} 本回合={used}")
                        time.sleep(.55)
                        if not stopped.is_set() and not interrupted.is_set() and client_bounds(hwnd)==region:
                            after = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                            if match_stage(after,ocr_engine)==stage:
                                if act_code=="AUGMENT":
                                    print(f"[海克斯] 選擇後商店恢復={shop_visible(after,ocr_engine)}")
                                elif shop_visible(after,ocr_engine):
                                    names,_,balance = parse_shop_and_hud(after,ocr_engine,None,None)
                                    ok = balance is not None and gold is not None and balance<gold
                                    if act_code.startswith("SHOP_"):
                                        slot = int(act_code[-1])-1
                                        ok = ok and not names[slot]
                                        if ok:
                                            board_plan.bought(canonical(frame),canonical(after),shop_names[slot])
                                        else:
                                            board_plan.blocked = True
                                            board_plan.free_reads = 0
                                    elif act_code=="D_REROLL":
                                        ok = ok and names!=shop_names
                                    print(f"[驗證] {act_code} 畫面符合={ok} 金幣={gold}→{balance} 候補={board_plan.capacity}")
                        continue
                    time.sleep(.65)
                    if client_bounds(hwnd) != region:
                        trial.clear()
                        print("[觀察鎖定] 視窗變更，停止測試")
                        continue
                    trial_frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                    if client_bounds(hwnd) != region or match_stage(trial_frame, ocr_engine) != stage:
                        trial.clear()
                        print("[測試] 視窗或回合改變，無法核實")
                    else:
                        after, _, balance = parse_shop_and_hud(trial_frame, ocr_engine, None, None)
                        changed = (balance is not None and balance < gold and
                                   (balance == gold-4 if act_code == "F_LEVEL" else not after[act_id]))
                        print(f"[測試] {stage} {act_code} 金幣 {gold} -> {balance} 商店 {shop_names} -> {after} 核實={changed}")
                    if not trial:
                        print("[觀察鎖定] 測試結束，停用輸入")
                    continue
            if stage:
                print(f"[對局] {stage} HP={hp} 金幣={gold} 商店={shop_names} 建議={act_code}")

            # 7. 僅在 LIVE（F6 開啟）時執行動作、學習與累積演化適應度
            if acting:
                execute_action(act_code, dets, mon_left, mon_top, scr_w, scr_h)

                # 微調學習訊號（不混入客觀適應度 fitness）
                shaping_reward = 0.01
                if previous_hp is not None and hp is not None and previous_hp > hp:
                    shaping_reward -= min(1.0, (previous_hp - hp) / 10.0)
                if act_code.startswith("SHOP_") and last_shop_hits[act_id] > 0.5:
                    pending_guide_buy = (act_id, gold)
                    last_shop_hits[act_id] = 0.0  # 避免奇數拍重複計算同一格
                elif act_code in ("AUGMENT", "CAROUSEL", "LOOT_ORB"):
                    shaping_reward += 0.10

                fly.learn(shaping_reward)
                fly.add_fitness(0.01)  # 客觀演化只計存活與結算名次
                dirty = True
                episode_steps += 1

            # 8. 推送真實神經放電與動作給 FLYLOCK 儀表板
            if playing:
                act_code, act_label = "WAIT", f"{stage} 等待"
            push_flylock(act_code, act_label, neural_24, hp, gold, pop.gen, pop.current_idx + 1, controlling=acting or playing)

            det_summary = " ".join(f"{k}:{len(v)}" for k, v in dets.items() if len(v) > 0) or "無物件"
            mode_tag = "LIVE" if control_enabled or playing else "觀察"
            q_tag = "+續排" if auto_queue_enabled else ""
            print(
                f"[{mode_tag}{q_tag}][G{pop.gen} F#{pop.current_idx + 1}] "
                f"動作:{act_label:<9} | 金幣:{str(gold) if gold is not None else '?'} | 鎖陣:{meta_guard.active_comp_name} | YOLO:{det_summary}"
            )

            step_count += 1
            if step_count % 30 == 0 and dirty and acting:
                pop.save_all()

            dt = time.time() - t0
            time.sleep(max(0.08, (.65 if playing else 1.35) - dt))


if __name__ == "__main__":
    main()
