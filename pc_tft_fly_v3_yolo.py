import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import multiprocessing
import random
import os
import re
import sys
import threading
import time
from collections import deque
from contextlib import closing
from copy import copy
from functools import lru_cache, partial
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
from tft_carousel import (
    carousel_visible, ring_units, intercept, contact, on_ring,
    should_stop_carousel, angle, delta,
)
from tft_auto_queue import NormalSession, read_end_dialog, recover_post_match, recheck_replay, lobby_requires_restart
from tft_strategy import reserve as bank_reserve, MAX_LEVEL_KEYS_PER_BURST
from tft_fly_learning import NormalSessionLearner, resting_pn
from tft_flylock_ui import ReadoutMonitor, measured_activity
try:
    from live_blackbox import BlackboxRecorder
except Exception:
    BlackboxRecorder = None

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


def _ocr_scale(w):
    return 1.5 if w >= 2400 else 2.0


def match_stage(frame, engine):
    h, w = frame.shape[:2]
    strip = frame[:int(.043*h), int(.39*w):int(.465*w)]
    if not strip.size:
        return None
    sc = _ocr_scale(w)
    area = cv2.resize(strip, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    rows = read_ocr(engine, area)
    # 海克斯遮罩會壓暗回合列。僅在完全空讀時補讀左側數字，不覆蓋衝突結果。
    if not rows and 40 <= strip.max() < 150 and np.ptp(strip) >= 30:
        digits = area[:, :int(.55 * area.shape[1])]
        rows = read_ocr(engine, cv2.normalize(digits, None, 0, 255, cv2.NORM_MINMAX))
    for raw, _, score in rows:
        if score >= .8 and re.fullmatch(r"[1-9][-－][1-9]", raw.strip()):
            return raw.strip().replace("－", "-")
    return None


def read_balance(frame,engine):
    h,w = frame.shape[:2]
    tile = frame[int(.812*h):int(.851*h),int(.493*w):int(.519*w)]
    sc = _ocr_scale(w)
    text = extract_ocr_text(engine,cv2.resize(tile,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)).strip()
    return int(text) if text.isdecimal() and int(text)<=999 else None


def _hud_reader(engine, name):
    """只採用本幀明確註冊的裁切讀取器，其餘 OCR 保持一般呼叫介面。"""
    return getattr(engine, "__dict__", {}).get(name, engine)


def shop_visible(frame, engine, *, native=False):
    # 低解析度的「購買經驗值」容易缺字。先沿用棋盤的取樣網格，
    # 兩個按鈕仍須在同一次 OCR 完整命中，原尺寸重讀保持獨立。
    if not native and frame.shape[1] < 1920 and frame.size:
        from tft_board import canonical
        frame = canonical(frame)
    h, w = frame.shape[:2]
    area = frame[int(.805*h):, int(.145*w):int(.25*w)]
    if not area.size:
        return False
    sc = _ocr_scale(w)
    tile = area if native else cv2.resize(area, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    reader = _hud_reader(engine, "shop_reader")
    labels = {normalize(t) for t, _, p in read_ocr(reader, tile) if p >= .75}
    return {"購買經驗值", "重抽"} <= labels


TRUE_DAMAGE_LABELS = ("繼續累積", "收取獎勵")


@lru_cache(maxsize=192)
def reward_glyphs(label, font_name, size):
    try:
        from PIL import ImageFont
        mask = ImageFont.truetype(font_name, size).getmask(label, mode="L")
        return np.asarray(mask, np.uint8).reshape(mask.size[::-1])
    except (ImportError, OSError):
        return None


def reward_label_matches(gray, rect, label):
    """OCR 漏字時要求原圖四字逐一吻合，同時支援深底與淺底按鈕。"""
    x, y, w, h = rect
    pad = max(4, h // 3)
    tile = gray[y-pad:y+h+pad, x-pad:x+w+pad]
    for font in ("msjhbd.ttc", "msjh.ttc"):
        for size in range(max(10, w//4-1), w//4+4):
            glyphs = reward_glyphs(label, font, size)
            if glyphs is None or any(a > b for a, b in zip(glyphs.shape, tile.shape)):
                continue
            scores = cv2.matchTemplate(tile, glyphs, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (u, v) = cv2.minMaxLoc(np.abs(scores))
            if peak < .80:
                continue
            region = tile[v:v+glyphs.shape[0], u:u+glyphs.shape[1]]
            sign = np.sign(scores[v, u])
            if all(sign * cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= .65
                   for a, b in zip(np.array_split(region, 4, axis=1), np.array_split(glyphs, 4, axis=1))):
                return True
    return False


def true_damage_buttons(frame, engine):
    """只對成對的四字文字區做 OCR。None 表示未見提示，空字典表示無法安全定位。"""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 90, 180)
    kernel = np.ones((3, round(h * .007) | 1), np.uint8)
    linked = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    boxes = [(int(x), int(y), int(bw), int(bh))
             for x, y, bw, bh, area in cv2.connectedComponentsWithStats(linked)[2][1:]
             if .012*h <= bh <= .045*h and 3.0*bh <= bw <= 5.5*bh and area > .35*bw*bh
             and .08*w < x < .92*w-bw and .10*h < y < .92*h-bh]

    def paired(a, b):
        x, y, width, height = a
        u, v, bw, bh = b
        dx, dy = abs(x+width/2-u-bw/2), abs(y+height/2-v-bh/2)
        return (.8 <= width/bw <= 1.25 and .75 <= height/bh <= 1.33
                and ((dy < max(height, bh) and dx > 1.2*max(width, bw))
                     or (dx < .25*max(width, bw) and 1.8*max(height, bh) < dy < .30*h)))

    # 一般棋盤不應逐幀跑全畫面文字辨識。過多候選時不猜測按鈕。
    if not 2 <= len(boxes) <= 32:
        return None
    boxes = [a for a in boxes if any(paired(a, b) for b in boxes)]
    if not 2 <= len(boxes) <= 10:
        return None
    sheet = np.zeros((96*len(boxes), 240, 3), dtype=np.uint8)
    for i, (x, y, bw, bh) in enumerate(boxes):
        pad = bh // 2
        tile = frame[y-pad:y+bh+pad, x-pad:x+bw+pad]
        sheet[i*96+8:i*96+88, 8:232] = cv2.resize(tile, (224, 80), interpolation=cv2.INTER_CUBIC)
    found = {}
    for text, box, score in read_ocr(engine, sheet):
        label = normalize(text)
        matches = [s for s in TRUE_DAMAGE_LABELS if len(label) >= 2 and label in s]
        if len(matches) != 1:
            continue
        target = matches[0]
        cx, cy = np.asarray(box).reshape(-1, 2).mean(axis=0)
        index = int(cy // 96)
        if not 0 <= index < len(boxes) or abs(cx-120) > 60 or abs(cy % 96-48) > 18:
            continue
        if label != target and not reward_label_matches(gray, boxes[index], target):
            continue
        if score < .85 or target in found:
            return {}
        found[target] = boxes[index]
    if not found:
        return None
    if len(found) != 2 or not paired(*found.values()):
        return {}
    return found


def same_reward_buttons(before, after, buttons):
    """按鈕文字與原位置須同時穩定；不能只看其中一個選項。"""
    if after is None or after.shape != before.shape:
        return False
    for x, y, w, h in buttons.values():
        a, b = (img[y:y+h, x:x+w] for img in (before, after))
        if a.std() < 12 or b.std() < 12 or cv2.absdiff(a, b).mean() > 5:
            return False
    return True


def fly_reward_label(fly, last_pn, hp, gold, stage):
    """只在雙按鈕提示內，將果蠅的等待／拾取輸出翻譯成對應按鈕。"""
    actions = {ACT_IDX["WAIT"]: "繼續累積", ACT_IDX["LOOT_ORB"]: "收取獎勵"}
    pn = last_pn.copy() if last_pn is not None else np.zeros(24, dtype=np.float32)
    pn[5:8] = min(1., (gold or 0)/50), (hp or 0)/100, 1.
    pn[16:18] = [int(number) / 7 for number in stage.split("-")]
    mask = np.zeros(len(ACTIONS), dtype=np.float32)
    mask[list(actions)] = 1
    # forward 即使不記錄也會更新 last_kc，用淺複本隔離這次介面讀出。
    action, _ = copy(fly).forward(pn, mask, np.zeros_like(mask), record=False)
    return actions.get(action)


def handle_true_damage(before, stage, engine, used, choose, capture, click, guard):
    """回傳是否由獎勵介面接管本幀。任何結果不明都不補點或切換選項。"""
    if not stage or not guard():
        return True
    buttons = true_damage_buttons(before, engine)
    if not guard():
        return True
    if buttons is None:
        return False
    if "TRUE_DAMAGE" in used:
        return True
    if not buttons:
        print(f"[True Damage] {stage} 選項缺漏、重複或信心不足，等待重新辨識")
        return True

    def snapshot():
        if not guard():
            return None
        img = capture()
        if img is None or img.shape != before.shape or not guard():
            return None
        h, w = before.shape[:2]
        strip = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
        if not np.array_equal(before[strip], img[strip]) and match_stage(img, engine) != stage:
            return None
        return img if guard() else None

    recent = snapshot()
    if not same_reward_buttons(before, recent, buttons):
        print(f"[True Damage] {stage} 兩格文字、回合或視窗不穩，取消")
        return True
    confirmed = true_damage_buttons(recent, engine)
    if not confirmed or not guard() or any(
            max(abs(a-b) for a, b in zip(rect, confirmed[label])) > 3
            for label, rect in buttons.items()):
        print(f"[True Damage] {stage} 兩格定位未通過覆核")
        return True
    label = choose()
    if label not in confirmed or not same_reward_buttons(recent, snapshot(), confirmed) or not guard():
        print(f"[True Damage] {stage} 未確認選項或送出前畫面已變")
        return True
    x, y, w, h = confirmed[label]
    # 滑鼠事件可能只完成一半。嘗試送出後鎖定本回合，送出結果另行記錄。
    used.append("TRUE_DAMAGE")
    if not click(x+w//2, y+h//2):
        print(f"[True Damage] {stage} 選項={label} 輸入未完成，不重送")
        return True
    gone = 0
    for delay in (.25, .15, .20, .25):
        time.sleep(delay)
        after = snapshot()
        if after is None:
            break
        changed = all(cv2.absdiff(recent[v:v+bh, u:u+bw], after[v:v+bh, u:u+bw]).mean() > 12
                      for u, v, bw, bh in confirmed.values())
        gone = gone + 1 if changed and true_damage_buttons(after, engine) is None and guard() else 0
        if gone == 2:
            break
    print(f"[True Damage] {stage} 選項={label} 點擊={(x+w//2, y+h//2)} 送出=True 介面關閉確認={gone == 2}")
    return True


def observe_client(sct, hwnd, engine, queue_mode="normal", *, after_result=False,
                   reader=None, safe=None, probe=False, device="cpu", replay_check=False):
    region = client_bounds(hwnd)
    if region is None:
        return None
    frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
    if user32.GetForegroundWindow() != hwnd:
        return None
    if reader is None:
        result = classify_client(frame, engine, queue_mode, after_result, probe)
    else:
        result = reader.observe(frame, queue_mode, after_result, probe, safe, device, replay_check)
        if result is None or not safe() or client_bounds(hwnd) != region:
            return None
    stage, page, buttons, rank = result
    if stage:
        return stage, frame, region, None
    print(f"[觀察] {page} 內容區 {region['width']}x{region['height']} 原點 ({region['left']}, {region['top']}) "
          f"按鈕 {buttons} 名次 {rank} 時間={time.strftime('%H:%M:%S')} 補讀={probe} 重排複讀={replay_check}", flush=True)
    return None, page, buttons, rank


def classify_client(frame, engine, queue_mode, after_result, probe, *, stage_engine=None):
    # 出局後上方仍保留回合，先判斷灰階結算遮罩。
    h,w = frame.shape[:2]
    field = frame[int(.19*h):int(.70*h):6,int(.25*w):int(.75*w):6]
    if field.size and np.mean(np.ptp(field,axis=2)<12) > .68:
        buttons, rank = read_end_dialog(frame, engine)
        if buttons:
            return None, "TFT 完賽", buttons, rank
        if not after_result and not probe:
            return None, "結算或等待載入", {}, None
    else:
        stage = match_stage(frame, stage_engine if stage_engine is not None else engine)
        if stage and (not after_result or stage.startswith("1-")):
            return stage, None, {}, None
    if probe and not after_result:
        recovered = recover_post_match(frame, engine, queue_mode=queue_mode, pending=True)
        if recovered:
            page, _, buttons, rank = recovered
            return None, page, buttons, rank
    page, menu, buttons, rank = observe_lobby(
        frame, engine, queue_mode=queue_mode, after_result=after_result,
    )
    if after_result and "接受" not in buttons and page in ("未辨識", "結算", "TFT 大廳"):
        recovered = recover_post_match(frame, engine, queue_mode=queue_mode)
        if recovered:
            page, menu, buttons, rank = recovered
            print(f"[續排] 補讀辨識 {page} {list(buttons)}")
    if "開始" in buttons and lobby_requires_restart(frame, engine):
        return None, "TFT 更新待重啟", {}, None
    return None, page, buttons, rank


# 商店按鈕與其他裁切交替使用 CPU、CUDA，兩者都要保留到辨識程序結束。
@lru_cache(maxsize=2)
def _client_engine(device):
    if device == "cpu":
        return _augment_cpu_engine()
    engine = load_ocr_engine(device)
    return engine if engine is not None else _augment_cpu_engine()


def _isolated_client_scan(frame, queue_mode, after_result, probe, device, replay_check=False):
    if replay_check:
        return recheck_replay(frame, _client_engine(device), queue_mode)
    return classify_client(frame, _client_engine(device), queue_mode, after_result, probe,
                           stage_engine=lambda tile: _small_text_ocr(tile, 192, raw=True))


def _press_and_release(down, up, hold, label):
    """按下只送一次。若系統拒收放開事件，僅補送放開，避免按鍵持續觸發。"""
    if user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT)) != 1:
        print(f"[輸入] {label} 未按下")
        return False
    try:
        time.sleep(hold)
    finally:
        released = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT)) == 1
        if not released:
            released = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT)) == 1
            print(f"[輸入] {label} 放開事件補送成功={released}")
    return released


def tap_key(key_name: str, hold: float = 0.05):
    vk = VK_MAP.get(key_name.lower())
    if vk is None:
        return False
    scan = user32.MapVirtualKeyW(vk, 0)
    extra = ctypes.pointer(ctypes.c_ulong(0))
    down = INPUT(INPUT_KEYBOARD, INPUT_UNION(ki=KEYBDINPUT(0, scan, KEYEVENTF_SCANCODE, 0, extra)))
    up = INPUT(INPUT_KEYBOARD, INPUT_UNION(ki=KEYBDINPUT(0, scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, extra)))
    return _press_and_release(down, up, hold, f"按鍵 {key_name}")


def move_and_click(x: int, y: int, right: bool = False, guard=lambda: True):
    if not guard():
        return False
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.03)
    cursor = wintypes.POINT()
    if not guard() or not user32.GetCursorPos(ctypes.byref(cursor)) or (cursor.x,cursor.y)!=(int(x),int(y)):
        return False
    flags = (MOUSEEVENTF_RIGHTDOWN,MOUSEEVENTF_RIGHTUP) if right else (MOUSEEVENTF_LEFTDOWN,MOUSEEVENTF_LEFTUP)
    down, up = (INPUT(0,INPUT_UNION(mi=MOUSEINPUT(dwFlags=flag))) for flag in flags)
    if not _press_and_release(down, up, .10, "滑鼠右鍵" if right else "滑鼠左鍵"):
        return False
    time.sleep(.10)
    return True


def orb_bar_mask(tile):
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    bars = (cv2.inRange(hsv, (40, 90, 80), (88, 255, 255)) |
            cv2.inRange(hsv, (0, 110, 90), (8, 255, 255)) |
            cv2.inRange(hsv, (172, 110, 90), (179, 255, 255)))
    # 補血量刻度的細縫，濾掉球光和零星色塊。殘血時也保留較短的可見段。
    bars = cv2.morphologyEx(bars, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    return cv2.morphologyEx(bars, cv2.MORPH_OPEN, np.ones((3, 21), np.uint8))


def augment_stand(frame, strip):
    if strip is not None:
        return True
    # The top icons can disappear behind a tooltip while the pedestal remains.
    blue, green, red = np.median(frame[376:383,514:526], axis=(0,1))
    return blue > 180 and red > 165 and blue > green+36


def orb_point_blocked(frame, point):
    """在標準畫面只查落點上方的血條，涵蓋野怪區與移動中的棋身。"""
    x, y = point
    if frame.shape[:2] != (1057, 1920) or not (0 <= x < 1920 and 0 <= y < 1057):
        return True
    pedestal = False
    if 430 <= x <= 590 and 205 <= y <= 500:
        from tft_orbs import augment_strip
        strip = augment_strip(frame)
        if strip and 211 <= y <= 271 and strip[0]-8 <= x <= strip[2]+8:
            return True
        # The column below the icons opens the augment panel when clicked.
        pedestal = augment_stand(frame, strip)
        if pedestal and 476 <= x <= 554 and 276 <= y <= 405:
            return True
    left, top = max(0, x - 100), max(0, y - 128)
    tile = frame[top:y+24, left:x+101]
    bars = orb_bar_mask(tile)
    for contour in cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        bx, by, w, h = cv2.boundingRect(contour)
        if w >= 21 and 3 <= h <= 10 and -12 <= y - (top + by) <= 116:
            # 相接的血條會合成寬框，整段都不能作為落點。
            reach = 46 + max(0, 60-w)/2 if w <= 84 else w/2 + 16
            if abs(x - (left + bx + w / 2)) <= reach:
                # 場地上緣樹葉常形成短暗綠條。只排除暗綠碎片，保留暗紅、
                # 完整長條、短亮血條及其他位置的原有判定。
                # The pedestal's shadow and grass form short green contours.
                # Actual HP bars have a dark rail or a saturated fill.
                if (pedestal and 346 <= top+by <= 418 and w < 44
                        and 498 <= left+bx <= 545):
                    patch = tile[by:by+h,bx:bx+w]
                    rim = tile[max(0,by-3):by+h+3,bx:bx+w]
                    if (patch[:,:,1].max() < 185 and (rim.max(2)<76).mean() < .08
                            and np.median(patch[:,:,1]) > np.median(patch[:,:,2])):
                        continue
                if top + by < 118 and w < 48:
                    patch = tile[by:by+h, bx:bx+w]
                    if (patch[:, :, 1].max() < 128
                            and np.mean(patch[:, :, 1] > patch[:, :, 2]) > .85):
                        continue
                return True
    return False


def orb_segment_reaches(route, target, tolerance=12):
    """原球要在兩個場內落點之間，離線段夠近，且兩側都保留行走距離。"""
    if len(route) != 2 or not all(480 < x < 1440 and 142 < y < 709 for x, y in route):
        return False
    (ax, ay), (bx, by) = route
    dx, dy = bx-ax, by-ay
    length = math.hypot(dx, dy)
    if length < 84:
        return False
    x, y = target[0]-ax, target[1]-ay
    along = (x*dx + y*dy) / length
    return 42 <= along <= length-42 and abs(x*dy - y*dx) <= tolerance*length


def verified_population_gap(plan, level, board, check_board, check_bench):
    """補判藍字漏讀。場上格須一對一對應，兩人口棋不能當作空位。"""
    if (not board or not level or len(check_board) != len(board)
            or not check_bench or plan.collapsed(check_bench)):
        return False
    matched = {plan.same_tile(p, check_board) for p in board}
    return None not in matched and len(matched) == len(board) and plan.can_fit(None, level, board)


def economy_preparation(plan, level, board, bench, blue_gap):
    # One or two reserves can disappear together at combat start without
    # crossing collapsed()'s tolerance. Survivors are not population evidence.
    if not board or plan.collapsed(bench) or plan.partial_field(board, blue_gap):
        return False
    return bool(bench or blue_gap or (not plan.capacity and level and len(plan.population_bars(board)) == level))


def burst_expired(index, elapsed, total=0., *, before_read=False):
    # HUD refresh resets the action clock, never the cost of the whole loop.
    # A fresh shop and level read took ~2s in the 3-5 replay. Don't pay for
    # that read twice when it would be discarded at the next budget check.
    reserve = 2. if before_read else 0.
    return index > 0 and (elapsed + reserve >= 7. or total + reserve >= 8.)


# 6 x 9 monochrome clock glyphs from the calibrated 1920x1057 HUD.
# Only a veto for slow operations. Never use the clock to authorize input.
_CLOCK_GLYPHS = {
    0:(0xc5a38e38f3c9c,0xe7f3cf3cf37de,0x4493c71c5148c,0x4693c71c714ce),
    1:(0x67ae18e38e38f,0x67be38e38e39f,0x77ff1c71c71cf,0x23b61861861cf),
    2:(0x1cfb3cc638c6ff,0xcdb3cc610863f),
    3:(0x1f18430e0c3cde,0x1f78430e0c3cde),
    4:(0xe38e7b6fbf186,0x638e596dbf186,0x638e796fff1c7),
    5:(0x1e41041e0c3cde,0x1f79061e0c3cde), 6:(0x43187b3c714ce,),
    7:(0x3f8c218430c218,), 8:(0xc4b349e5b3c9c,0xccb249ece3cde), 9:(0x44f1c737c219c,),
}


def short_countdown(frame, stage):
    if frame.shape[:2] != (1057,1920):
        return None
    # Opening rounds have a shorter stage ribbon.
    left = 1079 if stage.startswith("1-") else 1135
    mask = np.min(frame[6:28,left:left+26], axis=2) > 108
    y,x = np.where(mask)
    if not x.size or not (4 <= x.max()-x.min() <= 11 and 13 <= y.max()-y.min() <= 15):
        return None
    crop = mask[y.min():y.max()+1,x.min():x.max()+1].astype(np.float32)
    bits = cv2.resize(crop,(6,9),interpolation=cv2.INTER_AREA) > .45
    code = int.from_bytes(np.packbits(bits).tobytes(), "big") >> 2
    distances = sorted((min((code ^ g).bit_count() for g in glyphs), digit)
                       for digit,glyphs in _CLOCK_GLYPHS.items())
    error, digit = distances[0]
    if error <= 4 and distances[1][0] >= error+2:
        return digit


def equipment_window(plan, frame, board, used, *, urgent=False, shop_checked=False, seconds=None):
    """Prioritize one backlog craft, including its second drag, on a full field."""
    if used.count("EQUIP") >= 4 or used.count("EQUIP_WINDOW") >= 2:
        return False
    if not any(plan.roles.get(p) in plan.stats for p in board):
        return False
    parts = [k for k, _ in plan.components(frame)]
    if plan.pending_pair and plan.pending_pair[0] in parts:
        return True
    # A last-life board may not get another chance to use its last two
    # components. Reserve one recipe before optional swaps and positioning.
    if "EQUIP_WINDOW" in used or "EQUIP" in used or len(parts) < 2:
        return False
    if urgent or len(parts) >= 4:
        return True
    # After the first shop read, a complete pair can fit before a slow swap.
    # Only reserve time. The normal planner still selects the recipe and holder.
    return shop_checked and (seconds is None or seconds > 5) and plan.can_start_recipe(parts, board)


def swap_retry_fits(elapsed, seconds=None):
    # Reserve six seconds for a corrected drag and both identity checks
    # before the 15-second loop watchdog, even if the clock is unreadable.
    return elapsed < 9 and (seconds is None or seconds >= 6)


def board_time_short(plan, seconds, *, pair_checked=False):
    if not plan or seconds is None:
        return False
    # Pair inspection (~3.5s), drag, two names and postflight (~4s).
    # The second component needs just one drag and verification.
    if plan[0] == "SWAP":
        return seconds <= (4 if pair_checked else 8)
    if plan[0] == "EQUIP":
        return seconds <= (5 if plan[3][1] is not None else 2)
    return plan[0] == "POSITION" and seconds <= 3


def _last_hp_bars(small, hsv, hue):
    """A 1 HP bar can shrink to one desaturated column at 720p."""
    mask = cv2.inRange(hsv, (max(0,hue-8), 45, 70), (min(179,hue+8), 255, 255))
    stripes = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,1), np.uint8))
    for x,y,w,h,n in cv2.connectedComponentsWithStats(stripes)[2][1:]:
        if not (194 < x < 1040 and 65 < y < 550 and w == 1 and 6 <= h <= 10):
            continue
        if abs(float(np.median(hsv[y:y+h,x,0]))-hue) > 6:
            continue
        rail = small[y:y+h,x+3:x+68].max(2)
        if (rail < 52).mean() < .96:
            continue
        # Require both end caps and the two horizontal strokes of the empty rail.
        if any((small[y:y+h,col].max(1) > 76).mean() < .85 for col in (x-2,x+70)):
            continue
        if any((small[top:top+5,x+4:x+66].max(2) > 76).mean(1).max() < .9
               for top in (y-5,y+h)):
            continue
        yield int(x)+34, int(y)+60, hue


def player_bars(frame, *, known_hue=None):
    small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 118, 108), (179, 255, 255))
    bars = []
    for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        narrow = w < 6
        if not (6 <= h <= 11 and 2 <= w <= 71 and n >= .78*w*h
                and 65 < y < 550 and 194 < x < 1040):
            continue
        if narrow and (known_hue is None or not 7 <= h <= 10):
            continue
        # The coloured portion shrinks towards the left. The dark rail stays fixed.
        rail = small[y-4:y+h+4,x:x+68].max(2)
        if min((rail[:4]<100).sum(1).max(),(rail[-4:]<100).sum(1).max()) < 55:
            continue
        if narrow:
            # At 5 HP only 3–4 coloured columns remain. Require a nearly
            # empty, dark, framed bar and the previously calibrated colour.
            if ((rail[4:-4,6:] < 65).mean() < .94
                    or (small[y-5:y+h+5,x+69:x+72].max(2)>78).sum(0).max() < h):
                continue
            tile = hsv[y:y+h,x:x+w,0]
            hue = int(np.median(tile[mask[y:y+h,x:x+w] != 0]))
            if abs(hue-known_hue) > 3:
                continue
        else:
            hue = int(np.median(hsv[y+1:y+h-1,x+1:x+w-1,0]))
        bars.append((int(x)+34,int(y)+60,hue))
    if known_hue is not None:
        bars.extend(_last_hp_bars(small, hsv, known_hue))
    return bars


def own_tactician(frame, hue):
    if hue is None:
        return None
    matches = [(x/1280, y/720) for x,y,h in player_bars(frame, known_hue=hue) if abs(h-hue) <= 4]
    return matches[0] if len(matches) == 1 else None


def tactician(frame):
    """選秀己方血條是亮綠色。另一位玩家的青色條不能作為自己的位置。"""
    small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small[66:575, 230:1060], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (50, 125, 120), (64, 240, 245))
    # 固定寬度的血槽隨血量從右側縮短。腳下位置從左端推算。
    candidates = [(int(x)+230+34, int(y)+66+60)
                  for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]
                  if 7 <= h <= 10 and 7 <= w <= 71 and n > .78*w*h]
    if len(candidates) == 1:
        x,y = candidates[0]
        return x/1280, y/720


def carousel_badges(frame, *, include_trailing=False):
    """選秀棋頭頂的黑色眼睛標記，下方必須同時有裝備圖示。"""
    small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    tile = small[60:535 if include_trailing else 400, 400:880]
    dark = cv2.inRange(tile, (0,0,0), (40,40,40))
    icon = np.zeros((21,21),np.uint8)
    cv2.fillConvexPoly(icon,np.array([(0,0),(20,0),(20,15),(10,20),(0,15)],np.int32),255)
    cv2.ellipse(icon,(10,9),(5,3),0,0,360,0,-1)
    cv2.circle(icon,(10,9),2,255,-1)
    response = cv2.matchTemplate(dark,icon,cv2.TM_CCOEFF_NORMED)
    ys,xs = np.where((response >= .64) & (response == cv2.dilate(response,np.ones((13,13),np.uint8))))
    hits = []
    for x,y in zip(xs.tolist(),ys.tolist()):
        center = x+410, y+60+9
        # 1280x720 下眼睛中心約在棋子腳下 74 像素上方。
        u,v = center[0]/1280, (center[1]+74)/720
        radius = math.hypot((u-.5)/.111, (v-.397)/.132)
        item = tile[y+25:y+46,x:x+21]
        eye = tile[y+6:y+12,x+5:x+16]
        if ((include_trailing or .81 < radius < 1.16) and item.shape[:2] == (21,21)
                and item.std() >= 23 and (eye[:,:,1] > 55).sum() >= 12
                and (dark[y:y+5,x:x+21] > 0).mean() >= .70):
            if all(math.hypot((u-a)*1280,(v-b)*720)>20 for a,b,_ in hits):
                hits.append((u,v,.60))
    return hits


def carousel_badge_pairs(first, second, dt):
    """只補兩幀都找到、且裝備小圖相符的圈內棋子，不沿用離圈目標。"""
    def signatures(frame):
        small = cv2.resize(frame, (1280,720), interpolation=cv2.INTER_AREA)
        for p in carousel_badges(small):
            x, y = round(p[0]*1280), round(p[1]*720)-48
            yield p, small[y-8:y+8,x-8:x+8]

    old = list(signatures(first))
    before, now = [], []
    for target, icon in signatures(second):
        matches = [(p, tile) for p,tile in old
                   if abs(delta(angle(p), angle(target))) <= min(.35, .12+dt*1.3)
                   and cv2.absdiff(icon, tile).mean() <= 25]
        if len(matches) == 1 and abs(delta(angle(target), angle(matches[0][0]))) >= .018:
            before.append(matches[0][0])
            now.append(target)
    if len(set(before)) != len(before):
        return [], []
    return before, now


def rotating_candidates(before, now, dt):
    """同圈有移動中的棋子時，排除停在原地的圖示。"""
    from tft_carousel import ring_motion
    motion = ring_motion(before, now, dt)
    if motion:
        moving = [unit for unit, _, diff in motion[0] if abs(diff) >= .018]
        if moving:
            return moving
    return now


def carousel_pair(capture, predict, safe, heading, *, locate=None, track=None):
    """先取兩幀再整批推論。時間戳記是截圖開始時間，不用推論結束時間冒充新幀。"""
    use_spawn = locate is not None
    locate = locate or tactician
    frames = []
    stamps = []
    for _ in range(2):
        if stamps:
            time.sleep(max(0., stamps[0] + .16 - time.monotonic()))
        if not safe():
            return None
        stamps.append(time.monotonic())
        raw = capture()
        if not carousel_visible(raw) or not safe():
            return None
        if len(stamps) == 1:
            first_player = locate(raw)
            first_raw = raw
        frames.append(cv2.resize(raw, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), interpolation=cv2.INTER_AREA))
    player = locate(raw)
    dt = stamps[1] - stamps[0]
    start = time.monotonic()
    results = predict(frames)
    before, now = (ring_units(r, YOLO_INPUT_SIZE) for r in results)
    # 排除靜止目標只用於追蹤，接觸覆核仍須看見所有偵測，避免誤判目標消失。
    candidates = rotating_candidates(before, now, dt)
    tracked = None
    if track and time.monotonic() - stamps[1] < .55 and safe():
        tracked = track(first_raw, stamps[0], raw, stamps[1])
        if tracked is not None:
            heading = tracked
    if use_spawn and tracked is None and player is not None:
        heading = draft_approach_heading(player, heading)
    elapsed = time.monotonic() - start
    age = time.monotonic() - stamps[1]
    pick = intercept(before, candidates, dt, heading, locked=tracked is not None) if age < .55 and safe() else None
    # The tactician marker can disappear at the same moment as YOLO boxes.
    # Badge pairs remain valid evidence because they require the same icon and
    # a matching angular movement across both frames.
    if pick is None and age < .55 and .045 <= dt <= .85 and safe():
        a,b = carousel_badge_pairs(first_raw, raw, dt)
        extra = intercept(a, b, dt, heading, locked=tracked is not None)
        age = time.monotonic() - stamps[1]
        if extra is not None and age < .55 and safe():
            before, now, pick = a, b, extra
            print(f"[選秀補讀] 兩幀眼睛標記與裝備吻合={len(b)} 末幀年齡={age:.2f}s")
    return before, now, stamps[1], dt, age, elapsed, player, pick, results[1], first_player


def draft_approach_heading(player, heading):
    """Prefer the reachable side until a specific unit is being tracked."""
    if math.hypot((player[0]-.5)/.111, (player[1]-.397)/.132) >= .75:
        start = angle(player)
        if heading is None or abs(delta(heading, start)) > .95:
            return start
    return heading


def moving_intercept(first, player, dt, marker, omega, age):
    """Lead a unique item using measured travel time after leaving spawn."""
    if (first is None or player is None or not marker or not marker[1]
            or not .045 <= dt <= .85 or not 0 <= age < .55 or not .08 <= abs(omega) <= .85):
        return
    def distance(p,q):
        return math.hypot((p[0]-q[0])*1280,(p[1]-q[1])*720)
    speed = distance(first,player)/dt
    pos = marker[2]
    if not 68 <= speed <= 235 or distance(player,pos) <= 42:
        return
    a = angle(pos)
    point = pos
    for _ in range(3):
        lead = min(.95,max(.12,(distance(player,point)-30)/speed-age))
        point = (pos[0]+.111*(math.cos(a+omega*lead)-math.cos(a)),
                 pos[1]+.132*(math.sin(a+omega*lead)-math.sin(a)))
    if .33 < point[0] < .67 and .18 < point[1] < .61:
        return (*point,pos[2])


def carousel_waypoint(player, target, omega):
    """Approach the target from outside its sector without cutting across the ring."""
    if player is None:
        return
    radius = math.hypot((player[0]-.5)/.111, (player[1]-.397)/.132)
    start = angle(player)
    turn = delta(angle(target), start)
    if radius < 1.2 or abs(turn) <= .95:
        return
    direction = -omega if abs(turn) > 2.85 and abs(omega) > .1 else turn
    step = start + math.copysign(min(.82, abs(turn)-.25), direction)
    return .5+.111*1.69*math.cos(step), .397+.132*1.69*math.sin(step)


def carousel_entered(first_player, player):
    # 前幀只在末幀漏讀時補上「曾入圈」。不能代替末幀位置確認接觸或拿牌。
    pos = player if player is not None else first_player
    return on_ring(pos) and math.hypot((pos[0]-.5)/.178, (pos[1]-.397)/.223) < .91


def carousel_wait(used):
    if "PICK_DONE" in used:
        return "選秀疑似拿牌，等待回場確認"
    if "PICK_ABORT" in used:
        return "選秀追蹤中斷，未確認拿牌"
    return ""


def carousel_contact_result(track, player, units, now):
    # 離圈、空偵測、單幀轉場都不能單獨證明拿牌。
    if track is None or player is None or not units or on_ring(player):
        return False
    stamp, heading = track
    return 1. <= now - stamp <= 2.5 and all(abs(delta(angle(u), heading)) > .45 for u in units)


class OrbBackoff:
    """同尺寸、同中心連續跨回合仍存在時暫緩，保留新目標與稍後重試。"""
    def __init__(self):
        self.failed = {}

    def visible_after_move(self, key, stage, now):
        prev, first, until = self.failed.get(key, (None, now, 0))
        if now - first > 180:
            prev, first, until = None, now, 0
        if prev and prev != stage:
            first, until = now, now + 90
            print(f"[晶球覆核] {stage} 中心及尺寸={key} 跨回合仍在，暫緩90秒")
        self.failed[key] = stage, first, until

    def paused(self, key, now):
        return key in self.failed and self.failed[key][2] > now


class ShopTurns:
    """One round of scheduling. Never store a shop image, action or click target."""

    def __init__(self):
        self.started = time.monotonic()
        self.purchase_target = None
        self.shop_deadline_used = False
        self.last_clock = None
        self.post_deploy = False
        self.pending = False
        self.checked = False
        self.replanned = False
        self.after_level = False
        self.after_purchase = False
        self.swap_requested = self.swap_checked = False
        self.late_checked = False
        self.xp_reviews = 0
        self.refill_review = False

    @staticmethod
    def review_balance(stage, gold):
        return bool(stage and ((stage[:1] == "4" and (gold or 0) >= 85)
                              or (stage[:1] in "56789" and (gold or 0) >= 60)))

    @staticmethod
    def urgent(stage, hp, gold):
        return bool(stage and stage[0] in "456789" and hp is not None
                    and 0 < hp <= 30 and (gold or 0) >= 4)

    def defer_inspection(self, stage, hp, gold, level, blocked_orb):
        if self.purchase_target:
            return True
        if blocked_orb:
            return False
        if self.urgent(stage,hp,gold) and (not self.checked or self.xp_reviews or self.refill_review):
            return True
        return not self.checked and (level or 0) >= 7 and self.review_balance(stage,gold)

    @staticmethod
    def reserve_shop_time(seconds, *, blocked_orb=False):
        # Fresh HUD + purchase verification + two receipts consume about 5–6s.
        # A nonessential detail panel also invalidates the current shop read.
        return not blocked_orb and seconds is not None and 0 <= seconds <= 8

    def seconds_left(self, frame, stage, captured=None):
        """Keep a previously seen final countdown through a short OCR gap only."""
        now = time.monotonic()
        reading = short_countdown(frame, stage)
        if reading is not None:
            self.last_clock = (stage, now if captured is None else captured, reading)
        if self.last_clock is None:
            return None
        observed, stamp, seconds = self.last_clock
        if observed != stage or (reading is None and now-stamp > seconds+1):
            return None
        return max(0, seconds-int(max(0,now-stamp)))

    def due_for_shop(self, seconds):
        # Use the last viable shop window before optional panels or a swap
        # preflight which cannot finish. Never replay a previous decision.
        if self.checked or self.shop_deadline_used or seconds is None or not 3 < seconds <= 8:
            return False
        self.shop_deadline_used = self.pending = True
        return True

    @staticmethod
    def shop_closed(seconds, in_prep):
        # Only the actual HUD clock can end the window before inference.
        return in_prep and seconds is not None and seconds <= 3

    def budget(self, stage, hp, gold, countdown):
        # Treat a missing countdown as a bounded window, not unlimited time.
        # The HUD only recognizes the last single digit. A real read wins.
        if countdown is not None or not self.urgent(stage, hp, gold):
            return countdown
        return max(0, int(25 - (time.monotonic() - self.started)))

    def review_purchase(self, name):
        self.purchase_target = name
        self.pending = bool(name)

    def deployed(self, stage, hp, gold):
        if self.urgent(stage, hp, gold) and not self.post_deploy:
            self.pending = self.post_deploy = True
        else:
            self.request_observation()

    def late_review(self, stage, last_gold, *, eligible, level=None, hp=None):
        """Prior balance schedules one fresh HUD read. It never authorizes spending."""
        finishing = stage and stage[:1] in "56789" and (level or 0)>=9 and (last_gold or 0)>=7
        if not eligible or self.late_checked or self.checked or not (
                finishing or self.review_balance(stage,last_gold) or self.urgent(stage,hp,last_gold)):
            return False
        self.late_checked = self.pending = True
        return True

    def continue_xp(self, stage, planned, paid):
        """After a verified chunk reprice the board, never queue the remaining keys."""
        if not stage or stage[:1] not in "3456789" or not 0 < paid < planned or self.xp_reviews >= 3:
            return False
        self.xp_reviews += 1
        self.pending = True
        return True

    def before_refresh(self, decision, *, blocked):
        """Spend at most one turn verifying a projected swap. Never replay a stale roll."""
        if (blocked or self.swap_checked or decision.act_code not in ("WAIT", "D_REROLL")
                or not decision.review_board):
            return False
        self.swap_requested = self.swap_checked = self.pending = True
        return True

    def check_deploy(self, used, visible_gap, eligible):
        """One fresh board review before shopping, never consume a pending orb retry."""
        if not eligible or not (self.swap_requested or self.after_level or self.after_purchase
                                or visible_gap and "GAP_CHECK" not in used):
            return False
        self.swap_requested = False
        self.after_level = False
        self.after_purchase = False
        used.append("GAP_CHECK")
        return True

    def picked_up(self, kind="金幣", confirmed=True, attempts=1, blocked=False):
        # One extra chance for an unconfirmed crystal. Yield to the shop when
        # pickup cannot be retried or the bench is full.
        if kind == "晶球" and not confirmed and attempts < 2 and not blocked:
            return
        self.request_observation()

    def request_observation(self):
        """本回合尚未看過有效商店時，將下一個可用的備戰畫面交給經濟決策。"""
        if not self.checked:
            self.pending = True

    def take(self, *, shop_open, home, board, bench, transferring, resumed, orb_retry=None):
        if orb_retry is not None or not (self.pending and shop_open and home and board and bench
                and not transferring and not resumed):
            return False
        self.pending = False  # A missed read must not starve later pickups.
        return True

    def observed(self):
        self.purchase_target = None
        self.refill_review = False
        self.checked = True
        self.pending = False

    def replan(self, reason):
        temporary = reason in {"回合未讀到", "商店未確認", "金幣未讀到"} or (
            reason.startswith("覆核期間畫面變動(") and "卡圖" not in reason and "牌名" not in reason)
        if not temporary or self.replanned:
            return False
        self.pending = self.replanned = True
        return True


def orb_route(frame, fresh, ball, retry, crossing, *, deferred=None, alternatives=None, released=False):
    """只暫存無路時的遮擋狀態。None 表示短暫略過，空路徑表示這次找不到落點。"""
    center = round(ball[0]*1920), round(ball[1]*1057)
    x, y = center
    if frame.shape[:2] != (1057, 1920) or fresh.shape != frame.shape:
        return ()
    if not 480 < x < 1440:
        # A ball at the foot of the stand can overlap playable ground.
        # Keep both clicks inside the board and validate against the real
        # centre, not the in-bounds projection. Never click the UI itself.
        if not (alternatives and 469 <= x <= 480 and 495 <= y <= 540 and ball[2] >= .62):
            return ()
        probe = (481/1920, ball[1], ball[2])
        route = alternatives(fresh, probe, center)
        if (orb_segment_reaches(route, center)
                and not any(orb_point_blocked(img,p) for img in (frame,fresh) for p in route)):
            return route
        return ()
    if 480 < x <= 544 and 410 <= y <= 490:
        from tft_orbs import augment_strip
        if all(augment_stand(img, augment_strip(img)) for img in (frame,fresh)):
            # Stay inside the lower half of the orb. Do not send the player
            # into the clickable crystal stand above this part of the board.
            offsets = ((0,20),(-9,15),(9,15)) if retry else ((0,0),(-8,6),(0,12))
            for dx,dy in offsets:
                dest = (x+dx,y+dy)
                if dest[0] > 480 and not any(orb_point_blocked(img,dest) for img in (frame,fresh)):
                    return (dest,)
            return ()
    # Even without health bars, the upper rim is outside walkable ground.
    # Use the verified crossing search on the first pass, too.
    upper_rim = alternatives is not None and 132 <= y <= 142 and ball[2] >= .62
    if (retry or released) and alternatives and 648 <= y <= 684 and 480 < x < 1440:
        # The bench hitbox can swallow a click at the bottom of the orb.
        # Cross the upper part instead. Both endpoints must be on clear ground.
        for shift in ((6, 11) if retry else (11, 6)):
            probe = (ball[0], (y-shift)/1057, ball[2])
            route = alternatives(fresh, probe, center)
            if (orb_segment_reaches(route, center) and max(p[1] for p in route) < y
                    and not any(orb_point_blocked(img, p) for img in (frame, fresh) for p in route)):
                return tuple(reversed(route)) if retry else route
    if (retry or released) and alternatives and 1320 <= x <= 1380 and 270 <= y <= 580:
        # A centre click can stop at the right wall. Cross along the wall
        # on the playable side, still validating the true centre on each leg.
        probe = ((x-9)/1920,ball[1],ball[2])
        route = alternatives(fresh,probe,center)
        if (orb_segment_reaches(route,center) and max(p[0] for p in route) <= x
                and not any(orb_point_blocked(img,p) for img in (frame,fresh) for p in route)):
            return tuple(reversed(route)) if retry else route
    if not retry and not upper_rim and not any(orb_point_blocked(img, center) for img in (frame, fresh)):
        if deferred is not None:
            deferred.pop(center, None)
        # Avoid sending the first click into the bench hitbox as well.
        upper = (x, y-10)
        if (648 <= y <= 684 and 480 < x < 1440
                and not any(orb_point_blocked(img, upper) for img in (frame, fresh))):
            return (upper,)
        return (center,)
    if not (480 < x < 1440 and 132 <= y <= 708):
        return ()

    def signature(img):
        # 包含候選端點及其上方血條。只保存二值遮擋，不保存截圖或可點擊座標。
        tile = img[max(0, y-260):y+160, x-240:x+241]
        return np.packbits(orb_bar_mask(tile)).tobytes()

    if deferred is not None:
        pending = deferred.pop(center, None)
        if (pending and time.monotonic() < pending[0]
                and signature(fresh) == pending[1] == signature(frame)):
            deferred[center] = pending
            return None

    # 只平移穿越線的中點，兩個實際落點仍由 crossing 在最新場地產生。
    # 上緣可沿場內平行通過，角落可讓原球偏向線段的一端。
    row = max(144, y)
    centers = [center, (x, row)]
    if y > 624 and (x <= 570 or x >= 1350):
        centers.append((x, 624))
    centers.extend((x+dx, row+dy) for dx, dy in (
        (-24, 0), (24, 0), (0, -24), (0, 24), (-12, 0), (12, 0), (0, -12), (0, 12)))
    for cx, cy in dict.fromkeys(centers):
        if not (480 < cx < 1440 and 142 < cy < 709):
            continue
        probe = ball if (cx, cy) == center else (cx/1920, cy/1057, ball[2])
        route = (alternatives(fresh, probe, center) if alternatives else crossing(fresh, probe))
        if not orb_segment_reaches(route, center):
            continue
        if any(orb_point_blocked(fresh, p) for p in route):
            continue
        if any(orb_point_blocked(frame, p) for p in route):
            # 前幀受阻、此刻剛讓開，等待兩幀一致再走。
            return ()
        return tuple(reversed(route)) if upper_rim and retry else route
    if deferred is not None:
        mask = signature(fresh)
        if mask == signature(frame):
            deferred[center] = (time.monotonic()+5, mask)
    return ()


def orb_crossings(frame, crossing, previous=(), *, prepare=None):
    """Prefer a different axis on retry. Never reuse a route without rechecking both frames."""
    cached = None
    options = {}
    def plan(fresh, probe, center):
        nonlocal cached
        if prepare is not None and fresh is not cached:
            options["scene"] = prepare(fresh)
            cached = fresh
        def accept(pair):
            # For an upward-offset bench probe, reject diagonal endpoints
            # below the orb before the planner discards other clear axes.
            upper = 648 <= center[1] <= 684 and round(probe[1]*1057) in (center[1]-6, center[1]-11)
            if (1320 <= center[0] <= 1380 and 270 <= center[1] <= 580
                    and round(probe[0]*1920) == center[0]-9 and max(p[0] for p in pair) > center[0]):
                return False
            return ((not upper or max(p[1] for p in pair) < center[1])
                    and orb_segment_reaches(pair, center)
                    and not any(orb_point_blocked(img, p) for img in (fresh, frame) for p in pair))

        avoid = tuple(previous)
        def preferred(pair):
            return (not avoid or any(math.dist(p, q) > 30 for p, q in zip(pair, avoid))) and accept(pair)
        route = crossing(fresh, probe, accept=preferred, **options)
        if not route and len(avoid) == 2:
            route = crossing(fresh, probe, accept=accept, **options)
        return route
    return plan


def obscured_orb_clear(img, ball, detect, near):
    """A moving tactician or a hidden HUD row can mask both blue caps."""
    from tft_orbs import augment_strip
    if not augment_strip(img) or any(near(ball, p) for p in detect(img)):
        return False
    x,y = round(ball[0]*1920), round(ball[1]*1057)
    b,g,r = cv2.split(img[y-34:y+35,x-34:x+35])
    cyan = (b > 205) & (g > 150) & (r < 140)
    return sum(int(part.sum()) for part in (cyan[:13], cyan[-13:])) < 28


def can_collect_loot(frame, stage, home, board_plan):
    # 切到他人棋盤或選秀也會顯示藍色回場按鈕。野怪回合只豁免候補血條。
    if not stage or frame is None or carousel_visible(frame):
        return False
    if stage.startswith("1-") or stage.endswith("-7"):
        return True
    from tft_board import roster, preparation
    return home and preparation(frame) and not board_plan.collapsed(roster(frame)[1])


def loot_target_present(ball, candidates, near, orb_min_sim, route=()):
    if orb_min_sim is None:  # 金幣
        return any(near(ball, p) for p in candidates)
    # 約 50px 的範圍用於去重與消失確認，不能拿鄰球替原球授權下一步。
    nearby = [p for p in candidates if near(ball, p)]
    if len(nearby) != 1 or not nearby[0][2] >= orb_min_sim:
        return False
    x, y = nearby[0][:2]
    if not math.hypot((x-ball[0])*1920, (y-ball[1])*1057) <= 18:
        return False
    return len(route) <= 1 or orb_segment_reaches(route, (x*1920, y*1057), tolerance=18)


def observed_bench_slots(bars):
    from tft_board import bench_slot
    slots = {bench_slot(x) for x, _ in bars}
    return slots if len(slots) == len(bars) and slots <= set(range(9)) else None


def bench_anvil_slots(frame, bars):
    from tft_board import bench_anvils
    return set(bench_anvils(frame, bars))


def confirm_bench_sale(plan, before_bars, x, current, safe, used, *, sent):
    """E may be delayed, ignored, or followed by an immediate refill."""
    from tft_board import bench_slot, roster
    plan.remember_unit((x, None), None)
    slot = bench_slot(x)
    before = observed_bench_slots(before_bars)
    streak = 0
    readings = []
    if not sent:
        readings.append("按鍵未完整送出")
    elif before and slot in before:
        expected = before - {slot}
        for delay in (.28, .15, .15, .15):
            time.sleep(delay)
            if not safe():
                break
            frame = current()
            board, bars = roster(frame)
            slots = observed_bench_slots(bars)
            if not board or plan.collapsed(bars):
                readings.append("畫面切換")
                break
            if slots == expected and (anvils := bench_anvil_slots(frame, bars)) and (
                    slot in anvils or len(bars)+len(anvils) >= 9):
                readings.append("鐵砧占格")
                break
            readings.append(sorted(slots) if slots is not None else "格位重疊")
            streak = streak + 1 if slots == expected else 0
            if streak == 2 and safe() and plan.observe(frame):
                plan.blocked = False
                plan.blocked_reason = ""
                return True
    used.append("SELL_UNCONFIRMED")
    print(f"[賣出覆核] 格號從0起 目標={slot} 原格={before} 讀值={readings} 清除舊名，本回合停止賣出")
    return False


def carousel_refill(stage, level, gold, price, before, capture, guard, engine, *, plan=None):
    """A carousel overflow can take the sold slot before the first sample."""
    from tft_board import canonical, roster
    if not stage.endswith("-5") or not level or gold is None or not price:
        return False
    field, bench = roster(before)
    extra = len(field) - len(plan.population_bars(field)) if plan is not None else 0
    if len(field) != level + extra + 1 or observed_bench_slots(bench) != set(range(9)):
        return False
    try:
        for _ in range(2):
            sample = capture() if guard() else None
            if sample is None or not guard():
                return False
            board, bars = roster(canonical(sample))
            if (len(board) != level + extra or observed_bench_slots(bars) != set(range(9))
                    or (plan is not None and len(plan.population_bars(board)) != level)
                    or match_stage(sample, _hud_reader(engine, "stage_reader")) != stage
                    or not shop_visible(sample, engine)
                    or read_balance(sample, _hud_reader(engine, "digit_reader")) != gold + price):
                return False
    except MatchFrameExpired:
        return False
    return guard()


def bench_tooltip(frame):
    """商店技能說明橫跨候補中央。避免把正常戰鬥、轉場黑幕當成提示框。"""
    if frame.shape[:2] != (1057, 1920):
        return False
    panel = frame[689:780, 670:1250]
    dark = (panel.max(axis=2) < 54).mean()
    text = (panel.min(axis=2) > 135).mean()
    return dark > .65 and text > .003 and frame[689:780, 390:540].mean() > 55


def gold_anvil(frame, bench):
    from tft_board import bench_anvils
    return next((pos for pos,style in bench_anvils(frame, bench).values() if style == "金邊"), None)


def trailing_champion(frame, previous, player):
    """An eye off the ring trailing a moving avatar. Only a reason to pause."""
    if previous is None or player is None or not on_ring(player):
        return
    dx, dy = (player[0]-previous[0])*1280, (player[1]-previous[1])*720
    speed = math.hypot(dx,dy)
    if not 6 <= speed <= 90:
        return
    candidates = []
    for u,v,_ in carousel_badges(frame, include_trailing=True):
        x, y = (u-player[0])*1280, (v-player[1])*720
        distance = math.hypot(x,y)
        radius = math.hypot((u-.5)/.111, (v-.397)/.132)
        if (not .80 <= radius <= 1.2 and 55 <= distance <= 134
                and -(dx*x+dy*y) > .77*speed*distance):
            candidates.append((u,v))
    return candidates[0] if len(candidates) == 1 else None


def draft_icon_id(icons, tile):
    """Negative IDs track an unknown/finished icon within this carousel only."""
    if tile.std() < 22:
        return None
    scores = [float(cv2.matchTemplate(tile, old, cv2.TM_CCOEFF_NORMED)[0,0]) for old in icons]
    hits = [i for i,s in enumerate(scores) if s >= .86]
    if len(hits) == 1:
        return -1-hits[0]
    if hits or max(scores,default=0) >= .72 or len(icons) >= 24:
        return None
    icons.append(tile.copy())
    return -len(icons)


def draft_marker(frame, heading, refs, *, icons=None):
    """Only label an unambiguous item near the tracked angle. No champion inference."""
    from tft_board import COMPONENT_ITEMS
    if refs is None or heading is None:
        return None
    small = cv2.resize(frame, (1280,720), interpolation=cv2.INTER_AREA)
    kinds, nearby = [], []
    for p in carousel_badges(small):
        x,y = round(p[0]*1280), round(p[1]*720)-48
        feat = cv2.resize(small[y-9:y+9,x-9:x+9], (6,6), interpolation=cv2.INTER_AREA).flatten()
        errors = np.abs(refs-feat).mean(1)
        idx = int(errors.argmin())
        kind = idx if idx in COMPONENT_ITEMS and errors[idx] < 29 else None
        if kind is None and icons is not None:
            kind = draft_icon_id(icons,small[y-9:y+9,x-9:x+9])
        kinds.append(kind)
        if abs(delta(angle(p), heading)) < .28:
            nearby.append((kind, p))
    if len(nearby) == 1:
        kind, pos = nearby[0]
        if kind is not None:
            return kind, kinds.count(kind) == 1, pos


def draft_item(frame, heading, refs):
    marker = draft_marker(frame, heading, refs)
    return marker[:2] if marker else (None, False)


def draft_panel_matches(panels, kind, refs, icons):
    """Check the opened panel belongs to the targeted item before keeping a name."""
    from tft_board import COMPONENT_ITEMS
    if kind is None or len(panels) != 2:
        return False
    for panel in panels:
        if panel.shape[:2] != (780,530):
            return False
        tile = panel[502:550,317:365]
        if tile.std() < 22:
            return False
        if kind < 0:
            if -kind > len(icons):
                return False
            ref = icons[-kind-1]
            icon = cv2.resize(tile, (18,18), interpolation=cv2.INTER_AREA)
            if cv2.matchTemplate(icon,ref,cv2.TM_CCOEFF_NORMED)[0,0] < .80:
                return False
        else:
            if refs is None or kind not in COMPONENT_ITEMS or kind >= len(refs):
                return False
            feat = cv2.resize(tile, (6,6), interpolation=cv2.INTER_AREA).flatten()
            errors = np.abs(refs-feat).mean(1)
            if errors.argmin() != kind or errors[kind] >= 29:
                return False
    return True


def draft_speed(old_angle, new_angle, elapsed, fallback):
    """Prefer displacement of the identified icon to the median of other units."""
    if .15 <= elapsed <= 2.4:
        measured = delta(new_angle, old_angle)/elapsed
        if abs(measured) <= .85:
            return measured
    return fallback


def draft_probe(evidence, marker, stamp, omega, refs, capture, click, safe, hue, *, released=False,
                entering=False, approaching=False):
    """Reserve one eye inspection for the actual approach. OCR runs on return."""
    from tft_board import canonical
    # After a long wait the first unit often has left this sector. Allow
    # one replacement near our entry, preserving a separate approach read.
    replace_lost = (not released and not entering and evidence.probes == 1
                    and evidence.first_sent is not None and stamp-evidence.first_sent >= 10.)
    if (not marker or not marker[1] or evidence.approach_probed
            or (evidence.probes and not (released or entering or approaching or replace_lost))
            or evidence.hold or not safe()
            or time.monotonic()-stamp > .45 or evidence.probe is not None):
        return
    kind, _, old = marker
    start = time.monotonic()
    fresh = capture()
    if not safe() or not carousel_visible(fresh):
        return
    player = own_tactician(fresh, hue)
    if player is None or on_ring(player) != (released or entering):
        return
    check = draft_marker(fresh, angle(old)+omega*(start-stamp), refs, icons=evidence.icons)
    if (not check or check[:2] != (kind, True)
            or abs(delta(angle(check[2]), angle(old))) > .35):
        return
    pos = check[2]
    distance = math.hypot((pos[0]-player[0])*1280,(pos[1]-player[1])*720)
    if replace_lost and distance > 140:
        return
    if (released or entering or approaching) and (contact(player, [pos]) or distance > 160):
        return
    h,w = fresh.shape[:2]
    x,y = round(pos[0]*w), round((pos[1]-74/720)*h)
    def valid():
        return safe() and time.monotonic()-start < .14
    if not valid():
        return
    evidence.probes += 1
    evidence.approach_probed = released or entering or approaching
    if not click(x, y, valid):
        return
    old_panel = canonical(fresh)[32:812,1390:].copy()
    panels = []
    for delay in (.06, .09):
        time.sleep(delay)
        if not safe():
            return
        image = capture()
        if not safe() or not carousel_visible(image):
            return
        panels.append(canonical(image)[32:812,1390:].copy())
    # A click on ground or an already-open panel is not a title sample.
    if all(cv2.absdiff(old_panel, panel).mean() >= 9 for panel in panels):
        if draft_panel_matches(panels, kind, refs, evidence.icons):
            # Back-project to the timestamp of the click that selected this marker.
            speed = draft_speed(angle(old), angle(pos), start-stamp, omega)
            evidence.probe = kind, angle(pos)-speed*(start-stamp), stamp, speed, (old_panel, *panels)
            evidence.probe_gap = False
            evidence.panel_state = "已保留面板未證實接觸"
            print(f"[選秀詳情] 保留眼睛位置={(x,y)} 組件={kind} 兩幀裝備相符，待回場比對棋名")
        else:
            evidence.panel_state = "面板裝備覆核失敗"
            print(f"[選秀詳情] 眼睛位置={(x,y)} 組件={kind} 面板裝備無法核對，捨棄棋名")
        if safe() and carousel_visible(capture()) and safe():
            click(round(w*.5), round(h*.12), safe)


def draft_title(panels, plan, engine):
    if not panels:
        return None
    from tft_strategy import clean
    lookup = {clean(name):name for name in plan.stats}
    old, first, second = panels
    def read(panel):
        name = plan.inspect_title_strip(old, panel, engine, lookup)
        if name or panel.shape[:2] != (780,530):
            return name
        # Limit the second OCR pass to the changed title bar above a full HP bar.
        from tft_auto_queue import read_ocr, normalize
        hp = panel[339:354,303:379]
        strip = np.s_[307:336,291:466]
        if (np.mean((hp[:,:,1]>105)&(hp[:,:,2]<75)&(hp[:,:,0]<145)) < .65 or
                cv2.absdiff(old[strip],panel[strip]).mean() < 18):
            return
        gray = cv2.cvtColor(panel[strip],cv2.COLOR_BGR2GRAY)
        mono = cv2.threshold(gray,143,255,cv2.THRESH_BINARY)[1]
        mono = cv2.copyMakeBorder(mono,7,7,7,7,cv2.BORDER_REPLICATE)
        crop = cv2.resize(cv2.cvtColor(mono,cv2.COLOR_GRAY2BGR),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        reader = getattr(engine,"unit_title_reader",engine)
        rows = read_ocr(reader,crop)
        if len(rows) == 1 and rows[0][2] >= .55:
            label = normalize(rows[0][0])
            if rows[0][2] < .65:
                original = cv2.resize(panel[strip],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                check = read_ocr(reader,original)
                if len(check) != 1 or check[0][2] < .65 or normalize(check[0][0]) != label:
                    return
            # Verified glyph confusion on the purple four-cost title only.
            b,g,r = np.median(panel[312:329,370:408],axis=(0,1))
            if label == "歐罹拉" and min(b,r) > g+20 and abs(b-r)<22:
                label = "歐羅拉"
            exact = lookup.get(clean(label))
            if exact:
                return exact
            # Thresholding can drop the first glyph. Only restore it if two
            # colour crops independently read the same complete known name.
            # The outer check also requires agreement across both panel frames.
            if len(label) >= 2 and any(k.endswith(clean(label)) for k in lookup):
                names = []
                for width, pad in ((175, 0), (118, 6)):
                    tile = panel[307:336,291:291+width]
                    if pad:
                        tile = cv2.copyMakeBorder(tile,pad,pad,pad,pad,cv2.BORDER_REPLICATE)
                    words = read_ocr(reader,cv2.resize(tile,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
                    if len(words) != 1 or words[0][2] < .80:
                        return
                    key = clean(normalize(words[0][0]))
                    if key not in lookup or not key.endswith(clean(label)):
                        return
                    names.append(lookup[key])
                if names[0] == names[1]:
                    return names[0]
    name = read(first)
    if name and name == read(second):
        return name


def draft_verdict(target, name, item, gained, worn, *, located, reached):
    """A new champion and a matching component are independent observations."""
    if not located:
        return "未確認：前後棋盤證據不足"
    if not name:
        return "未確認：回場棋名不可讀"
    if not reached or not target:
        return "未確認：無同一目標的選秀棋名"
    if target != name:
        return "未命中：前後棋名不符"
    if item is not None and item < 0:
        return "未確認：棋名相同，非基礎組件缺少獨立覆核"
    if item is None or (gained is None and worn is None):
        return "未確認：缺少組件證據"
    if any(value is not None and value != item for value in (gained, worn)):
        return "未確認：組件證據衝突"
    return "指定棋子命中"


class DraftEvidence:
    """Separate a released click, arrival at its position and the actual return."""
    def __init__(self):
        self.initial = self.arrival = self.pending = self.first_approach = None
        self.pause_used = False
        self.hold = None
        self.probe = None
        self.probes = 0
        self.first_sent = None
        self.approach_probed = False
        self.probe_gap = False
        self.panel_state = "無可驗證面板"
        self.icons = []
        self.return_attempts = 0
        self.proposed = None
        self.reached = None
        self.retry_heading = None
        self.last_orbit = None
        self.last_sample = None

    def moving_follower(self, frame, player, stamp):
        # A player may stop between frame pairs. Verify shared movement of
        # the off-ring eye and avatar across two intervals before holding.
        prior = self.last_sample
        self.last_sample = None
        if self.hold or not on_ring(player) or not (self.pending or self.last_orbit):
            return
        eye = None
        if prior and 0 < stamp-prior[0] <= 1.4:
            _, start, old_eye = prior
            eye = trailing_champion(frame, start, player)
            if eye and old_eye:
                dx, dy = (eye[0]-old_eye[0])*1280, (eye[1]-old_eye[1])*720
                sx, sy = (player[0]-start[0])*1280, (player[1]-start[1])*720
                if math.hypot(dx,dy) >= 12 and math.hypot(dx-sx,dy-sy) <= 35 and dx*sx+dy*sy > 0:
                    return eye
        self.last_sample = stamp, player, eye

    def repeat_orbit(self, player, dest, stamp):
        if not self.last_orbit:
            return False
        start, end, sent = self.last_orbit
        def pixels(a, b):
            return math.hypot((a[0]-b[0])*1280, (a[1]-b[1])*720)
        return stamp-sent < 2.4 and pixels(start, player) < 12 and pixels(end, dest) < 24

    def track_pair(self, first, start, last, end, refs):
        # A marker may repeatedly be obscured on the second image only.
        # Refresh velocity on positive evidence, but only the last frame
        # can release the click guard. Count missing markers once per pair.
        if not self.hold and self.probe and .045 <= end-start <= .85:
            _, observed, when, speed, _ = self.probe
            if 0 < start-when <= 2.4:
                marker = draft_marker(first, observed+speed*(start-when), refs, icons=self.icons)
                if marker is not None and not self.unknown_component(marker, start):
                    self.follow(marker, start, speed)
                    self.probe_gap = False
        return self.track_probe(last, end, refs)

    def receipt_source(self, target, *, merged=False):
        if merged:
            return "疑似自動合星"
        if not self.reached:
            return self.panel_state
        if not target:
            return "接觸面板棋名OCR未確認"
        return "同一目標面板雙幀棋名與回場覆核"

    def unknown_component(self, marker, stamp):
        # A temporary icon ID is not a recognized, conflicting component.
        kind, observed, when, speed, _ = self.probe
        dt = stamp - when
        return (kind >= 0 and marker[0] < 0 and marker[1] and 0 < dt <= 1.2
                and abs(delta(angle(marker[2]), observed+speed*dt)) < .24)

    def track_probe(self, frame, stamp, refs):
        """Refresh the inspected target on the camera clock, even between clicks."""
        if self.hold or not self.probe:
            return
        _, observed, when, speed, _ = self.probe
        dt = stamp-when
        if not 0 < dt <= 2.4:
            self.probe = None
            self.probe_gap = False
            self.panel_state = "目標追蹤逾時"
            return
        marker = draft_marker(frame, observed+speed*dt, refs, icons=self.icons)
        # Keep a brief prediction for matching only, never click it blind.
        if (marker is None or self.unknown_component(marker, stamp)) and dt <= 1.2 and not self.probe_gap:
            self.probe_gap = True
            return observed+speed*dt
        self.probe_gap = False
        self.follow(marker, stamp, speed)
        if self.probe:
            return self.probe[1]

    def follow(self, marker, stamp, omega):
        if not self.probe:
            return
        kind, observed, when, speed, panels = self.probe
        dt = stamp - when
        if (not marker or marker[:2] != (kind, True) or not 0 <= dt <= 2.4
                or abs(delta(angle(marker[2]), observed+speed*dt)) >= .24):
            self.probe = None
            self.panel_state = "目標追蹤遺失" if not marker else "目標裝備或角度衝突"
        else:
            current = angle(marker[2])
            measured = draft_speed(observed, current, dt, speed if dt < .15 else omega)
            self.probe = kind, current, stamp, measured, panels

    def accepts_marker(self, marker, stamp):
        if not self.probe:
            return True
        kind, observed, when, speed, _ = self.probe
        dt = stamp - when
        return bool(not self.probe_gap and marker and marker[:2] == (kind, True)
                    and 0 <= dt <= .55 and abs(delta(angle(marker[2]), observed+speed*dt)) < .24)

    def clicked(self, target, stamp, item, *, heading=None, omega=0., approach=False):
        self.last_orbit = None
        if self.first_sent is None:
            self.first_sent = stamp
        if self.first_approach is None and approach:
            self.first_approach = item
        if self.initial is None and not approach:
            self.initial = item
        self.pending = target, stamp, item
        self.proposed = None
        self.omega = omega
        if self.probe and not self.probe_gap and item[1] and heading is not None:
            kind, observed, when, speed, panels = self.probe
            # Never transfer a title solely because a later unit has the same item.
            dt = stamp - when
            if (item[0] == kind and 0 <= dt <= 2.4
                    and abs(delta(heading, observed + speed*dt)) < .24):
                self.proposed = panels
                self.omega = speed

    def arrive(self, player, stamp, old_heading, units):
        if self.pending is None or player is None:
            return False
        target, sent, item = self.pending
        if not .08 <= stamp-sent <= (2.1 if self.proposed else 1.6):
            return False
        moving = [u for u in units if old_heading is not None
                  and abs(delta(angle(u), old_heading)) < .25 and contact(player, [u])]
        if not contact(player, [target]) and len(moving) != 1:
            return False
        self.pending = None
        heading = angle(moving[0]) if len(moving) == 1 else angle(target)
        self.hold = stamp, heading, item, 0, 0
        self.reached = self.proposed if len(moving) <= 1 else None
        if len(moving) > 1:
            self.panel_state = "接觸重疊，無法確認同一棋"
        if self.arrival is None and item[0] is not None:
            self.arrival = item
        # Report the first lost target separately from the ongoing input hold.
        if (not self.pause_used and old_heading is not None and item[0] is not None
                and not any(abs(delta(angle(u), old_heading)) <= .45 for u in units)):
            self.pause_used = True
            return True
        return False

    def foreign_contact(self, player, stamp, units):
        if not self.pending or player is None or not on_ring(player):
            return False
        target, sent, _ = self.pending
        if not .08 <= stamp-sent <= 1.6:
            return False
        distance = math.hypot((target[0]-player[0])*1280,(target[1]-player[1])*720)
        return distance > 90 and contact(player, units)

    def hold_trailer(self, stamp, trailer):
        # Contact was missed between samples. Never promote a follower to a
        # verified target, or inherit the name of a previously clicked unit.
        self.pending = self.reached = self.proposed = None
        self.panel_state = "僅見跟隨未證實接觸"
        self.omega = 0.
        self.hold = stamp, angle(trailer), (None,False), 0, 0

    def observe_pair(self, first_player, player, stamp, dt, heading, units):
        if self.hold is not None:
            return
        self.arrive(player, stamp, heading, units)
        # Inspecting the panel during entry can outlast the contact window.
        # A stationary pair at the actual destination can stop further input,
        # but cannot establish the identity of the champion that was taken.
        if (self.hold is None and self.pending and self.initial is None
                and first_player and on_ring(player) and .045 <= dt <= .85):
            target, sent, item = self.pending
            def distance(a, b):
                return math.hypot((a[0]-b[0])*1280, (a[1]-b[1])*720)
            if (1.6 < stamp-sent <= 3 and distance(first_player, player) <= 6
                    and max(distance(p, target) for p in (first_player, player)) <= 26):
                self.pending = self.reached = self.proposed = None
                self.hold = stamp, angle(target), item, 0, 0
                self.panel_state = "入圈落點雙幀停留，接觸身分未確認"
        # The first image can catch contact just before the avatar disappears.
        # It can suppress further input, but cannot certify a named pickup.
        if self.hold is None and player is None and first_player is not None:
            self.arrive(first_player, stamp-dt, heading, [])
            self.reached = None
            if self.hold:
                self.panel_state = "僅前幀接觸"

    def after_contact(self, player, stamp, units, verify=None):
        """Do not chase another champion during pickup animation or occlusion."""
        if self.hold is None:
            return
        start, heading, item, misses, seen = self.hold
        dt = stamp - start
        predicted = heading + self.omega * dt
        nearby = [u for u in units if abs(delta(angle(u), predicted)) <= .30]
        if len(nearby) == 1 and on_ring(player):
            misses, seen = 0, seen + 1
        else:
            misses, seen = misses + 1, 0
        self.hold = start, heading, item, misses, seen
        if misses >= 2 or dt >= 2.5 or (dt >= .3 and player is not None and not on_ring(player)
                                        and units and not nearby):
            return "stop"
        if dt >= .8 and seen >= 2 and not contact(player, nearby):
            # A different unit can rotate into the same position after pickup.
            if item[0] is None or not item[1] or not verify or not verify(predicted, self.omega, item):
                return "wait"
            self.hold = None
            self.reached = None
            self.retry_heading = angle(nearby[0])
            return "retry"
        return "wait"

    def reference(self):
        return self.arrival or self.initial or (None, False)

    def receipt_target(self):
        # Keep the original click in diagnostics, but audit the actual contact.
        return self.hold[2] if self.hold else self.reference()


def _same_draft_field(old, current, same_tile):
    if len(old) != len(current):
        return False
    matches = {same_tile(pos, current) for pos in old}
    return None not in matches and len(matches) == len(old)


def draft_departure(previous, stage, slots, board, items, same_tile, *, stable=False):
    """Single-frame losses need corroboration. A verified sale can shrink the bench."""
    board = tuple(board)
    prior = previous[1] if previous and previous[0] == stage else None
    if not board or slots is None:
        return previous if prior else None
    if prior:
        old_slots, old, _ = prior
        if len(old) == len(board)+1:
            matches = {same_tile(pos, old) for pos in board}
            if None not in matches and len(matches) == len(board):
                board = tuple(old)
        if not stable and len(slots) < len(old_slots) and _same_draft_field(old, board, same_tile):
            return previous
    return stage, (set(slots), board, list(items) if items is not None else None)


def draft_bench_stars(frame, bench):
    from tft_board import bench_slot, badge
    if getattr(frame, "shape", ())[:2] != (1057,1920):
        return {}
    return {bench_slot(x): badge(frame[y-10:y+12,x-56:x-33]) for x,y in bench}


def draft_field_stars(frame, board):
    from tft_board import badge
    if getattr(frame, "shape", ())[:2] != (1057,1920):
        return {}
    return {(x,y): badge(frame[y-10:y+12,x-56:x-33]) for x,y in board}


def draft_merge_unit(baseline, stars, frames, same_tile, *, field_stars=None):
    """Locate a likely auto-merge for name inspection only, never award a hit."""
    from tft_board import bench_slot
    if not stars or not draft_complete_field(baseline, frames, False, same_tile):
        return
    old = baseline[0]
    if not old or set(stars) != old or not all(stars.values()):
        return
    found = []
    for board, bench, frame in frames:
        new = observed_bench_slots(bench)
        if not new or not new < old or len(old-new) != 1 or stars[next(iter(old-new))] != 1:
            return
        after = draft_bench_stars(frame, bench)
        changed = [i for i in new if after.get(i) != stars[i]]
        if not changed and field_stars and set(field_stars) == set(baseline[1]):
            current = draft_field_stars(frame, board)
            mapped = {p: current.get(same_tile(p,board)) for p in field_stars}
            upgrades = [p for p in mapped if mapped[p] != field_stars[p]]
            if (not all(field_stars.values()) or len(upgrades) != 1
                    or field_stars[upgrades[0]] != 1 or mapped[upgrades[0]] != 2):
                return
            found.append((True, upgrades[0], old-new))
        elif len(changed) == 1 and stars[changed[0]] == 1 and after.get(changed[0]) == 2:
            found.append((False, changed[0], old-new))
        else:
            return
    if found[0] == found[1]:
        field, key, _ = found[0]
        if field:
            return True, same_tile(key, frames[-1][0])
        return False, next(p for p in frames[-1][1] if bench_slot(p[0]) == key)


class DraftBook:
    """Per-game observations of the home board. Never sample a spinning carousel."""
    def __init__(self):
        self.baseline = self.fallback = self.last = None
        self.stars = {}
        self.field_stars = {}
        self.hues = deque(maxlen=5)
        self.hue = None
        self.hue_frame = None
        self.unsettled = self.vacancy = None

    def purchased(self, stage, frame, plan, expected, *, prior=None, before=None):
        if not stage.endswith("-3"):
            return
        from tft_board import roster
        self.last = self.vacancy = self.fallback = None
        self.unsettled = stage
        board, bench = roster(frame)
        # A last-second purchase may leave no later planning frame. Reuse the
        # shop's first receipt only when a bench change is already visible.
        if prior is not None and prior is not frame and before is not None:
            old = observed_bench_slots(roster(before)[1])
            slots = observed_bench_slots(bench)
            if old is not None and slots and slots != old:
                field, reserves = roster(prior)
                if observed_bench_slots(reserves) == slots:
                    self.observe(stage, prior, field, reserves, plan, bool(field), expected)
        self.observe(stage, frame, board, bench, plan, bool(board and bench), expected)

    def combat_bench(self, stage, frame):
        # A last-second upgrade can consume a reserve just as all bars vanish.
        # Only infer a single vacancy if every other slot is also accounted for.
        if (self.unsettled != stage or not self.baseline or self.baseline[0] != stage
                or frame.shape[:2] != (1057,1920)):
            return
        old = self.baseline[1][0]
        occupied = set()
        for i in range(9):
            x = 408+121*i
            tile = cv2.cvtColor(frame[732:770,x-25:x+25],cv2.COLOR_BGR2GRAY)
            edges = np.mean(cv2.Canny(tile,60,120)>0)
            # Some occupied tiles have a mostly flat lower body. Require
            # corroborating upper-body detail, never infer an empty tile from it.
            occupied_tile = edges > .085 and tile.std() > 20
            if not occupied_tile and edges > .06 and tile.std() > 17:
                upper = cv2.cvtColor(frame[710:732,x-25:x+25],cv2.COLOR_BGR2GRAY)
                occupied_tile = np.mean(cv2.Canny(upper,60,120)>0) > .12 and upper.std() > 16
            if occupied_tile:
                occupied.add(i)
            elif edges > .018 or tile.std() > 19:
                self.vacancy = None
                return
        if occupied < old and len(old)-len(occupied) == 1 and len(occupied) >= 2:
            if self.vacancy and self.vacancy[0] is not frame and self.vacancy[1] == occupied:
                self.fallback = stage, (occupied, (), None)
            self.vacancy = frame, occupied
        else:
            self.vacancy = self.fallback = None

    def observe(self, stage, frame, board, bench, plan, ready, expected=0):
        if self.unsettled == stage and not bench:
            self.combat_bench(stage, frame)
        if self.hue is None and ready and board and self.hue_frame is not frame:
            self.hue_frame = frame
            bars = player_bars(frame)
            if len(bars) == 1:
                hue = bars[0][2]
                self.hues.append(hue)
                if sum(abs(hue-h) <= 3 for h in self.hues) >= 2:
                    self.hue = hue
                    self.hue_frame = None
                    print(f"[選秀定位] {stage} 己方備戰血條色相={hue}")
        if not stage.endswith(("-2", "-3")) or not board:
            self.last = None
            return
        slots = observed_bench_slots(bench)
        if slots is None:
            self.last = None
            return
        # Never count a second read of the same image in the shop loop.
        if self.last and self.last[0] is frame:
            return
        prev = self.last
        ready = ready and len(board) >= (expected or 0)
        items = sorted(k for k,_ in plan.components(frame)) if ready else None
        self.last = frame, stage, slots, tuple(board), ready, items, tuple(bench)
        if not prev or prev[1] != stage or prev[2] != slots:
            return
        key = stage[:-1]
        if not ready or not prev[4]:
            # During a partial field read, only corroborate the previous round's
            # bench. Do not invent a full board or an inventory delta.
            if (stage.endswith("-3") and self.baseline and self.baseline[0] == key+"2"
                    and slots == self.baseline[1][0] and slots):
                self.fallback = stage, (set(slots), (), None)
            return
        if not _same_draft_field(prev[3], board, plan.same_tile):
            return
        prior = self.baseline
        if prior and prior[0] == stage:
            if len(board) < len(prior[1][1]):
                return
        if items != prev[5]:
            items = None
        self.baseline = draft_departure(prior, stage, slots, board, items, plan.same_tile, stable=True)
        current = draft_bench_stars(frame, bench)
        self.stars = current if current == draft_bench_stars(prev[0], prev[6]) else {}
        field = draft_field_stars(frame, board)
        old = draft_field_stars(prev[0], prev[3])
        self.field_stars = field if all(old.get(plan.same_tile(p,prev[3])) == s
                                        for p,s in field.items()) else {}
        self.unsettled = self.vacancy = self.fallback = None

    def needs_second(self, stage, board, bench, same_tile):
        if not stage.endswith(("-2", "-3")) or not board:
            return False
        if not self.baseline or self.baseline[0] != stage:
            return True
        slots, old, items = self.baseline[1]
        return (items is None or not self.last or items != self.last[5] or slots != observed_bench_slots(bench)
                or not _same_draft_field(old, board, same_tile))

    def freeze(self, stage):
        source = stage[:-1]+"3"
        self.last = None
        if self.unsettled == source:
            self.vacancy = None
            if self.fallback and self.fallback[0] == source:
                return self.fallback[1], source+"交易後雙幀空格，僅查棋名"
            return None, "最後交易後未取得穩定快照"
        if self.baseline and self.baseline[0] == source:
            return self.baseline[1], source+"雙幀"
        if self.fallback and self.fallback[0] == source:
            return self.fallback[1], source+"候補雙幀與上回合一致"
        return None, "缺少同階段穩定快照"


def draft_new_unit(baseline, frames, same_tile):
    """Return a single stable addition, including full-bench overflow to the field."""
    from tft_board import bench_slot
    if baseline is None or len(frames) != 2:
        return
    slots, field, _ = baseline
    if slots is None:
        return
    def match_field(old, current):
        """Match stable board bars with a wider tolerance during carousel return."""
        remaining = list(current)
        matched = []
        for pos in old:
            exact = [q for q in remaining if same_tile(pos, [q]) is not None]
            if exact:
                q = min(exact, key=lambda x: abs(x[0]-pos[0])+abs(x[1]-pos[1]))
            else:
                nearby = [q for q in remaining
                          if abs(q[0]-pos[0]) <= 52 and abs(q[1]-pos[1]) <= 52]
                if len(nearby) != 1:
                    return None, None
                q = nearby[0]
            remaining.remove(q)
            matched.append(q)
        return matched, remaining

    added = []
    for board, bench, _ in frames:
        current_slots = observed_bench_slots(bench)
        if current_slots is None:
            return
        # With one occluded field bar, a stable new bench slot can still be
        # inspected. An incomplete board is never enough to credit a hit.
        if ((not field or len(board) in (len(field), len(field)-1)) and board
                and slots < current_slots and len(current_slots) == len(slots)+1):
            added.append((False, next(p for p in bench if bench_slot(p[0]) not in slots)))
        elif field and len(board) == len(field)+1 and slots == current_slots:
            stable, extra = match_field(field, board)
            if stable is None or len(extra) != 1:
                return
            added.append((True, extra[0]))
        else:
            return
    if len(frames[0][0]) != len(frames[1][0]) or added[0][0] != added[1][0]:
        return
    if not added[0][0]:
        if bench_slot(added[0][1][0]) == bench_slot(added[1][1][0]):
            return added[1]
    elif same_tile(added[0][1], [added[1][1]]) is not None:
        return added[1]


def draft_complete_field(baseline, frames, field, same_tile):
    if not baseline or not baseline[1] or len(frames) != 2:
        return False
    before = baseline[1]
    for current, _, _ in frames:
        if len(current) != len(before) + int(field):
            return False
        # A field addition already passed the one-to-one overflow check.
        if not field and not _same_draft_field(before, current, same_tile):
            return False
    return True


def draft_inventory_gain(before, frames):
    """Report an observed component independently of any intended target."""
    from collections import Counter
    if before is None or len(frames) != 2:
        return None
    prior = Counter(before)
    a,b = map(Counter, frames)
    if a != b or prior - a or sum(a.values()) != sum(prior.values()) + 1:
        return None
    return next(iter(a - prior))


def carousel_return_frames(frame, capture, safe, roster, preparation, *, observations=None):
    """回場黑幕或棋子尚未載入時，限時等兩幀場上與候補一致，期間不送出輸入。"""
    last = None
    for i in range(6):
        if i:
            time.sleep(.15)
            if not safe():
                break
            frame = capture()
        if frame is None or not safe():
            break
        units, bars = roster(frame)
        slots = observed_bench_slots(bars)
        if not units or slots is None or not preparation(frame):
            last = None
            continue
        if observations is not None:
            observations.append((units, bars, frame))
            del observations[:-2]
        if last == (slots, len(units)):
            return last[0], slots, len(units)
        last = slots, len(units)
    return None, None, None


def carousel_receipt(before, first, second):
    if before is None or first is None or first != second:
        return "前後格位證據不足"
    if len(before) == 9:
        return "出發前滿席，無法由候補判定"
    if before < first and len(first) == len(before)+1:
        return f"候補淨增一格（第{next(iter(first-before))+1}格），來源未確認"
    if before < first:
        return f"未見單一穩定新增格，新增候選={sorted(slot+1 for slot in first-before)}，來源未確認"
    return "未見單一穩定新增格"


def isolated_orb_change(ball, scans, threshold):
    """Other balls may remain, but none may appear, vanish or trade places."""
    before, fresh, after, confirm = scans
    near = OrbSpace.near
    if not all(loot_target_present(ball, scan, near, threshold) for scan in (before, fresh)):
        return False
    others = [p for p in before if not near(ball, p)]
    for scan in ([p for p in fresh if not near(ball, p)], after, confirm):
        if (len(scan) != len(others) or any(near(ball,p) for p in scan)
                or not all(loot_target_present(p, scan, near, threshold) for p in others)
                or not all(loot_target_present(p, others, near, threshold) for p in scan)):
            return False
    return True


def orb_reward_delta(frames, plan, next_clear=None):
    """Require two stable observations on each side of an isolated pickup."""
    from collections import Counter
    from tft_board import roster, preparation, COMPONENT_ITEMS
    if len(frames) != 4 or len({id(f) for f in frames}) != 4:
        return
    def read(img, reference=None):
        if img is None or not preparation(img):
            return
        field, bench = roster(img)
        slots = observed_bench_slots(bench)
        if (not field or slots is None or plan.collapsed(bench)
                or (reference is not None and not _same_draft_field(reference, field, plan.same_tile))):
            return
        return field, slots, sorted(k for k,_ in plan.components(img))

    readings = []
    for img in frames:
        row = read(img, readings[0][0] if readings else None)
        if row is None:
            return
        readings.append(row)
    a,b,c,d = readings
    if a[1:] != b[1:]:
        return
    if c[1:] != d[1:]:
        # A reward can arrive between the disappearance frames. Only check
        # a pure addition, with no intervening input or other loot change.
        if (next_clear is None or c[1:] != b[1:] or not b[1] <= d[1]
                or Counter(b[2])-Counter(d[2])):
            return
        extra = next_clear()
        if extra is None or any(extra is f for f in frames):
            return
        last = read(extra, a[0])
        if last is None or last[1:] != d[1:]:
            return
        frames = (*frames,extra)
        c = d
    prior, current = Counter(a[2]), Counter(c[2])
    if prior-current or not a[1] <= c[1]:
        return
    gains = ["散件新增=" + COMPONENT_ITEMS[k] for k in (current-prior).elements()
             if k in COMPONENT_ITEMS]
    added = c[1]-a[1]
    if added and not any(added & bench_anvil_slots(img, roster(img)[1]) for img in frames):
        gains.extend(f"候補新增第{slot+1}格" for slot in sorted(added))
    return "、".join(gains) or None


def pve_orb_component(frames, plan, stage, next_clear):
    """An empty bench HUD during PvE cannot prove a new unit, but the item tray stays visible."""
    from tft_board import roster, COMPONENT_ITEMS
    if (not (stage.startswith("1-") or stage.endswith("-7")) or len(frames) != 4
            or len({id(f) for f in frames}) != 4):
        return
    first, fresh, after, confirm = frames
    field, bench = roster(first)
    if not field or bench:
        return

    def tray(img):
        current, reserve = roster(img)
        if not reserve and _same_draft_field(field, current, plan.same_tile):
            return {point: k for k,point in plan.components(img)}

    prior = tray(first)
    final = tray(confirm)
    if (prior is None or not final or prior != tray(fresh)
            or len(final) != len(prior)+1 or not prior.items() <= final.items()):
        return
    (x,y), kind = next(iter(final.items()-prior.items()))
    if kind not in COMPONENT_ITEMS:
        return
    tile = np.s_[y-15:y+15,x-15:x+15]
    # A missed classification of an existing icon is not an empty slot.
    if any(img[tile].max(axis=2).mean() >= 24 for img in (first, fresh)):
        return
    observed = tray(after)
    if observed == final:
        other = after
    elif observed == prior:
        # The item may arrive between the two disappearance samples. Read
        # only this positive candidate again, before any subsequent input.
        other = next_clear()
        if other is None or any(other is frame for frame in frames) or tray(other) != final:
            return
    else:
        return
    if cv2.absdiff(other[tile],confirm[tile]).mean() <= 8:
        return "野怪雙幀散件新增=" + COMPONENT_ITEMS[kind]


class OrbSpace:
    """限當回合。記住受阻的球供比對，永遠從新幀選取落點。"""
    def __init__(self, stage):
        self.threshold = 0.0 if stage.startswith("1-") or stage.endswith("-7") else .62
        self.blocked = self.retry = None
        self.retry_slots = None
        self.weak_reads = 0
        self.serviced = []
        self.evidence = {}

    def located(self, ball, *, slots=None, confidence=None):
        key = (round(ball[0]*1920), round(ball[1]*1057))
        self.evidence[key] = {
            "located": True, "route": False, "disappear": 0,
            "reward": False, "slots": None if slots is None else len(slots),
            "confidence": confidence,
        }
        return key

    def routed(self, ball, route, sent=None):
        key = (round(ball[0]*1920), round(ball[1]*1057))
        row = self.evidence.setdefault(key, {"located": True, "route": False,
                                              "disappear": 0, "reward": False})
        total = len(route or ())
        row["route_points"] = total if sent is None else sent
        row["planned_points"] = total
        row["route"] = total > 0 and row["route_points"] == total
        return key

    def disappeared(self, ball, *, same_stage, confirmed):
        key = (round(ball[0]*1920), round(ball[1]*1057))
        row = self.evidence.setdefault(key, {"located": True, "route": False,
                                              "disappear": 0, "reward": False})
        row["disappear"] = 2 if same_stage and confirmed else 0
        row["disappear_confirmed"] = row["route"] and row["disappear"] >= 2
        return row["disappear_confirmed"]

    def reward(self, ball, gained=None):
        key = (round(ball[0]*1920), round(ball[1]*1057))
        row = self.evidence.setdefault(key, {"located": True, "route": False,
                                              "disappear": 0, "reward": False})
        row["reward"] = gained if gained is not None else True
        return row["reward"]

    def completed_route_near(self, ball):
        return any(row["route"] and math.hypot(ball[0]*1920-x, ball[1]*1057-y) <= 18
                   for (x,y), row in self.evidence.items())

    def finish_pickup(self, ball, attempts, visible, bridge, episode_id, reason=None):
        row = self.evidence_summary(ball)
        if row.get("disappear") == 2:
            outcome = "成功" if row["reward"] else "未確認"
        elif attempts < 2 or (self.blocked is not None and self.near(self.blocked, ball)):
            return  # retry or full-bench handoff, not an episode boundary
        else:
            outcome = "失敗" if visible and row.get("route") else "未確認"
            reason = "重試耗盡原球仍在" if outcome == "失敗" else "缺少同回合完整路徑或原球證據"
        if bridge is not None and not bridge.record_orb_episode(
                outcome == "成功", episode_id=episode_id, flow_finished=True):
            return
        print(f"[晶球結算] {episode_id} 結果={outcome} 來源={reason or row.get('reward') or '僅消失'} 證據={row}")
        return outcome

    def evidence_summary(self, ball):
        key = (round(ball[0]*1920), round(ball[1]*1057))
        return dict(self.evidence.get(key, {}))

    @staticmethod
    def near(a, b):
        return abs(a[0]-b[0]) < .026 and abs(a[1]-b[1]) < .046

    @staticmethod
    def occupied(frame, bars):
        slots = observed_bench_slots(bars)
        if slots is not None and frame is not None and len(slots)<9:
            slots |= bench_anvil_slots(frame, bars)
        return slots

    def observe_stuck(self, ball, bars, candidates, frame=None):
        if (self.blocked is not None or any(self.near(ball, p) for p in self.serviced)
                or self.occupied(frame, bars) != set(range(9))
                or not loot_target_present(ball, candidates, self.near, self.threshold)):
            return False
        self.blocked = ball
        return True

    def still_blocked(self, frame, bars, detector):
        if self.blocked is None:
            return False
        if (self.occupied(frame, bars) == set(range(9))
                and loot_target_present(self.blocked, detector.find(frame), self.near, self.threshold)):
            return True
        self.blocked = None
        return False

    def sale_candidate(self, before, after, detector, excluded):
        """A shop-first sale may precede the first loot scan of this round."""
        if self.blocked or self.retry or not detector:
            return False
        from tft_board import roster
        if (self.occupied(before, roster(before)[1]) != set(range(9))
                or len(self.occupied(after, roster(after)[1]) or ()) != 8):
            return False
        old, new = detector.find(before), detector.find(after)
        for ball in old:
            if (ball[2] >= .62 and not any(self.near(ball, p) for p in excluded)
                    and loot_target_present(ball, old, self.near, .62)
                    and loot_target_present(ball, new, self.near, .62)
                    and not any(self.near(ball, p) for p in self.serviced)):
                self.blocked = ball
                return True
        return False

    def released(self, turns, slots=None, *, review_shop_for=None):
        self.retry, self.blocked = self.blocked, None
        self.retry_slots = slots
        self.weak_reads = 0
        self.serviced.append(self.retry)
        # Preserve the purchase review, but take() must leave the vacancy for
        # the original ball until its fresh lookup has completed.
        if review_shop_for:
            turns.review_purchase(review_shop_for)
        else:
            turns.pending = False

    def after_purchase(self, before, after, turns):
        """A verified merge can free space just like a sale. Recheck on the next frame."""
        from tft_board import roster
        if self.blocked is None:
            return False
        field, bars = roster(after)
        slots = self.occupied(after, bars)
        if (not field or slots is None or len(slots) not in (7,8)
                or self.occupied(before, roster(before)[1]) != set(range(9))):
            return False
        self.released(turns, slots)
        return True

    def take_retry(self, candidates, bars, frame=None):
        target, self.retry = self.retry, None
        slots = self.occupied(frame, bars)
        if target is None or slots is None:
            return None
        if self.retry_slots is not None and slots != self.retry_slots:
            return None
        if self.retry_slots is None and len(slots) != 8:
            return None
        nearby = [p for p in candidates if self.near(target, p)]
        if loot_target_present(target, nearby, self.near, self.threshold):
            return nearby[0]
        # A brief occlusion may invalidate the first sample after pressing E.
        # Only re-observe a unique, weak candidate at the same location.
        if self.weak_reads < 2 and loot_target_present(target, nearby, self.near, 0.):
            self.retry = target
            self.weak_reads += 1
        return None


def follow_loot_route(route, kind, ball, stage, *, current, safe, can_collect, detect,
                      near, screen, engine, orb_min_sim):
    """Return the number of clicks actually sent, including partial crossings."""
    sent = 0
    for i, point in enumerate(route):
        if i:
            time.sleep(.85)
        if not safe():
            break
        sampled_at = time.monotonic()
        fresh = current()
        if not can_collect(fresh):
            break
        if not loot_target_present(ball, detect(fresh), near, orb_min_sim, route):
            if kind == "晶球":
                print(f"[晶球覆核] {stage} 第{i+1}點原球無法定位，停止路徑")
            break
        if kind == "晶球" or engine is not None:
            try:
                observed = match_stage(fresh, engine)
            except MatchFrameExpired:
                print(f"[{kind}覆核] {stage} 第{i+1}點回合辨識中止")
                break
            if observed != stage or (kind == "晶球" and orb_point_blocked(fresh, point)):
                print(f"[{kind}覆核] {stage} 第{i+1}點受阻或回合不符，停止路徑")
                break
        # OCR 或偵測拖慢時重新取樣。舊回合列逐像素未變才可沿用剛讀到的回合。
        if time.monotonic() - sampled_at > .35:
            if not safe():
                break
            sampled_at = time.monotonic()
            latest = current()
            h, w = fresh.shape[:2]
            strip = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
            if (latest is None or latest.shape != fresh.shape or not can_collect(latest)
                    or not np.array_equal(latest[strip], fresh[strip])
                    or not loot_target_present(ball, detect(latest), near, orb_min_sim, route)
                    or (kind == "晶球" and orb_point_blocked(latest, point))
                    or time.monotonic() - sampled_at > .35):
                print(f"[{kind}覆核] {stage} 第{i+1}點畫面過期，末幀未確認")
                break
        if not safe() or not move_and_click(*screen(*point), right=True, guard=safe):
            break
        sent += 1
        print(f"[{kind}] 己方場地 {stage} 路徑點 {point}")
    return sent


def swap_drag_points(bench, field, *, retry=False):
    """補拖只調整同一格落點，避免第一次點到角色腳下的備戰席邊界。"""
    bx, by = bench
    fx, fy = field
    return (bx, bench_grab_y(by)), (fx, fy + (48 if retry else 62))


def unchanged_shop_buttons(reference, sample):
    """Compare both already verified button labels without the changing XP bar."""
    h, w = reference.shape[:2]
    for top, bottom in ((.852, .895), (.935, .978)):
        roi = np.s_[int(h*top):int(h*bottom), int(w*.15):int(w*.215)]
        tile = reference[roi]
        if (not tile.size or not np.array_equal(tile, sample[roi])
                or np.count_nonzero(tile.min(axis=2) >= 155) < tile.shape[0]*tile.shape[1]*.01):
            return False
    return True


def board_hud_matches(reference, sample, stage, engine, *, shop_confirmed=True, leveling=False):
    """只沿用同一備戰期已確認且像素完全相同的 HUD，變動區域重新辨識。"""
    if not stage or sample is None or sample.shape != reference.shape:
        return False
    h, w = sample.shape[:2]
    strip = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    shop = np.s_[int(.805*h):, int(.145*w):int(.25*w)]
    if not np.array_equal(reference[strip], sample[strip]) and match_stage(
            sample, getattr(engine, "stage_reader", engine)) != stage:
        return False
    return (shop_confirmed and (np.array_equal(reference[shop], sample[shop])
            or (leveling and unchanged_shop_buttons(reference, sample)))) or shop_visible(sample, engine)


def bench_grab_y(bar_y):
    """首拖和補拖都沿用候補右鍵認名的棋身高度。"""
    return bar_y + (62 if bar_y < 675 else 48)


def drag_unit(x1: int, y1: int, x2: int, y2: int, guard=lambda: True, *, bench_retry=False, steps=12,
              check_cursor=False):
    if not guard():
        return False
    user32.SetCursorPos(int(x1), int(y1))
    time.sleep(0.09)
    if not guard():
        return False
    if bench_retry or check_cursor:
        cursor = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(cursor)) or (cursor.x, cursor.y) != (x1, y1):
            return False
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    try:
        time.sleep(.20 if bench_retry else .11)
        for step in range(1, steps + 1):
            if not guard():
                return False
            user32.SetCursorPos(round(x1+(x2-x1)*step/steps), round(y1+(y2-y1)*step/steps))
            time.sleep(.035 if bench_retry else .024)
        time.sleep(.10)
        if (bench_retry or check_cursor) and (not guard() or not user32.GetCursorPos(ctypes.byref(cursor))
                                             or (cursor.x, cursor.y) != (x2, y2)):
            return False
    finally:
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    return True


# =========================
# 1. RapidOCR 與攻略庫防汙染把關器
# =========================
def extract_ocr_text(ocr_engine, crop_bgr) -> str:
    return " ".join(text for text, _, score in read_ocr(ocr_engine, crop_bgr) if score >= 0.55)


def _clean_kw(raw) -> str:
    s = re.sub(r"[\s·•\-_—:：,，。/]+", "", normalize(raw or ""))
    # 過濾單字元雜訊，避免 OCR 誤匹配汙染感官輸入
    return s if len(s) >= 2 else ""


TIER_ORDER = {"S": 0, "A": 1, "B": 2, "C": 3}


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

    def match_shop(self, shop_names: list, owned_names=None, stage=None) -> list:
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

            if stage is not None:
                # 實戰定陣：綜合實際持有棋子（加權 2 倍）與商店進牌，2-5 前不鎖低強度 C 陣
                owned_clean = [_clean_kw(x) for x in (owned_names or ()) if x]
                owned_core_hits = [
                    sum(txt in comp["core"] for txt in owned_clean if txt)
                    for comp in self.comps
                ]
                combined = [
                    self.comp_scores[i] + 2 * owned_core_hits[i]
                    for i in range(len(self.comps))
                ]
                early_stage = str(stage).startswith("1-") or str(stage) in ("2-1", "2-2", "2-3")
                eligible = [
                    i for i in range(len(self.comps))
                    if TIER_ORDER.get(self.comps[i].get("tier"), 9) <= 1 or (not early_stage and owned_core_hits[i] >= 2)
                ] or list(range(len(self.comps)))
                best_overall = max(
                    eligible,
                    key=lambda i: (combined[i], owned_core_hits[i], -TIER_ORDER.get(self.comps[i].get("tier"), 9), -i),
                )
                can_lock = (
                    (not str(stage).startswith("1-"))
                    and (
                        owned_core_hits[best_overall] >= 2
                        or (combined[best_overall] >= 4 and not early_stage)
                        or (str(stage) >= "2-5" and combined[best_overall] >= 2)
                    )
                )
                if can_lock:
                    self.locked_idx = best_overall
                    c = self.comps[best_overall]
                    print(
                        f"[META] 已依持有+進牌鎖定單一陣容：[{c['tier']}] {c['name']}"
                        f"（持有核心 {owned_core_hits[best_overall]} / 累計分 {combined[best_overall]} / 目標牌 {len(c['keywords'])} 隻）"
                    )
                    target_idx = best_overall
                else:
                    target_idx = None
            else:
                best_overall = max(
                    range(len(self.comps)),
                    key=lambda i: (self.comp_scores[i], -TIER_ORDER.get(self.comps[i].get("tier"), 9), -i),
                )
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
        kc = self._encode(pn)
        self.last_kc = kc

        # 教練偏置隨步數指數遞減，避免永遠依賴攻略
        coach_weight = max(0.0, 0.65 * math.exp(-self.steps / 180.0))
        raw_mbon = self.W_kc_mbon @ kc
        logits = (raw_mbon + coach_weight * coach_bias).masked_fill(~valid_mask, -1e4)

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

        return action_id, self._readout(pn, kc, raw_mbon)

    def _encode(self, pn):
        kc_raw = torch.relu(self.W_pn_kc @ pn)
        kc = torch.zeros_like(kc_raw)
        top_values, top_idx = torch.topk(kc_raw, self.k_active)
        kc[top_idx] = top_values
        return kc / (torch.linalg.vector_norm(kc) + 1e-6)

    def _readout(self, pn, kc, logits):
        self.last_activity = measured_activity("Fly V3",pn.device,(pn,kc,logits))
        pn_vis = (pn.reshape(8, 3).amax(dim=1) * 1.15).clamp(0.12, 1.0)
        kc_groups = (kc.reshape(8, -1).amax(dim=1) * 5.2).clamp(0.10, 1.0)
        mbon_norm = ((logits - logits.min()) / (logits.max() - logits.min() + 1e-6)).clamp(0.10, 1.0)
        return torch.cat([pn_vis, kc_groups, mbon_norm[:8]]).cpu().tolist()

    def commit(self, action_id: int):
        """動作確實送出後才寫入 eligibility（獨立版一般連戰使用）。"""
        kc = getattr(self, "last_kc", None)
        if kc is None:
            return
        self.eligibility *= 0.72
        self.eligibility[int(action_id)] += kc
        self.steps += 1

    def activity(self, pn: np.ndarray) -> list:
        """不抽樣、不記錄的純讀出，供儀表板顯示非決策畫面的真實神經活化。"""
        with torch.no_grad():
            pn = torch.as_tensor(pn, dtype=torch.float32, device=self.device)
            kc = self._encode(pn)
            return self._readout(pn, kc, self.W_kc_mbon @ kc)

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
def extract_yolo_detections(res, input_size=YOLO_INPUT_SIZE, frame_for_teams=None, team_corrector=None):
    """解析 YOLO 偵測框；保留 dets 的 3-tuple 格式，同時產出歸一化外框供 FLYLOCK 同步繪製。"""
    dets = {
        "augment_card": [], "carousel_unit": [], "enemy_unit": [],
        "item_component": [], "my_unit": [], "loot_orb": [],
    }
    raw_records = []
    for b in res.boxes:
        name = res.names[int(b.cls[0])]
        if name in dets:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0])
            cx = ((x1 + x2) * 0.5) / input_size
            cy = ((y1 + y2) * 0.5) / input_size
            entry = (cx, cy, conf)
            dets[name].append(entry)
            raw_records.append((x1 / input_size, y1 / input_size, x2 / input_size, y2 / input_size, name, conf, entry))

    if frame_for_teams is not None and team_corrector is not None:
        team_corrector(frame_for_teams, dets)

    my_ids = {id(item) for item in dets["my_unit"]}
    enemy_ids = {id(item) for item in dets["enemy_unit"]}
    norm_boxes = []
    for x1_n, y1_n, x2_n, y2_n, name, conf, entry in raw_records:
        final_name = name
        if name in ("my_unit", "enemy_unit"):
            if id(entry) in my_ids:
                final_name = "my_unit"
            elif id(entry) in enemy_ids:
                final_name = "enemy_unit"
        norm_boxes.append([round(x1_n, 4), round(y1_n, 4), round(x2_n, 4), round(y2_n, 4), final_name, round(conf, 3)])
    counts = {k: len(v) for k, v in dets.items() if v}
    return dets, norm_boxes, counts


def push_flylock(action_code: str, action_label: str, neural_24: list, hp, gold, gen: int, fly_id: int,
                 *, controlling=False, lobby_buttons=None, capture_region=None, boxes=None, detections=None,
                 yolo_loaded=True, think=None, activity=None):
    payload = {
        "action": action_code,
        "action_label": action_label,
        "neural": [round(float(v), 3) for v in neural_24],
        "activity": activity,
        "sent_ns": time.monotonic_ns(),
        "hp": int(hp) if hp is not None else None,
        "gold": int(gold) if gold is not None else None,
        "gen": int(gen),
        "fly_id": int(fly_id),
        "controlling": controlling,
        "lobby_buttons": lobby_buttons or {},
        "yolo_loaded": bool(yolo_loaded),
    }
    if think is not None:
        payload["think"] = think
    if capture_region is not None:
        payload["capture_region"] = {
            "left": int(capture_region["left"]),
            "top": int(capture_region["top"]),
            "width": int(capture_region["width"]),
            "height": int(capture_region["height"]),
        }
    if boxes is not None:
        payload["boxes"] = boxes
    if detections is not None:
        payload["detections"] = detections

    def _send():
        try:
            requests.post(FLYLOCK_URL, json=payload, timeout=1.0)
        except Exception:
            pass

    threading.Thread(target=_send, daemon=True).start()


def single_hp_badge(frame):
    """Recover a lone 1 which the narrow HUD text detector can discard."""
    h,w = frame.shape[:2]
    if w < 1280 or not 1.74 <= w/h <= 1.84:
        return False
    # The local player's dark badge has a gold rim. Other players' digits
    # are smaller and farther right. Normalize only this small vertical strip.
    strip = frame[round(.145*h):round(.765*h), round(w*2368/2560):round(w*2448/2560)]
    roi = cv2.resize(strip,(80,893),interpolation=cv2.INTER_LINEAR)
    white = cv2.inRange(roi,(175,175,175),(255,255,255))
    hits = 0
    for x,y,bw,bh,n in cv2.connectedComponentsWithStats(white)[2][1:]:
        if not (7 <= bw <= 12 and 19 <= bh <= 23 and abs(x+bw/2-40) <= 2 and 20 <= y <= 850):
            continue
        glyph = cv2.resize(white[y:y+bh,x:x+bw],(9,21),interpolation=cv2.INTER_NEAREST)>0
        if (glyph[7:19,4:8].mean() < .72 or glyph[8:18,:3].any()
                or not glyph[3:7,:3].any() or glyph[:2,:3].any()):
            continue
        # Reject a 1 in a multi-digit number and overlays without the badge.
        if (roi[y:y+bh,19:32].max(2).mean() > 52 or roi[y:y+bh,49:63].max(2).mean() > 52):
            continue
        def gold_band(top):
            b,g,r = cv2.split(roi[top:top+7,20:62].astype(np.int16))
            return ((r > 100) & (r > g+10) & (g > b+25)).mean(1).max() > .8
        if gold_band(y-16) and gold_band(y+bh+8):
            hits += 1
    return hits == 1


def parse_shop_and_hud(frame_bgr, ocr_engine, prev_hp, prev_gold, *, read_shop=True):
    h, w = frame_bgr.shape[:2]
    shop_names = [""] * 5

    sc = _ocr_scale(w)

    def crop(x1, y1, x2, y2):
        area = frame_bgr[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        return cv2.resize(area, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)

    # 現有 1280×720 原始圖是等比例縮放自 2K；文字位於每格底端。
    gold = prev_gold
    if read_shop:
        read_title = getattr(ocr_engine, "__dict__", {}).get("shop_title")
        for i in range(5):
            left = 0.250 + 0.105 * i
            tile = crop(left, 0.958, left + 0.082, 0.999)
            shop_names[i] = read_title(i,tile) if read_title else normalize(extract_ocr_text(ocr_engine,tile))
        gold_text = extract_ocr_text(_hud_reader(ocr_engine, "balance_reader"),
                                     crop(0.493, 0.812, 0.519, 0.851)).strip()
        gold = int(gold_text) if gold_text.isdecimal() and int(gold_text) <= 999 else prev_gold

    # 自身血量徽章會隨排行榜位置改變，但比對手的數字更靠左、字體更大。
    hp_area = crop(0.925, 0.145, 0.954, 0.765)
    hp_candidates = []
    for text, box, score in read_ocr(_hud_reader(ocr_engine, "hp_reader"), hp_area):
        points = box.reshape(-1, 2)
        center_x = points[:, 0].mean()
        height = np.ptp(points[:, 1])
        if text.isdigit() and 0 <= int(text) <= 100 and score >= 0.70 and center_x < hp_area.shape[1] * 0.80 and height >= h * 0.018 * sc:
            hp_candidates.append(int(text))
    hp = hp_candidates[0] if len(hp_candidates) == 1 else prev_hp
    if not hp_candidates and (prev_hp is None or prev_hp > 1) and single_hp_badge(frame_bgr):
        hp = 1

    return shop_names, hp, gold


def read_stage_hud(frame, engine, hp, shop_open):
    # 關店幀原本讀完五張卡與金幣後立即清空。只保留相同的血量辨識。
    return parse_shop_and_hud(frame, engine, hp, None, read_shop=shop_open)


def read_burst_hud(frame, engine, stage, hp):
    """連發後的下一次讀取必須同回合且商店仍開啟。逾時不回傳部分資料。"""
    try:
        if match_stage(frame, engine) == stage and shop_visible(frame, engine):
            return parse_shop_and_hud(frame, engine, hp, None)
    except MatchFrameExpired:
        return None


def shop_round_box(frame, roi, stage, engine):
    """原尺寸補讀。回合可能拆成「1」與「-4」，只合併緊鄰且同列的完整讀值。"""
    parts = []
    for raw, box, score in read_ocr(engine, frame[roi]):
        text = raw.strip().replace("－", "-")
        if not re.fullmatch(r"[0-9-]+", text):
            continue
        if score < .85 or box is None:
            return None
        x, y, w, h = cv2.boundingRect(np.asarray(box, dtype=np.float32).reshape(-1, 2))
        if h < 5 or w < 2 or y < 0 or y+h > frame[roi].shape[0]:
            return None
        parts.append((x, y, w, h, text))
    parts.sort()
    if not 1 <= len(parts) <= 3 or "".join(p[4] for p in parts) != stage:
        return None
    for (x, y, w, h, _), (u, v, a, b, _) in zip(parts, parts[1:]):
        if (abs(y+h/2-v-b/2) > .3*max(h, b)
                or not -.5*min(w, a) <= u-x-w <= .45*max(h, b)):
            return None
    left = min(p[0] for p in parts)
    right = max(p[0]+p[2] for p in parts)
    if left < 0 or right > frame[roi].shape[1]:
        return None
    return np.s_[roi[0], roi[1].start+max(0, left-4):roi[1].start+right+4]


def shop_text_boxes(frame, roi, labels, engine, *, native=False, rows=None):
    """只收同一區內完整、唯一的文字。兩個商店按鈕分別定位，不跨格搜尋。"""
    tile = frame[roi]
    sc = 1 if native else _ocr_scale(frame.shape[1])
    if rows is None:
        rows = read_ocr(engine, tile if native else cv2.resize(tile, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC))
    if len(labels) == 1 and not native and not rows:
        # 只在放大圖零框時回到原尺寸，不能藉此忽略不同棋名或重複文字。
        return shop_text_boxes(frame, roi, labels, engine, native=True)
    if len(labels) == 2:
        counts = [sum(p >= .75 and normalize(t) == label for t, _, p in rows) for label in labels]
        if max(counts) > 1:
            return ()
        if not native and min(counts) == 0:
            # 放大圖漏字時整組回到原尺寸，不能拼接不同尺寸的兩個按鈕。
            return shop_text_boxes(frame, roi, labels, engine, native=True)
    if len(labels) == 1 and any(p >= .55 and normalize(t) != normalize(labels[0]) for t, _, p in rows):
        return ()
    boxes = []
    for label in labels:
        hits = [box for text, box, score in rows if score >= .80 and normalize(text) == normalize(label)]
        if len(hits) != 1 or hits[0] is None:
            return ()
        points = np.asarray(hits[0], dtype=np.float32).reshape(-1, 2) / sc
        x, y, w, h = cv2.boundingRect(points)
        if h < 6 or w < 6 or x < 0 or y < 0 or x+w > tile.shape[1] or y+h > tile.shape[0]:
            return ()
        x += roi[1].start
        y += roi[0].start
        if len(labels) == 2 and (y+h/2 < .935*len(frame)) != (label == "購買經驗值"):
            return ()
        boxes.append(np.s_[y-3:y+h+3, x-4:x+w+4])
    return boxes


def shop_button_strokes(a, b, boxes):
    return len(boxes) == 2 and _shop_label_strokes(a, b, boxes)


def _shop_label_strokes(a, b, boxes):
    """先定位完整文字，再要求所有亮字筆畫對齊。"""
    if not boxes:
        return False
    for box in boxes:
        old, new = (cv2.cvtColor(img[box], cv2.COLOR_BGR2GRAY) for img in (a, b))
        strokes = old >= 140
        if (strokes.mean() < .02 or strokes.mean() > .70
                or not np.array_equal(strokes, new >= 140)):
            return False
        diff = cv2.absdiff(old, new)
        if (diff.max() > 32 or diff[cv2.max(old, new) >= 110].max() > 24
                or cv2.matchTemplate(old, new, cv2.TM_CCOEFF_NORMED)[0, 0] < .98):
            return False
    return True


def same_glowing_shop_title(first,second):
    """Exclude the rim of a merge highlight only if the entire text line agrees."""
    h,w=first.shape[:2]
    if h<36 or first.shape!=second.shape:
        return False
    a,b=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (first,second))
    bright=cv2.max(a,b)
    border=np.vstack((bright[:round(.16*h)],bright[round(.75*h):]))
    if (border>=160).mean()<.025 and (bright[:,:round(.05*w)]>=160).mean()<.06:
        return False
    # Include the blank space at the right to catch a longer replacement.
    center=np.s_[round(.22*h):round(.69*h),round(.055*w):]
    x,y=a[center],b[center]
    strokes=cv2.max(x,y)>=195
    if not .015<strokes.mean()<.50:
        return False
    delta=cv2.absdiff(x,y)
    return bool(delta[strokes].max()<=12 and delta.max()<=46 and
                cv2.matchTemplate(x,y,cv2.TM_CCOEFF_NORMED)[0,0]>=.97)


def verify_shop_purchase(before, slot, name, gold, stage, engine, capture, expires):
    """只驗指揮官指定的格子。短暫遮擋可補看一次，不重送、不改買其他格。"""
    if not stage:
        return "缺少原始回合"
    if not name or gold is None or not 0 <= slot < 5:
        return "缺少原始牌名或金幣"
    h, w = before.shape[:2]
    left = .250 + .105 * slot
    title = np.s_[int(.958*h):int(.999*h), int(left*w):int((left+.082)*w)]
    portrait = np.s_[int(.865*h):int(.945*h), int((left+.01)*w):int((left+.09)*w)]
    round_roi = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    buttons = np.s_[int(.805*h):, int(.145*w):int(.25*w)]
    coins = np.s_[int(.812*h):int(.851*h), int(.493*w):int(.519*w)]

    def similar(a, b, roi):
        # 容許懸停造成的亮度差異，保留圖案和文字筆畫的檢查。
        x, y = (cv2.cvtColor(img[roi], cv2.COLOR_BGR2GRAY) for img in (a, b))
        return (x.std() > 5 and y.std() > 5 and abs(x.mean()-y.mean()) < 42
                and cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0] >= .94)

    def hud_stable(a, b, roi):
        # 數字只變一筆也可能改變金額或回合，不能只看整塊平均差。
        x, y = a[roi], b[roi]
        diff = cv2.absdiff(x, y)
        peak = diff.max()
        if peak <= 3:
            return True
        mean = diff.mean()
        if mean < 2 and (peak < 12 or (roi is buttons and np.count_nonzero(diff >= 12) <= diff.size * .001)):
            return True
        # 深色底板可有亮度波動，但兩幀任一側的亮字都必須保留。
        # 逐個按鈕檢查，避免把單個按鈕消失當作背景。
        if mean >= 10:
            return False
        if peak >= 48:
            if roi is coins or np.count_nonzero(diff >= 48) > diff.size * .01:
                return False
            if np.any((diff >= 48) & (cv2.max(x, y) >= 110)):
                return False
        bright = cv2.max(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY),
                         cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)) >= 140
        if roi is buttons:
            split = int(.935*h) - int(.805*h)
            if not bright[:split].any() or not bright[split:].any():
                return False
        return bright.mean() >= .01 and diff[bright].max() < 12

    hud = (("回合", round_roi), ("金幣", coins), ("商店按鈕", buttons))
    verified = before
    changed = []
    for attempt in range(2):
        if attempt:
            time.sleep(.08)
        if time.monotonic() >= expires:
            return "畫面已過期"
        current = capture()
        if current is None or current.shape != before.shape:
            return "視窗或控制狀態已變"
        if not similar(before, current, portrait):
            reason = "目標格卡圖不符"
            continue
        anchors = {}
        if not hud_stable(verified, current, round_roi):
            observed = match_stage(current, engine)
            if time.monotonic() >= expires:
                return "畫面已過期"
            if observed and observed != stage:
                return "回合已變"
            if not observed:
                box = shop_round_box(current, round_roi, stage, engine)
                if box is None:
                    reason = "回合未讀到"
                    continue
                anchors["回合"] = [box]
        if "商店按鈕" in changed and "金幣" not in changed and "卡圖" not in changed:
            anchors["商店按鈕"] = shop_text_boxes(current, buttons, ("購買經驗值", "重抽"), engine)
            if time.monotonic() >= expires:
                return "畫面已過期"
        if (not hud_stable(verified, current, buttons) and not anchors.get("商店按鈕")
                and not shop_visible(current, engine)):
            reason = "商店未確認"
            continue
        if not hud_stable(verified, current, coins):
            balance = read_balance(current, engine)
            if balance is None:
                reason = "金幣未讀到"
                continue
            if balance != gold:
                return "金幣已變"
        title_rows = None
        if not similar(before, current, title) and not same_glowing_shop_title(before[title],current[title]):
            sc = _ocr_scale(w)
            tile = cv2.resize(current[title], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            title_rows = read_ocr(engine, tile)
            if normalize(" ".join(t for t, _, p in title_rows if p >= .55)) != normalize(name):
                reason = "目標格牌名不符"
                continue
        # 只有末幀的大框反覆變動時，才用補看幀的精確文字位置排除周邊動畫。
        # 金幣仍核對整區，卡圖永遠與決策幀比較。
        if "金幣" not in changed and "卡圖" not in changed:
            if "回合" in changed and "回合" not in anchors:
                box = level_text_box(current, round_roi, stage, engine)
                if box is None:
                    box = shop_round_box(current, round_roi, stage, engine)
                if box is not None:
                    anchors["回合"] = [box]
            if "牌名" in changed:
                anchors["牌名"] = shop_text_boxes(current, title, (name,), engine, rows=title_rows)
        # OCR 期間可能刷新商店，不能只憑較早那一幀按下去。
        if time.monotonic() >= expires:
            return "畫面已過期"
        final = capture()
        remaining = expires - time.monotonic()
        if remaining <= 0:
            return "畫面已過期"
        if final is None or final.shape != before.shape:
            return "視窗或控制狀態已變"
        def text_stable(label, roi):
            boxes = anchors.get(label)
            if not boxes:
                return False
            delta = cv2.absdiff(current[roi], final[roi])
            if label == "牌名" and len(boxes) == 1 and delta.max() <= 64 and delta.mean() <= 50:
                # 只忽略暗底動畫。任一色頻亮起的整個像素都要原樣保留，含框外。
                a, b = current[roi], final[roi]
                light = np.any(cv2.max(a, b) >= 110, axis=2)
                strokes = cv2.cvtColor(current[boxes[0]], cv2.COLOR_BGR2GRAY) >= 140
                if .02 <= strokes.mean() <= .70 and not np.any(delta[light]):
                    print(f"[買棋末幀] {stage} SHOP_{slot+1} 牌名亮字完全一致，僅暗底變動={delta.mean():.2f}")
                    return True
            if label == "商店按鈕" and shop_button_strokes(current, final, boxes):
                # 大面積變化只准出現在深色底板。保留原本對亮色動畫的整區上限。
                if delta.mean() < 10:
                    return True
                light = cv2.max(current[roi], final[roi]) >= 110
                return delta.max() <= 32 and not np.any(light & (delta >= 12))
            if label in ("牌名", "回合") and delta.max() <= 32:
                # 有精確 OCR 定位才容許底板明暗脈動。框外也檢查，防止多一字或換回合。
                a, b = current[roi], final[roi]
                light = cv2.max(a, b) >= 110
                if (not np.any(light & (delta >= 12))
                        and np.array_equal(a >= 140, b >= 140)
                        and _shop_label_strokes(current, final, boxes)):
                    return True
            if delta.mean() >= 10:
                return False
            if label == "牌名":
                # 不能因原名仍在就忽略框外新增的字，避免把較長的新名稱當成原棋。
                old, new = (cv2.cvtColor(img[roi], cv2.COLOR_BGR2GRAY) for img in (current, final))
                if np.any((cv2.max(old, new) >= 140) & (cv2.absdiff(old, new) >= 48)):
                    return False
            return all(similar(current, final, box) and hud_stable(current, final, box) for box in boxes)

        changed = [label for label, roi in hud
                   if not hud_stable(current, final, roi) and not text_stable(label, roi)]
        if not similar(before, final, portrait):
            changed.append("卡圖")
        if (not similar(current, final, title) and not text_stable("牌名", title)
                and not (same_glowing_shop_title(current[title],final[title])
                         and same_glowing_shop_title(before[title],final[title]))):
            changed.append("牌名")
        if not changed:
            return "通過"
        deltas = {k: round(float(cv2.absdiff(current[r], final[r]).mean()), 2)
                  for k, r in (*hud, ("牌名", title), ("卡圖", portrait)) if k in changed}
        print(f"[買棋末幀] {stage} SHOP_{slot+1} 第{attempt+1}次 差異均值={deltas} "
              f"已定位={[k for k, boxes in anchors.items() if boxes]} 剩餘={remaining:.2f}s")
        # 補看時沿用已核對的 HUD，避免對同一變化重跑 OCR。卡圖仍以決策幀為準。
        verified = current
        reason = "覆核期間畫面變動(" + "、".join(changed) + ")"
    return reason


def verify_shop_result(before, slot, gold, stage, engine, capture, guard, first_delay, *,
                       confirmed_frames=None):
    """只觀察一次點擊的結果。回傳成功與否、確認幀、餘額及逐幀原因。中斷時結果為 None。"""
    if not stage or gold is None or not 0 <= slot < 5:
        return None, None, None, "缺少原始回合、金幣或格位"
    digits = getattr(engine, "digit_reader", engine)
    h, w = before.shape[:2]
    left = .250 + .105 * slot
    title = np.s_[int(.958*h):int(.999*h), int(left*w):int((left+.082)*w)]

    def portrait(frame, i):
        return frame[int(.865*h):int(.945*h), int((.26+.105*i)*w):int((.34+.105*i)*w)]

    def replaced(frame, i):
        old, now = portrait(before, i), portrait(frame, i)
        # 懸停可改變卡圖亮度，圖案仍相同時不可只憑 OCR 空字串認定已清格。
        return (cv2.absdiff(old, now).mean() >= 10
                and cv2.matchTemplate(now, old, cv2.TM_CCOEFF_NORMED)[0, 0] < .90)

    def bench_slots(frame):
        from tft_board import canonical, roster, bench_slot
        _, bars = roster(canonical(frame))
        slots = {bench_slot(x) for x, _ in bars}
        return slots if len(slots) == len(bars) else None

    def stopped_at(step):
        return None, None, None, f"{step}時視窗、控制狀態或期限已變"

    round_roi = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    buttons = np.s_[int(.805*h):, int(.145*w):int(.25*w)]
    checked = None

    def identical(roi):
        # 只重用送出後已讀過、逐像素相同且有實際文字對比的區域。
        return checked is not None and np.array_equal(checked[roi], frame[roi]) and frame[roi].std() > 5

    trace = []
    previous = balance = None
    initial_bench = None
    unconfirmed_clear = False
    native_buttons = False
    for delay in (first_delay, .10, .14, .18):
        if not guard():
            return None, None, None, "視窗、控制狀態或期限已變"
        time.sleep(delay)
        if not guard():
            return stopped_at("等待畫面")
        frame = capture()
        if frame is None or frame.shape != before.shape or not guard():
            return stopped_at("擷取畫面")
        observed = stage if identical(round_roi) else match_stage(frame, digits)
        if not observed and guard() and shop_round_box(frame, round_roi, stage, engine) is not None:
            observed = stage
        if not guard():
            return stopped_at("讀取回合")
        if observed and observed != stage:
            return None, None, None, "回合已變"
        balance = None
        # A changing XP strip does not invalidate two pixel-identical button labels.
        # Only reuse a post-click observation. Debit and card checks run on both frames.
        visible = bool(observed) and (
            identical(buttons) or (checked is not None and unchanged_shop_buttons(checked, frame))
            or shop_visible(frame, engine, native=native_buttons))
        if not guard():
            return stopped_at("讀取商店")
        if not visible:
            trace.append("回合未讀到" if not observed else "商店未確認")
            # 放大圖可能漏字。只在送出後的下一幀切換尺寸，仍須兩個按鈕完整匹配。
            if observed:
                native_buttons = not native_buttons
            checked = None
            previous = None
            continue
        checked = frame
        other_changes = sum(replaced(frame, i) for i in range(5) if i != slot)
        if other_changes >= 2:
            return None, None, None, "其他多格卡圖變動"
        balance = read_balance(frame, digits)
        if not guard():
            return stopped_at("讀取金幣")
        if balance is None:
            trace.append("金幣未讀到")
        elif not replaced(frame, slot):
            trace.append(f"未扣金({balance})" if balance == gold else f"原卡圖仍在({balance})")
        else:
            if balance == gold:
                trace.append(f"未扣金({balance})")
            sc = _ocr_scale(w)
            tile = cv2.resize(frame[title], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            text = normalize(extract_ocr_text(engine, tile))
            if not guard():
                return stopped_at("重認原格牌名")
            if text:
                trace.append(f"原格仍有字({balance})")
            else:
                # 可能在入帳時買棋。只有原格消失、其餘格不變、候補持續新增同一格
                # 才可取代淨扣金證據，不能拿鄰格的同名棋當作原格。
                added = None
                if balance >= gold:
                    if initial_bench is None:
                        initial_bench = bench_slots(before)
                    bench = bench_slots(frame)
                    if not guard():
                        return stopped_at("比對候補")
                    if (not other_changes and initial_bench is not None and bench is not None
                            and initial_bench < bench and len(bench) == len(initial_bench)+1
                            and cv2.cvtColor(frame[title], cv2.COLOR_BGR2GRAY).max() < 140):
                        added = next(iter(bench - initial_bench))
                    net = "淨增金" if balance > gold else "金幣不變"
                    trace.append(f"{net}原格空({balance})候補新增={added}")
                else:
                    trace.append(f"原格空({balance})")
                card = portrait(frame, slot)
                if (previous is not None and previous[0] == balance
                        and cv2.absdiff(previous[1], card).mean() < 6):
                    if not guard():
                        return stopped_at("確認結果")
                    if balance < gold or (added is not None and previous[2] == added):
                        if confirmed_frames is not None and previous[3] is not frame:
                            confirmed_frames.extend((previous[3], frame))
                        return True, frame, balance, "→".join(trace)
                    unconfirmed_clear = True
                previous = balance, card, added, frame
                continue
        previous = None
    # 保留原有失敗防重送。失焦、換回合或商店未確認時不更新棋盤狀態。
    if not guard():
        return None, None, None, "視窗、控制狀態或期限已變"
    if visible and not unconfirmed_clear:
        print(f"[買棋診斷] {stage} SHOP_{slot+1} 候補格={bench_slots(before)}→{bench_slots(frame)} "
              f"原卡圖變動={replaced(frame, slot)} 其他變動格數={other_changes} 金幣={gold}→{balance}")
    return False if visible and not unconfirmed_clear else None, None, balance, "→".join(trace)


def level_button_visible(frame, engine, *, native=False):
    """F 的目標是購買經驗值，重抽按鈕與五張商店牌可獨立變動。"""
    h, w = frame.shape[:2]
    area = frame[int(.805*h):int(.935*h), int(.145*w):int(.25*w)]
    sc = _ocr_scale(w)
    tile = area if native else cv2.resize(area, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    labels = [normalize(t) for t, _, p in read_ocr(engine, tile) if p >= .75]
    return "購買經驗值" in "".join(labels)


def level_text_box(frame, roi, expected, engine, *, native=False):
    """補看時只採用唯一且完整的目標文字框，外擴以涵蓋筆畫邊緣。"""
    tile = frame[roi]
    sc = 1 if native else _ocr_scale(frame.shape[1])
    enlarged = tile if native else cv2.resize(tile, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    rows = [(text.strip().replace("－", "-").replace(" ", ""), box)
            for text, box, score in read_ocr(engine, enlarged) if score >= .80]
    boxes = [box for text, box in rows if text == expected]
    if "-" in expected:
        if any(re.fullmatch(r"[1-9]-[1-9]", t) and t != expected for t, _ in rows):
            return None
        if not boxes and not native:
            return level_text_box(frame, roi, expected, engine, native=True)
    if len(boxes) != 1 or boxes[0] is None:
        return None
    xy = np.asarray(boxes[0]).reshape(-1, 2) / sc
    # OCR 偶爾會另框首位數字。納入所有數字符號框，避免漏掉階段變化。
    if "-" in expected:
        for text, box in rows:
            if box is not None and text != expected and re.fullmatch(r"[0-9-]+", text):
                xy = np.vstack([xy, np.asarray(box).reshape(-1, 2) / sc])
    x, y, w, h = cv2.boundingRect(xy.astype(np.float32))
    if h < 6 or w < 1.2*h or x < 0 or y < 0 or x+w > tile.shape[1] or y+h > tile.shape[0]:
        return None
    x += roi[1].start
    y += roi[0].start or 0
    return np.s_[max(0, y-3):y+h+3, max(0, x-4):x+w+4]


def verify_level_target(before, stage, gold, engine, capture, expires):
    """原圖已確認商店與回合。僅重看變動的區域，不在覆核內送出任何按鍵。"""
    if not stage or gold is None:
        return "缺少原始回合或金幣"
    h, w = before.shape[:2]
    round_roi = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    coins = np.s_[int(.812*h):int(.851*h), int(.493*w):int(.519*w)]
    button = np.s_[int(.805*h):int(.935*h), int(.145*w):int(.25*w)]
    regions = (("回合", round_roi), ("金幣", coins), ("經驗按鈕", button))
    digits = _hud_reader(engine, "digit_reader")

    def unchanged(a, b, roi, *, allow_background=False):
        x, y = a[roi], b[roi]
        diff = cv2.absdiff(x, y)
        peak = diff.max()
        mean = diff.mean()
        # 局部筆畫不能被整區平均沖淡。決策幀到覆核幀仍須補讀所有明顯變動。
        if peak < 12 and mean < 1:
            return True
        if not allow_background or mean >= 10:
            return False
        # 僅末幀容許深色底板波動。取兩幀聯集，同時檢查新增與消失的筆畫。
        light = cv2.max(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(y, cv2.COLOR_BGR2GRAY))
        if np.count_nonzero(light >= 140) < light.size * .01:
            return False
        if roi is coins:
            return peak < 48 and diff[light >= 110].max() <= 3
        # 按鈕及回合底板常有局部亮度跳動。亮字不可增減，暗處只容許稀疏波動。
        return (diff[light >= 110].max() < 12
                and np.count_nonzero(diff >= 48) <= diff.size * .01)

    verified = before
    missed_button = None
    changed = []
    for attempt in range(2):
        if attempt:
            time.sleep(.08)
        if time.monotonic() >= expires:
            return "畫面已過期"
        current = capture()
        if current is None or current.shape != before.shape:
            return "視窗或控制狀態已變"
        anchors = {}
        if not unchanged(verified, current, round_roi):
            observed = match_stage(current, digits)
            if not observed and digits is not engine:
                observed = match_stage(current, engine)
            if not observed:
                anchors["回合"] = level_text_box(current, round_roi, stage, engine, native=True)
                if anchors["回合"] is None:
                    reason = "回合未讀到"
                    continue
            elif observed != stage:
                return "回合已變"
        if not unchanged(verified, current, coins):
            balance = read_balance(current, digits)
            if balance is None and digits is not engine:
                balance = read_balance(current, engine)
            if balance is None:
                reason = "金幣未讀到"
                continue
            if balance != gold:
                return "金幣已變"
        if not unchanged(verified, current, button):
            # 相同按鈕放大後可能固定漏字。沿用唯一一次補看，改讀新幀原尺寸。
            native = missed_button is not None and unchanged(missed_button, current, button, allow_background=True)
            if not level_button_visible(current, engine, native=native):
                missed_button = current
                reason = "購買經驗值未確認"
                continue
        # 大框包含經驗條、圖示與計時動畫。首次末幀不穩才在補看幀定位文字，
        # 仍須再截最新畫面比對同位置筆畫，金幣永遠使用完整原區。
        if "金幣" not in changed:
            for label, roi, text in (("回合", round_roi, stage), ("經驗按鈕", button, "購買經驗值")):
                if label in changed and label not in anchors:
                    anchors[label] = level_text_box(current, roi, text, engine)
        # 補讀可能耗時，在最新畫面重新確認，不能用第一次 OCR 放行過期的操作。
        final = capture()
        if time.monotonic() >= expires:
            return "畫面已過期"
        if final is None or final.shape != before.shape:
            return "視窗或控制狀態已變"
        changed = [label for label, roi in regions
                   if not unchanged(current, final, roi, allow_background=True)
                   and not (anchors.get(label) is not None
                            and cv2.absdiff(current[roi], final[roi]).mean() < 10
                            and unchanged(current, final, anchors[label], allow_background=True))]
        if not changed:
            return "通過"
        # 補看只沿用已完成覆核的畫面，不信任尚未辨識的末幀。
        verified = current
        reason = "覆核期間畫面變動(" + "、".join(changed) + ")"
    return reason


def send_level_keys(before, stage, count, capture, guard, engine):
    """首鍵已通過升等覆核。後續每一鍵都要確認本回合與商店仍在。"""
    sent = 0
    checked = before
    for _ in range(count):
        if sent:
            time.sleep(.18)
            if not guard():
                break
            sample = capture()
            try:
                if not board_hud_matches(checked, sample, stage, engine, leveling=True):
                    print(f"[升等連發] {stage} 已送={sent} 回合或商店已變，停止")
                    break
            except MatchFrameExpired:
                print(f"[升等連發] {stage} 已送={sent} 覆核中止")
                break
            checked = sample
        if not guard() or not tap_key("f"):
            print(f"[輸入] {stage} F_LEVEL 連發中止，已送={sent}")
            break
        sent += 1
    return sent


def level_progress(frame, engine):
    from tft_board import canonical, read_level_xp
    return read_level_xp(canonical(frame), engine)


def level_xp_delta(before, after):
    lv, xp, need = before
    new_lv, new_xp, new_need = after
    if None in (lv, xp, need, new_lv, new_xp) or not 0 <= xp < need or new_xp < 0:
        return None
    if new_need is not None and new_xp >= new_need:
        return None
    if new_lv == lv and new_need == need:
        return new_xp - xp
    if new_lv == lv + 1:
        return need - xp + new_xp
    return None


def level_price(frame, engine):
    """價格必須在購買經驗值標題旁或下方，排除上方等級與進度數字。"""
    h, w = frame.shape[:2]
    tile = frame[int(.805*h):int(.935*h), int(.145*w):int(.25*w)]
    rows = [(normalize(text), np.asarray(box).reshape(-1, 2).mean(0))
            for text, box, score in read_ocr(engine, tile) if score >= .85 and box is not None]
    labels = [p for t, p in rows if t == "購買經驗值"]
    if len(labels) != 1:
        return None
    y = labels[0][1]
    prices = [int(t) for t, p in rows if t in ("3", "4") and y-.03*len(tile) <= p[1] <= y+.35*len(tile)]
    return prices[0] if len(prices) == 1 else None


def verify_level_result(before, stage, gold, sent, engine, capture, guard, progress=None):
    """唯讀覆核。連續兩幀同回合、商店與餘額一致，非標準扣金另核對經驗或標價。"""
    if not stage or gold is None or sent <= 0:
        return None, 0, None, "缺少原始回合、金幣或送出次數"
    digits = getattr(engine, "digit_reader", engine)
    xp_reader = getattr(engine, "xp_reader", engine)
    previous = balance = None
    native = False
    h, w = before.shape[:2]
    round_roi = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    shop_roi = np.s_[int(.805*h):, int(.145*w):int(.25*w)]
    checked = before

    def identical_hud(frame, roi):
        # 原圖已通過回合及商店檢查。僅逐像素完全相同的非空區塊沿用讀值。
        tile = frame[roi]
        return np.array_equal(tile, checked[roi]) and tile.std() > 5 and tile.max() >= 140

    reason = "餘額未穩定"
    delays = (.16, .10, .14, .18)
    for index, delay in enumerate(delays):
        if not guard():
            return None, 0, None, "視窗、控制狀態或期限已變"
        time.sleep(delay)
        frame = capture()
        if frame is None or frame.shape != before.shape or not guard():
            return None, 0, None, "視窗、控制狀態或期限已變"
        observed = stage if identical_hud(frame, round_roi) else match_stage(frame, digits)
        if observed and observed != stage:
            return None, 0, None, "回合已變"
        if not observed and level_text_box(frame, round_roi, stage, engine, native=True) is not None:
            observed = stage
        if not observed or not (identical_hud(frame, shop_roi) or unchanged_shop_buttons(checked, frame)
                                or shop_visible(frame, engine, native=native)):
            if observed:
                native = not native
            previous = None
            reason = "回合或商店未確認"
            continue
        checked = frame
        balance = read_balance(frame, digits)
        if balance is None or previous != balance:
            previous = balance
            reason = "餘額未穩定"
            continue
        debit = gold - balance
        if debit <= 0:
            reason = "未扣金" if debit == 0 else "金幣增加"
            continue
        if progress is None:
            progress = level_progress(before, xp_reader)
        gain = level_xp_delta(progress, level_progress(frame, xp_reader))
        count = 0
        if gain is not None:
            # 例如連按四次扣十二金，不能直接除以四記為三次。
            if gain % 4 == 0 and 0 < gain // 4 <= sent and debit in (gain, 3 * (gain // 4)):
                count = gain // 4
                reason = f"經驗增加{gain}"
            else:
                reason = f"經驗變化{gain}與扣金不符"
        elif debit == 4 * sent:
            count, reason = sent, "全額扣金"
        elif debit == 3 * sent and level_price(before, engine) == level_price(frame, engine) == 3:
            count, reason = sent, "前後標價均為3"
        else:
            reason = "扣金缺少經驗或標價佐證"
        if not guard():
            return None, 0, None, "視窗、控制狀態或期限已變"
        # 部分扣款可能只是連發尚未結束，保留後續觀察機會，絕不補按。
        if count and (count == sent or index == len(delays) - 1):
            return True, count, balance, reason
    if not guard():
        return None, 0, None, "視窗、控制狀態或期限已變"
    return False if reason == "未扣金" else None, 0, balance, reason


def verify_reroll_frames(before, frames, engine, stage, shop_names, gold):
    """一次 D 只覆核畫面。未扣金時，至少三格要同時有穩定的新卡圖和不同的牌名。"""
    def portraits(frame):
        h, w = frame.shape[:2]
        # 避開卡框、底部文字、金額和商店按鈕。
        return [cv2.resize(frame[int(.865*h):int(.945*h),
                                 int((.26+.105*i)*w):int((.34+.105*i)*w)],
                           (32, 18), interpolation=cv2.INTER_AREA) for i in range(5)]

    original = portraits(before)
    stage_reader = _hud_reader(engine, "stage_reader")
    balance_reader = _hud_reader(engine, "balance_reader")
    digits = _hud_reader(engine, "digit_reader") if balance_reader is engine else balance_reader
    previous = balance = None
    changed = 0
    for frame in frames:
        if frame is None or frame.shape != before.shape:
            break
        observed_stage = match_stage(frame, stage_reader)
        if observed_stage and observed_stage != stage:
            break
        if not observed_stage or not shop_visible(frame, engine):
            previous = None
            continue
        cards = portraits(frame)
        if previous is not None:
            # 兩幀卡圖均須和按鍵前不同，且彼此相近，排除翻牌動畫與單幀遮擋。
            stable = [i for i, (old, last, now) in enumerate(zip(original, previous, cards))
                      if cv2.absdiff(old, last).mean() >= 10 and cv2.absdiff(old, now).mean() >= 10
                      and cv2.absdiff(last, now).mean() < 6]
            if stable:
                # Verify only stable changed portraits. With payment one fresh
                # name suffices, without payment at least three must differ.
                balance = read_balance(frame, digits)
                changed = 0
                if balance is not None and gold is not None and balance <= gold:
                    required = 1 if balance < gold else 3
                    h,w = frame.shape[:2]
                    sc = _ocr_scale(w)
                    for i in stable:
                        left = .250 + .105*i
                        tile = frame[int(.958*h):int(.999*h), int(left*w):int((left+.082)*w)]
                        tile = cv2.resize(tile, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                        name = normalize(extract_ocr_text(engine, tile))
                        if name and name != shop_names[i]:
                            changed += 1
                            if changed == required:
                                return True, balance, changed
            else:
                balance = read_balance(frame, digits)
                changed = 0
        previous = cards
    return False, balance, changed


def execute_action(action_code: str, dets: dict, mon_left: int, mon_top: int, scr_w: int, scr_h: int, guard=lambda:True):
    if not guard():
        return False
    def to_xy(nx, ny):
        return mon_left + int(nx * scr_w), mon_top + int(ny * scr_h)

    shop_xs = [0.302, 0.407, 0.512, 0.617, 0.722]
    if action_code.startswith("SHOP_"):
        idx = int(action_code.split("_")[1]) - 1
        target = to_xy(shop_xs[idx], 0.905)
        if not move_and_click(*target, guard=guard):
            return False
        # 買入失敗時卡片仍在。懸停技能說明會遮住多格候補，讓下一輪誤判為戰鬥。
        cursor = wintypes.POINT()
        if (guard() and user32.GetCursorPos(ctypes.byref(cursor))
                and (cursor.x, cursor.y) == target and guard()):
            user32.SetCursorPos(*to_xy(.497, .222))
        return True
    elif action_code == "D_REROLL":
        return bool(guard() and tap_key("d"))
    elif action_code == "F_LEVEL":
        return bool(guard() and tap_key("f"))
    elif action_code == "AUGMENT" and dets["augment_card"]:
        best = max(dets["augment_card"], key=lambda b: b[2])
        return bool(move_and_click(*to_xy(best[0], best[1]), guard=guard))
    elif action_code == "CAROUSEL" and dets["carousel_unit"]:
        best = max(dets["carousel_unit"], key=lambda b: b[2])
        return bool(move_and_click(*to_xy(best[0], best[1]), right=True, guard=guard))
    elif action_code == "LOOT_ORB" and dets["loot_orb"]:
        best = max(dets["loot_orb"], key=lambda b: b[2])
        return bool(move_and_click(*to_xy(best[0], best[1]), right=True, guard=guard))
    elif action_code == "POSITION" and dets["my_unit"]:
        unit = random.choice(dets["my_unit"])
        tx = random.uniform(0.32, 0.66)
        ty = random.uniform(0.48, 0.68)
        return bool(drag_unit(*to_xy(unit[0], unit[1]), *to_xy(tx, ty), guard=guard))
    elif action_code == "SCOUT":
        if not guard() or not tap_key(random.choice(["1", "3"])):
            return False
        time.sleep(0.45)
        return bool(guard() and tap_key("space"))
    elif action_code == "BENCH":
        user32.SetCursorPos(*to_xy(random.uniform(0.24, 0.68), 0.755))
        time.sleep(0.05)
        return bool(guard() and tap_key("w"))
    elif action_code == "SELL":
        user32.SetCursorPos(*to_xy(0.68, 0.755))
        time.sleep(0.05)
        return bool(guard() and tap_key("e"))
    elif action_code == "WAIT":
        return True
    return False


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


def filter_shop_slots_for_match(valid, coach, shop_names, gold, savings, board_plan):
    """套用一般連戰商店規則：滿席時允許直接購買可觸發三合一升星的同名棋。"""
    for slot, name in enumerate(shop_names):
        merge_buy = board_plan.can_merge_buy(name)
        full_blocked = (board_plan.blocked or board_plan.capacity >= 9) and not merge_buy
        off_target = board_plan.capacity >= 6 and board_plan.targets and name not in board_plan.targets and not merge_buy
        if (not gold or name not in board_plan.stats or board_plan.stats[name]["cost"] > gold - savings
                or full_blocked or off_target):
            valid[slot] = 0
        else:
            coach[slot] += .5 * board_plan.priority(name)
    if any(valid[i] and (name in board_plan.targets or board_plan.can_merge_buy(name)) for i, name in enumerate(shop_names)):
        for i, name in enumerate(shop_names):
            if name not in board_plan.targets and not board_plan.can_merge_buy(name):
                valid[i] = 0


def match_choices(valid, coach, stage, used, gold, hp, shop_names, dets, streak=0, *, allow_multi_roll=False):
    """單場接管只開放可辨識的操作，每回合限制花費與重試。"""
    choices = np.zeros_like(valid)
    choices[ACT_IDX["WAIT"]] = 1
    for kind, action, limit in (("augment_card", "AUGMENT", 2),):
        targets = [b for b in dets[kind] if b[2] >= .38 and .14 < b[0] < .86 and .12 < b[1] < .76]
        if not targets or used.count(action) >= limit:
            continue
        if action == "AUGMENT" and len(targets) < 2 and any(shop_names):
            continue
        dets[kind] = targets
        choices[ACT_IDX["WAIT"]] = 0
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
    tempo_level = stage in ("2-1", "2-5", "3-2", "4-1", "4-2") and streak >= 0 and gold >= reserve + 4
    panic_level = stage.startswith(("2-", "3-")) and hp is not None and hp <= 30 and gold >= 12
    rich_level = gold >= max(reserve, 50) + 4
    if (rich_level or tempo_level or panic_level) and used.count("F_LEVEL") < (5 if gold >= 70 else 2 if gold >= 54 else 1):
        choices[ACT_IDX["F_LEVEL"]] = 1
    roll_limit = (6 if (hp is not None and hp <= 30) else 3 if gold >= 60 else 2 if gold >= 52 else 1) if allow_multi_roll else 1
    if gold>=reserve+2 and (gold >= 52 or (hp is not None and hp < 30 and gold >= 4)) and used.count("D_REROLL") < roll_limit:
        choices[ACT_IDX["D_REROLL"]] = 1
    return choices


MAX_ECON_BURST = 14


def _bench_idx_from_x(px: int) -> int:
    return min(8, max(0, round((int(px) - 408) / 121)))


def match_roster_slot(x: int, y_bar: int, units, *, field: bool = False):
    """空間容差比對血條座標（容許 ±24x / ±30y 浮動，備戰席另支援同格索引容差），消除 1px 抖動造成 SELL_MISS。"""
    if not units:
        return None
    best = None
    best_d = 1e9
    target_slot = _bench_idx_from_x(x)
    for rx, ry in units:
        dx = abs(int(rx) - int(x))
        dy = abs(int(ry) - int(y_bar))
        if field:
            ok = dx <= 24 and dy <= 30
        else:
            ok = (dx <= 24 and dy <= 30) or (_bench_idx_from_x(rx) == target_slot and dy <= 45 and dx <= 52)
        if ok:
            d = dx + dy
            if d < best_d:
                best_d = d
                best = (int(rx), int(ry))
    return best


def scan_budget_for_round(stage: str, gold, hp) -> int:
    """限制單回合低優先右鍵/懸停掃描總次數，避免吃光後期升等與 D 牌時間。"""
    major = int(stage[0]) if (stage and stage[0].isdigit()) else 1
    if major >= 3 and ((gold is not None and int(gold) >= 50) or (hp is not None and int(hp) <= 45)):
        return 1
    return 2


def normalize_augment_ocr(raw_text: str) -> str:
    """將海克斯卡片常見羅馬數字與加號 OCR 雜訊（1I、1I1、I川I、IⅡI、1+ 等）正規化為 I / II / III / +。"""
    if not raw_text:
        return ""
    t = normalize(str(raw_text))
    t = re.sub(r"[\s·．.]+", "", t)
    # 先將常見 3 階複合雜訊（含 IⅡI、I川I、1I1）直接收斂為 III，再替換全形羅馬字元
    t = re.sub(r"(?:I川I|IⅡI|1I1|I1I|1II|II1|lIl|111|川)\+$", "III+", t)
    t = re.sub(r"(?:I川I|IⅡI|1I1|I1I|1II|II1|lIl|111|川|\|\|\|)$", "III", t)
    t = t.replace("Ⅰ", "I").replace("Ⅱ", "II").replace("Ⅲ", "III").replace("＋", "+")
    t = re.sub(r"I{3,}\+$", "III+", t)
    t = re.sub(r"I{3,}$", "III", t)
    t = re.sub(r"(?:1I|I1|lI|Il|11|II)\+$", "II+", t)
    t = re.sub(r"(?:(?<=[\u4e00-\u9fffA-Za-z])1\+|(?<=[\u4e00-\u9fff])十)$", "+", t)
    if t == "1+":
        return "+"
    t = re.sub(r"(?:1I|I1|lI|Il|(?<=[\u4e00-\u9fff])11|\|\|)$", "II", t)
    t = re.sub(r"(?:(?<=[\u4e00-\u9fff])1|(?<=[\u4e00-\u9fff])\|)$", "I", t)
    return t


def augment_crop(frame, cx, cy):
    """以本張卡片為界，避免畫面邊緣的負索引切到另一側。"""
    h, w = frame.shape[:2]
    return frame[int(max(.08, cy - .21) * h):int(min(.76, cy + .22) * h),
                 int(max(0., cx - .094) * w):int(min(1., cx + .094) * w)]


def _augment_box_points(box):
    """只接受有面積的兩角或四角文字框，避免殘缺座標中斷整批辨識。"""
    if box is None:
        return None
    try:
        points = np.asarray(box, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(points) not in (2, 4) or not np.isfinite(points).all():
        return None
    if np.any(np.ptp(points, axis=0) <= 0):
        return None
    return points


def augment_lines(rows):
    """依文字框重建閱讀順序，先接回同一行被拆開的字和等級，再正規化。"""
    boxes = []
    for text, box, confidence in rows:
        if not (.40 < confidence <= 1) or not text:
            continue
        points = _augment_box_points(box)
        if points is None:
            continue
        x, y = points.min(axis=0)
        height = float(np.ptp(points[:, 1]))
        boxes.append((y + height / 2, x, height, text))
    lines = []
    for cy, x, height, text in sorted(boxes):
        if not lines or cy - lines[-1][0] > .55 * max(height, lines[-1][1]):
            lines.append((cy, height, []))
        lines[-1][2].append((x, text))
    result = []
    for cy, height, parts in lines:
        raw = "".join(t for _, t in sorted(parts))
        raw = raw.translate(str.maketrans("Ｉｌ１｜／＋", "Il1|/+"))
        label = normalize_augment_ocr(raw)
        if label:
            result.append((label, cy, height))
    return result


def missing_augment_char(short, full):
    """只接受少一個漢字的情形，不補數字、等級或加號。"""
    if len(short) < 3 or len(full) != len(short) + 1:
        return None
    for i, ch in enumerate(full):
        if "\u4e00" <= ch <= "\u9fff" and full[:i] + full[i+1:] == short:
            return i
    return None


def verify_augment_glyphs(title, known, band, height):
    """候選唯一時以畫面覆核，補字還須單獨確認缺字位置的字形。"""
    parts = re.fullmatch(r"([\u4e00-\u9fff0-9,，、]{2,})(I{1,3}|\+{1,2})?", title)
    if not parts or height < 10:
        return title
    stem, suffix = parts[1], parts[2] or ""
    candidates, alternatives = [], []
    for key in known:
        if not key.endswith(suffix.lower()):
            continue
        candidate = key.removesuffix(suffix.lower())
        if not re.fullmatch(r"[\u4e00-\u9fff0-9,，、「」]+", candidate):
            continue
        missing = missing_augment_char(stem, candidate)
        if missing is not None:
            candidates.append((candidate, (missing,)))
        elif candidate[1:-1] == stem and re.fullmatch(r"[\u4e00-\u9fff]+", candidate):
            # OCR 有時只讀到中間幾個字，首尾必須都能在畫面找到。
            candidates.append((candidate, (0, len(candidate) - 1)))
        elif (
            len(candidate) == len(stem) >= 4 and stem.isalpha() and candidate.isalpha()
            and 1 <= sum(a != b for a, b in zip(stem, candidate)) <= 2
        ):
            candidates.append((candidate, ()))
        elif (len(stem) == 2 and candidate.startswith(stem[0])
              and re.fullmatch(r"[\u4e00-\u9fff]{3}", candidate) and stem.isalpha()):
            # 只讀到兩字時，首字必須一致，三字都要在原圖高度吻合。
            alternatives.append((candidate, (0, 1, 2)))
        elif len(stem) >= 3 and stem.isalpha():
            # 短名錯一字，或漏一字又錯一字。只能由原圖確認，不按字串距離猜牌。
            plain = re.sub("[「」]", "", candidate)
            if not plain.isalpha() or len(plain) - len(stem) not in (0, 1):
                continue
            variants = [plain] if len(plain) == len(stem) else [
                plain[:i] + plain[i+1:] for i in range(len(plain))]
            if any(sum(a != b for a, b in zip(stem, v)) <= 1 for v in variants):
                alternatives.append((candidate, tuple(i for i, c in enumerate(candidate) if c.isalpha())))
    strict = not candidates
    if strict:
        candidates = alternatives
    if len(candidates) != 1:
        return title
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("msjhbd.ttc", 48)
    except (ImportError, OSError):
        return title

    def similarity(text, gaps=(), *, native=False):
        mask = font.getmask(text, mode="L")
        template = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
        offsets = [font.getlength(text[:i]) for i in gaps]

        def matches_char(patch, x, y):
            region = band[y:y + patch.shape[0], x:x + patch.shape[1]]
            return (patch.size and patch.std() >= 1
                    and cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= .65)

        best = 0.
        for px in range(round(height * (.65 if native else .83)), round(height * 1.25) + 1):
            if native:
                # 小字的筆畫會隨字級對齊像素，不能只縮小 48px 的字模。
                actual = font.font_variant(size=px)
                mask = actual.getmask(text, mode="L")
                glyphs = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
                starts = [round(actual.getlength(text[:i])) for i in gaps]
            else:
                scale = px / font.size
                glyphs = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                starts = [round(off * scale) for off in offsets]
            if glyphs.shape[0] <= band.shape[0] and glyphs.shape[1] <= band.shape[1]:
                _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(band, glyphs, cv2.TM_CCOEFF_NORMED))
                # 短字串本身可能完全吻合，單看整行分數會把空白也當成漏字。
                if offsets:
                    if score < .75 or not all(matches_char(glyphs[:, i:i + px], x + i, y) for i in starts):
                        continue
                best = max(best, score)
        return best

    candidate, gaps = candidates[0]
    score = similarity(candidate, gaps)
    threshold = .75
    if strict:
        threshold = .95 if len(stem) == 2 else .90
    if score < threshold or not gaps or strict:
        score = max(score, similarity(candidate, gaps, native=True))
    if score < threshold:
        return title
    # 漏字時原字串可能只是正確標題的子圖，靠缺字處的筆畫確認。
    compare_original = not gaps or (strict and len(gaps) == len(stem))
    if compare_original and score < max(
            similarity(stem), similarity(stem, native=True)) + .06:
        return title
    return candidate + suffix


def scan_augment_cards(frame, cards, engine):
    """把同一幀的候選卡合成一次 OCR，切回各自的座標，探測與讀牌共用結果。"""
    crops = [augment_crop(frame, x, y) for x, y, _ in cards]
    if not crops or not any(c.size for c in crops):
        return [(c, []) for c in crops]
    crops = [cv2.resize(c, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
             if c.size and c.shape[1] < 450 else c for c in crops]
    stride = max(c.shape[1] for c in crops) + 32
    sheet = np.zeros((max(c.shape[0] for c in crops), stride * len(crops), 3), dtype=np.uint8)
    rows = [[] for _ in crops]
    for i, crop in enumerate(crops):
        sheet[:crop.shape[0], i*stride:i*stride+crop.shape[1]] = crop
    for text, box, prob in read_ocr(engine, sheet):
        points = _augment_box_points(box)
        if points is None:
            continue
        index = int(points[:, 0].mean() // stride)
        if not 0 <= index < len(crops):
            continue
        local = points - (index * stride, 0)
        if local[:, 0].min() >= -4 and local[:, 0].max() <= crops[index].shape[1] + 4:
            rows[index].append((text, local, prob))
    return list(zip(crops, rows))


@lru_cache(maxsize=1)
def augment_catalog_titles():
    """辨識字典獨立於陣容評分。"""
    from tft_augment_learning import DATA
    from tft_strategy import clean
    return frozenset(clean(card["name"]) for card in DATA["cards"])


def confirmed_fight_or_flight(label, tile, known):
    """4-2 capture 20270101-123115. Verify four glyphs and both serif I's."""
    if (label not in ("或或跑II","或載或跑II","或戰或跑II")
            or "或戰或跑ii" not in known or not tile.size):
        return
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    ink = (gray >= 155).astype(np.uint8)
    ink[:, :w//6] = ink[:, w-w//6:] = 0
    x,y,width,height = cv2.boundingRect(ink)
    if (height < 17 or not .25*h <= height <= .85*h or abs(x+width/2-w/2) > .06*w
            or abs(y+height/2-h/2) > .18*h or not 4.48 <= width/height <= 4.66):
        return
    line = cv2.resize(ink[y:y+height,x:x+width]*255,(128,28),interpolation=cv2.INTER_AREA)
    # 8x8 luminance fingerprints of 或 戰 或 跑. Require each independently.
    for i, ref in enumerate((0x0cfe08e8ec0cfe16,0xa0f20efef664fe0a,0x0cfe08e8ec0cfe16,0xc0bef25aded4f00e)):
        sample = cv2.resize(line[:,28*i:28*i+28],(8,8),interpolation=cv2.INTER_AREA)
        code = int.from_bytes(np.packbits(sample > 125).tobytes(),"big")
        if (code ^ ref).bit_count() > 4:
            return
    bars = cv2.connectedComponentsWithStats((line[:,110:] >= 155).astype(np.uint8))[2][1:]
    if len(bars) != 2:
        return
    for left,top,bw,bh,area in bars:
        if not (4<=bw<=7 and 2<=top<=6 and 19<=bh<=23 and area>=.55*bw*bh):
            return
    return "或戰或跑II", (x,y,x+width,y+height)


def visible_augment_tier(label, tile, known):
    """Only restore a catalog II/III suffix with matching, isolated vertical strokes."""
    match = re.fullmatch(r"([一-鿿]{2,10})([I1|l]{0,3}|I川I|[！!]I)", label)
    if not match or not tile.size:
        return label
    stem, suffix = match.groups()
    if stem == "治愈靈球" and "治癒靈球ii" in known:
        stem = "治癒靈球"
        label = stem + suffix
    if suffix in ("II", "III") or not any(stem + "i"*n in known for n in (2, 3)):
        return label
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Avoid the animated frame. The stem and suffix must form one centred line.
    threshold = max(80, int(gray.max() * .62))
    mask = (gray >= threshold).astype(np.uint8)
    edge = w//6 if len(stem) <= 5 else w//12
    mask[:, :edge] = mask[:, w-edge:] = 0
    points = cv2.findNonZero(mask)
    if points is None:
        return label
    x, y, width, height = cv2.boundingRect(points)
    if (height < 11 or not .25*h <= height <= .85*h or abs(x+width/2-w/2) > .07*w
            or abs(y+height/2-h/2) > .20*h):
        return label
    bars = []
    right = x + width
    for left, top, bw, bh, area in sorted(cv2.connectedComponentsWithStats(mask)[2][1:],
                                         key=lambda row: -int(row[0]+row[2])):
        if left + bw != right and (not bars or not .04*height <= right-left-bw <= .30*height):
            break
        if not (.055*height <= bw <= .24*height and bh >= .70*height):
            break
        if area < .83*bw*bh:
            # Serif I: a centred, continuous stem with wider caps at both ends.
            glyph = mask[top:top+bh, left:left+bw]
            if (bw < 4 or area < .58*bw*bh or bh > .88*height
                    or not glyph[:, bw//2-1:bw//2+1].all()
                    or min(glyph[0].sum(), glyph[-1].sum()) < .85*bw
                    or glyph[bh//3:2*bh//3].mean() > .78):
                break
        if bars and (abs(top-bars[0][1]) > 2 or abs(bh-bars[0][3]) > 2 or abs(bw-bars[0][2]) > 1):
            break
        bars.append((left, top, bw, bh))
        right = left
    count = len(bars)
    # 稜彩尾碼可能被分成 I川I 或 ！I。只有原圖確實有三條獨立筆畫才能還原。
    if suffix in ("I川I", "！I", "!I") and count != 3:
        return label
    if count not in (2,3) or len(suffix) > count or stem + "i"*count not in known:
        return label
    # Require a gap to the last ideograph and a plausible width for the whole stem.
    ink = np.flatnonzero(mask[:, :right].any(axis=0))
    if (not len(ink) or not .05*height <= right-ink[-1]-1 <= .45*height
            or not .87 <= (ink[-1]-x+1)/(height*len(stem)) <= 1.24):
        return label
    return stem + "I"*count


def read_augment_card(engine, crop, known, *, rows=None, with_band=False, original=None):
    """只用卡片上方的標題比對名稱，保留說明供原本的決策流程讀取。"""
    from tft_strategy import clean

    if not crop.size:
        return ("", "", None) if with_band else ("", "")
    if rows is None:
        original = crop
        if crop.shape[1] < 450:
            crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        rows = read_ocr(engine, crop)
    lines = augment_lines(rows)
    limit = int(crop.shape[0] * .70)
    header = [(s, y, h) for s, y, h in lines if y < limit]
    title = ""
    start, end, height = 0, limit, 0
    words = [s for s, _, _ in lines]
    title_index = None

    def is_title(s):
        if not re.search(r"[\u4e00-\u9fffA-Za-z]", s) or re.fullmatch(r"[Il1|+]+", s):
            return False
        # 卡片圖示偶爾被讀成 Q、O 或 GD，不讓它搶走下方真正標題的位置。
        return not re.fullmatch(r"[A-Za-z]{1,2}", s) or clean(s) in known

    for i, (s, y, h) in enumerate(header):
        if not is_title(s):
            continue
        title = s
        title_index = i
        if i + 1 < len(header):
            tail, next_y, next_h = header[i + 1]
            joined = normalize_augment_ocr(s + tail)
            if next_y - y <= 1.65 * max(h, next_h) and (
                re.fullmatch(r"[IⅠⅡⅢ1l|+]{1,4}", tail)
                or (clean(s) not in known and clean(joined) in known)
            ):
                title = joined
                words[i + 1] = ""
        start, end = max(0, int(y - 1.1*h)), min(limit, int(y + 1.1*h))
        height = h
        break

    def result():
        if title_index is not None:
            words[title_index] = title
        text = title, " ".join(w for w in words if w) or title
        if not with_band:
            return text
        area = (start / crop.shape[0], end / crop.shape[0]) if height else None
        return (*text, area)

    if height:
        native = original if original is not None and original.size else crop
        ratio = len(native)/len(crop)
        native_band = native[round(start*ratio):round(end*ratio)]
        title = visible_augment_tier(title, native_band, known)
        verified = confirmed_fight_or_flight(title, native_band, known)
        if verified:
            title = verified[0]
    # 未命中時只檢查標題區，不讀取候選的攻略分數。
    if clean(title) in known or end <= start:
        return result()

    # 標點常被漏讀，僅還原文字、數字和等級完全相同的唯一名稱。
    def unpunctuated(s):
        return re.sub(r"[,，、。]", "", clean(s))

    plain = unpunctuated(title)
    matches = [key for key in known if plain and unpunctuated(key) == plain]
    if len(matches) == 1:
        title = re.sub(r"i{1,3}$", lambda m: m[0].upper(), matches[0])
        return result()

    band = cv2.cvtColor(crop[start:end], cv2.COLOR_BGR2GRAY)
    # 偵測框在放大後的卡片上，核對小字時回到原始像素，避免插值抹去筆畫。
    if original is not None and 0 < original.shape[0] < crop.shape[0] and height:
        scale = original.shape[0] / crop.shape[0]
        raw = original[int(start * scale):math.ceil(end * scale)]
        title = verify_augment_glyphs(title, known, cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), height * scale)
    if clean(title) not in known:
        title = verify_augment_glyphs(title, known, band, height)
    if clean(title) in known:
        return result()

    band = cv2.resize(band, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    band = cv2.cvtColor(cv2.normalize(band, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    retry_rows = read_ocr(engine, band)
    retry = [line for line in augment_lines(retry_rows) if is_title(line[0])]
    if retry:
        candidate = retry[0][0]
        if not title and len(candidate) >= 2 and re.search(r"[\u4e00-\u9fff]", candidate):
            title = candidate
            words.insert(0, title)
            _, y, h = retry[0]
            height = h / 1.6
            start, end = max(0, int((y-1.1*h)/1.6)), min(limit, int((y+1.1*h)/1.6))
        elif (title and re.fullmatch(r"[\u4e00-\u9fff]{2,}", title)
              and candidate.startswith(title) and re.fullmatch(r"I{1,3}|\+{1,2}", candidate[len(title):])):
            # 整卡漏框尾碼時，只在放大與原色標題列都明示完整同一尾碼後補回。
            # 不把 1、| 等模糊字形當作等級，也不改寫已有等級。
            enlarged, _ = _anchor_line(retry_rows, band.shape[1], len(band), 0)
            if enlarged == candidate:
                tile = crop[start:end]
                native, _ = _anchor_line(read_ocr(engine, tile), tile.shape[1], len(tile), 0)
                if native == candidate:
                    title = candidate
        elif title and clean(candidate) in known:
            # 補讀必須實際讀到完整名稱，只允許補一個漢字或校正一個形近字。
            if re.search(r"[I+]*$", candidate)[0] != re.search(r"[I+]*$", title)[0]:
                return result()
            if missing_augment_char(title, candidate) is not None or (
                len(candidate) == len(title) and re.findall(r"\d+", candidate) == re.findall(r"\d+", title)
                and sum(a != b for a, b in zip(candidate, title)) == 1
            ):
                title = candidate
    return result()


def same_augment_title(before, after, card, band, *, sending=False, text_box=None):
    """以原卡標題的亮字筆畫比對同一位置，容許少量動畫位移和背景亮度變化。"""
    if band is None or before.shape != after.shape:
        return False
    x, y, _ = card
    old, new = (augment_crop(img, x, y) for img in (before, after))
    h, w = old.shape[:2]
    top, bottom = round(band[0]*h), round(band[1]*h)
    pad = max(2, round(w * .012))
    left, right = 3*pad, w-3*pad
    if sending and text_box is not None:
        # 僅在原卡、新幀均完整讀回同名後使用。保留兩側一個字寬，不能裁掉等級或 +。
        x1, y1, x2, y2 = text_box
        margin = max(y2-y1, 3*pad)
        left, right = max(left, x1-margin), min(right, x2+margin)
        top, bottom = max(top, y1-pad), min(bottom, y2+pad)
        if left >= x1 or right <= x2 or top > y1 or bottom < y2:
            return False
    if top < 0 or bottom > h or bottom - top < 8 or w < 8 * pad:
        return False
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2*pad+1, 2*pad+1))

    def strokes(crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        return cv2.threshold(bright, 32, 255, cv2.THRESH_TOZERO)[1]

    ref = strokes(old)[top:bottom, left:right]
    if np.count_nonzero(ref) < max(24, ref.size * .01):
        return False
    # 送出時只在原卡內加倍搜尋半徑。逾時後的文字快取仍限原搜尋範圍。
    radius = 2 * pad if sending else pad
    y0 = max(0, top - radius)
    search = strokes(new)[y0:bottom+radius, left-radius:right+radius]
    scores = cv2.matchTemplate(search, ref, cv2.TM_CCORR_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    shifted = abs(dx - radius) > pad or abs(y0 + dy - top) > pad
    if score < (.96 if shifted else .91):
        return False
    # 全行相似仍可能多一個 + 或少一筆等級。比對對齊後局部增減的亮字。
    aligned = search[dy:dy+ref.shape[0], dx:dx+ref.shape[1]]
    changed = ((ref >= 80) & (aligned == 0)) | ((aligned >= 80) & (ref == 0))
    local = cv2.boxFilter(changed.astype(np.uint8), cv2.CV_32F, (3*pad, 3*pad), normalize=False)
    return local.max() < max(5, pad * pad * .5)


def augment_reroll_band(frame, cards, readings, index):
    """另兩格已讀標題只用來縮小搜尋範圍，不作為重抽格的身分證明。"""
    if len(cards) != 3 or len(readings) != 3 or not 0 <= index < 3:
        return None
    if readings[index][0] or any(b[0] - a[0] < .16 for a, b in zip(cards, cards[1:])):
        return None
    centers, heights = [], []
    for i, ((x, y, _), (title, _, band)) in enumerate(zip(cards, readings)):
        if i == index:
            continue
        if not title or not band or not 0 <= band[0] < band[1] <= .70:
            return None
        h = augment_crop(frame, x, y).shape[0]
        centers.append(int(max(.08, y-.21)*frame.shape[0]) + sum(band)*h/2)
        heights.append((band[1]-band[0])*h)
    span = min(heights)
    if span < 12 or abs(centers[0]-centers[1]) > .35*span:
        return None
    x, y, _ = cards[index]
    h = augment_crop(frame, x, y).shape[0]
    center = sum(centers)/2 - int(max(.08, y-.21)*frame.shape[0])
    if center < .5*span or center + .5*span > .70*h:
        return None
    return (center-.5*span)/h, (center+.5*span)/h


def _anchor_text(text):
    # 與首讀共用繁簡和全形轉換。覆核不能用猜字規則把數字、川或缺字補成等級。
    return normalize(text).translate(str.maketrans({"Ⅰ":"I", "Ⅱ":"II", "Ⅲ":"III", "Ｉ":"I", "＋":"+"}))


def _anchor_line(rows, w, height, top, scale=1.):
    """只合併同列緊鄰的標題和尾碼，重複框、跨行及任一低信心片段都拒絕。"""
    if not 1 <= len(rows) <= 3:
        return "", None
    pieces = []
    # 亮線動畫有時在卡片邊緣多讀出一個方塊。只忽略完全落在外側六分之一的
    # 獨立方塊，不忽略英數、等級、加號或標題旁的未知符號。
    for text, box, confidence in rows:
        points = _augment_box_points(box)
        if points is None:
            return "", None
        points = points / scale
        if (len(rows) > 1 and text in ("■", "□")
                and (points[:, 0].max() <= w/6 or points[:, 0].min() >= 5*w/6)):
            continue
        if not (.75 <= confidence <= 1) or not text:
            return "", None
        x, y = points.min(axis=0)
        right, bottom = points.max(axis=0)
        if (x < 0 or right > w or right-x < 1 or y < 0 or bottom > height
                or not .25*height <= bottom-y <= .85*height):
            return "", None
        pieces.append((x, right, (y+bottom)/2, bottom-y, _anchor_text(text), points))
    if not pieces:
        return "", None
    pieces.sort(key=lambda part: part[0])
    for prev, cur in zip(pieces, pieces[1:]):
        line_h = max(prev[3], cur[3])
        if not (-.10*line_h <= cur[0]-prev[1] <= .75*line_h
                and abs(cur[2]-prev[2]) <= .25*line_h and min(prev[3], cur[3]) >= .55*line_h):
            return "", None
    label = "".join(part[4] for part in pieces)
    pts = np.vstack([part[5] for part in pieces])
    if (np.ptp(pts[:, 0]) < 8 or abs((pieces[0][0]+pieces[-1][1])/2-w/2) > .18*w
            or abs(pts[:, 1].mean()-height/2) > .22*height
            or not .25*height <= np.ptp(pts[:, 1]) <= .85*height):
        return "", None
    # 拍號加單一漢字也是完整標題。仍需逐字相符、同格定位及末幀筆畫。
    if len(re.findall(r"[\u4e00-\u9fff]", label)) < 2 and not re.fullmatch(r"[1-9]/[1-9]拍", label):
        return "", None
    x, y, width, height = cv2.boundingRect(pts.astype(np.float32))
    return label, (x, top+y, x+width, top+y+height)


def _retry_title_glyph(label, expected, known_titles):
    """一字差只觸發同格放大，不能用字典自動替換讀值。"""
    if (len(label) < 4 or len(label) != len(expected)
            or not re.fullmatch(r"[一-鿿]+", label + expected)
            or sum(x != y for x, y in zip(label, expected)) != 1):
        return False
    names = {_anchor_text(t) for t in known_titles if isinstance(t, str)}
    if label in names or expected not in names:
        return False
    return not any(t != expected and len(t) == len(label)
                   and sum(x != y for x, y in zip(label, t)) == 1 for t in names)


def augment_anchor_detail(frame, card, band, engine, *, expected="", expires=None, reference=None,
                          retry_blank=False, known_titles=()):
    """只讀原格標題列，不從說明、卡片圖示或鄰卡猜名稱。"""
    crop = augment_crop(frame, *card[:2])
    h, w = crop.shape[:2]
    top = round(band[0]*h)
    tile = crop[top:round(band[1]*h)]
    if tile.shape[0] < 8 or not w:
        return "", None
    engine = getattr(engine, "title_reader", engine)
    rows = read_ocr(engine, tile)
    if expected == "或戰或跑II" and len(rows) == 1 and rows[0][2] >= .70:
        verified = confirmed_fight_or_flight(_anchor_text(rows[0][0]),tile,known_titles)
        if verified:
            x,y,right,bottom = verified[1]
            return verified[0], (x,top+y,right,top+bottom)
    original = _anchor_line(rows, w, len(tile), top)
    label = visible_augment_tier(original[0], tile, known_titles)
    if label != original[0]:
        print(f"[海克斯標題] 原字={original[0]!r} 尾碼筆畫={label!r}")
        original = label, original[1]
    if (expected and original[1] and label != expected and missing_augment_char(label, expected) is not None
            and re.fullmatch(r"[一-鿿]+", expected) and expected in known_titles and label not in known_titles):
        _, y1, _, y2 = original[1]
        restored = verify_augment_glyphs(label, known_titles, cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY), y2-y1)
        if restored == expected:
            print(f"[海克斯標題] 缺字筆畫覆核 {label!r} → {restored!r}")
            label = restored
            original = label, original[1]
    if expected and not label:
        print(f"[海克斯標題] {'原幀' if reference is None else '新幀'} 預期={expected!r} "
              f"標題帶={top}:{top+len(tile)} OCR框數={len(rows)} "
              f"片段={[(str(s)[:20], round(float(p), 2)) for s, _, p in rows[:4]]}")
    # 原尺寸只讀出部分文字時，重讀整個標題。不可覆蓋已讀到的衝突等級或加號。
    partial = (label and label != expected and not re.search(r"[I+0-9]$", label)
               and (expected.startswith(label) or expected.endswith(label)))
    # 只補救完全沒有框的原幀。低信心、跨行或衝突框不得視為空白。
    glyph_retry = _retry_title_glyph(label, expected, known_titles)
    if (expected and (partial or glyph_retry or (retry_blank and not rows and reference is None))
            and expires is not None and time.monotonic() < expires):
        if reference:
            x1, y1, x2, y2 = reference
            margin = max(y2-y1, 3*round(w*.012))
            tile = tile.copy()
            tile[:, :max(0, x1-margin)] = 0
            tile[:, x2+margin:] = 0
        if glyph_retry:
            # During the reveal animation the entire line may be dim.
            gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            lo, hi = np.percentile(gray, (70, 99))
            if 20 <= hi-lo and hi < 150:
                contrast = np.clip((gray.astype(np.float32)-lo)*255/(hi-lo), 0, 255).astype(np.uint8)
                tile = cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)
        large = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        retry = _anchor_line(read_ocr(engine, large), w, len(tile), top, scale=2.)
        print(f"[海克斯標題] 放大覆核 預期={expected!r} 首讀={label!r} 放大={retry[0]!r} 框={retry[1]}")
        if retry[0] == expected:
            if glyph_retry and (not original[1] or not retry[1] or
                                max(abs(a-b) for a,b in zip(original[1], retry[1])) > max(4, round(.024*w))):
                return original
            return retry
        if not rows and retry[0]:
            return retry  # 已明讀到其他標題，交給呼叫端拒絕，不能改走像素重試。
    return original


def read_augment_anchor(frame, card, band, engine):
    return augment_anchor_detail(frame, card, band, engine)[0]


def log_augment_titles(stage, labels, known):
    """保留摘要的缺標題標記，另記有文字但無法對表的卡位。"""
    from tft_strategy import clean
    missing = [i for i, title in enumerate(labels, 1) if not title]
    unmatched = {i: title for i, title in enumerate(labels, 1) if title and clean(title) not in known}
    if missing:
        print(f"[海克斯] 未命中攻略表 {stage} 無標題卡位={missing}")
    if unmatched:
        print(f"[海克斯] {stage} 已讀但未匹配={unmatched}")


def recover_augment_titles(frame, cards, readings, engine):
    """三格均漏讀時，以原尺寸直排重讀標題。只回傳三張同列且各有唯一標題的結果。"""
    if (len(cards) != 3 or len(readings) != 3 or any(t or b for t, _, b in readings)
            or any(b[0]-a[0] < .16 for a, b in zip(cards, cards[1:]))):
        return None
    crops = [augment_crop(frame, *card[:2]) for card in cards]
    if any(not c.size for c in crops):
        return None
    stride = max(int(.70*len(c)) for c in crops) + 16
    sheet = np.zeros((3*stride, max(c.shape[1] for c in crops)), np.uint8)
    for i, crop in enumerate(crops):
        gray = cv2.cvtColor(crop[:int(.70*len(crop))], cv2.COLOR_BGR2GRAY)
        sheet[i*stride:i*stride+len(gray), :gray.shape[1]] = gray
    rows = [[] for _ in cards]
    for text, box, score in read_ocr(engine, cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)):
        if score < .55:
            continue
        pts = _augment_box_points(box)
        if pts is None or not (.55 <= score <= 1):
            return None
        idx = int(pts[:, 1].mean() // stride)
        if not 0 <= idx < 3:
            return None
        h, w = crops[idx].shape[:2]
        y = pts[:, 1].mean() - idx*stride
        height = np.ptp(pts[:, 1])
        if not .25*h <= y < .70*h:
            continue
        label = re.sub(r"\s+", "", text)
        if (score < .85 or len(re.findall(r"[\u4e00-\u9fff]", label)) < 2
                or abs(pts[:, 0].mean()-w/2) > .15*w or not .035*h <= height <= .11*h
                or y+1.1*height > .70*h):
            return None
        rows[idx].append((label, (y-1.1*height)/h, (y+1.1*height)/h))
    if any(len(row) != 1 for row in rows):
        return None
    recovered = []
    for i, row in enumerate(rows):
        label, top, bottom = row[0]
        full = (label + " " + readings[i][1]).strip()
        recovered.append((label, full, (top, bottom)))
    for i in range(3):
        peers = recovered.copy()
        peers[i] = ("", "", None)
        if augment_reroll_band(frame, cards, peers, i) is None:
            return None
    return recovered


@lru_cache(maxsize=1)
def _augment_cpu_engine():
    # 單一子程序串行處理小裁切，避免三套推論執行緒池同時搶佔整台 CPU。
    engine = load_ocr_engine("cpu", cpu_threads=2)
    if engine is None:
        raise RuntimeError("海克斯補讀無法載入 CPU OCR")
    return engine


def _read_isolated_card(crop, rows, known, original, label):
    # 子程序只看原格截圖與首讀文字，不接觸主程序的 CUDA 工作階段或輸入。
    def ocr(image):
        print(f"[海克斯] {label} 開始標題 CPU OCR", flush=True)
        return _small_text_ocr(image, 192, raw=True)

    return read_augment_card(ocr, crop, known, rows=rows, with_band=True, original=original)


def _read_isolated_ocr(image, title=False):
    # 子程序只回傳可序列化的文字框，不傳出引擎或操作畫面。
    if title:
        return _small_text_ocr(image, 192)
    return read_ocr(_augment_cpu_engine(), image)


def _small_text_ocr(image, short_side, *, raw=False):
    """單工子程序內限定短文字條的偵測尺寸。完整按鈕、商店與棋名面板不共用此設定。"""
    engine = _augment_cpu_engine()
    def invoke():
        return engine(image) if raw else read_ocr(engine, image)
    detector = getattr(engine, "text_det", None)
    old = getattr(detector, "limit_side_len", None)
    if getattr(detector, "limit_type", None) != "min" or old != 736:
        return invoke()
    try:
        detector.limit_side_len = short_side
        return invoke()
    finally:
        detector.limit_side_len = old


def _read_level_tile(image):
    return _small_text_ocr(image, 224)


def _read_match_tile(image, device, short_side=None):
    if short_side is not None:
        return _small_text_ocr(image, short_side)
    return read_ocr(_client_engine(device), image)


class MatchFrameExpired(Exception):
    """整幀作廢，不能把中斷視為商店關閉或空格。"""


class MatchProgress:
    """由前景監看執行緒定位主迴圈長時間未返回的位置，不讀區域變數。"""
    def __init__(self):
        self.owner = threading.get_ident()
        self.frame = None
        self.next_report = 0.
        self.last_stage = None
        self.next_stage_log = 0.

    def begin(self, game, stage, now):
        self.frame = (game, stage, now) if game else None

    def observed(self, game, stage, started, now):
        # 有些操作會直接進入下一輪，無法靠迴圈尾端的 LIVE 紀錄判斷存活。
        self.begin(game, stage, started)
        if self.last_stage != (game, stage) or now >= self.next_stage_log:
            self.last_stage = (game, stage)
            self.next_stage_log = now + 30
            print(f"[對局進度] {time.strftime('%H:%M:%S')} 第{game}場 回合={stage} "
                  f"取幀至辨識={now-started:.2f}s", flush=True)

    def check(self, now):
        frame = self.frame
        if frame is None or now - frame[2] < 15 or now < self.next_report:
            return
        self.next_report = now + 30
        current = sys._current_frames().get(self.owner)
        trace = []
        while current is not None and len(trace) < 6:
            trace.append(f"{current.f_code.co_name}@{current.f_lineno}")
            current = current.f_back
        game, stage, start = frame
        print(f"[對局停滯] {time.strftime('%H:%M:%S')} 第{game}場 上次回合={stage} "
              f"單輪耗時={now-start:.1f}s 位置={' ← '.join(trace)}", flush=True)


class AugmentReader:
    """同時只補讀一格。原生 OCR 或字形比對卡住時，整個子程序連同待回傳的資料一起丟棄。"""

    def __init__(self):
        self.pool = None
        self.shop_titles = {}
        # The live loop supplies a lightweight progress callback. It only
        # refreshes the dashboard while isolated OCR is running.
        self.heartbeat = None

    def close(self):
        self.shop_titles.clear()
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None

    def _heartbeat(self, label):
        callback = self.heartbeat
        if callback is not None:
            try:
                callback(label)
            except Exception:
                pass

    def read(self, crop, rows, known, original, label, safe, deadline):
        return self._run(_read_isolated_card, (crop, rows, known, original, label),
                         label, safe, deadline, 8.)

    def augment_sheet_engine(self, stage, kind, safe, deadline):
        """首讀與全格補讀同樣在子程序執行，不能把逾時當成空白候選。"""
        def engine(sheet):
            start = time.monotonic()
            label = f"{stage} {kind} {sheet.shape[1]}x{sheet.shape[0]}"
            rows = self._run(_read_isolated_ocr, (sheet,), label, safe, deadline, 8.)
            now = time.monotonic()
            if rows is None or now >= deadline or not safe():
                raise MatchFrameExpired
            print(f"[海克斯] {label} 框數={len(rows)} 耗時={now-start:.2f}s "
                  f"剩餘={deadline-now:.2f}s", flush=True)
            return [(box, text, score) for text, box, score in rows], None
        return engine

    def match_engine(self, stage, device, safe, deadline):
        """沿用回合辨識子程序，只傳送裁切。保留 RapidOCR 的文字框與分數。"""
        def engine(tile, *, short_side=None, field="對局", backend=device):
            label = f"{stage} {field}OCR {tile.shape[1]}x{tile.shape[0]}"
            args = (tile, backend) if short_side is None else (tile, backend, short_side)
            rows = self._run(_read_match_tile, args, label, safe, deadline, 6.)
            if rows is None or time.monotonic() >= deadline or not safe():
                print(f"[對局恢復] {time.strftime('%H:%M:%S')} {label} 中止，整幀作廢", flush=True)
                raise MatchFrameExpired
            return [(box, text, score) for text, box, score in rows], None
        # 2K 血量欄 111×1340 如按預設短邊 736 放大，長邊會接近 8900。
        engine.hp_reader = lambda tile: engine(tile, short_side=160, field="血量", backend="cpu")
        engine.balance_reader = lambda tile: engine(tile, short_side=192, field="金幣", backend="cpu")
        # 兩個商店按鈕保留原尺寸、字串與門檻，和數字共用常駐雙執行緒 CPU 模型。
        engine.shop_reader = lambda tile: engine(tile, field="商店按鈕", backend="cpu")
        engine.unit_title_reader = lambda tile: engine(tile,short_side=112,field="棋名條",backend="cpu")
        def shop_title(slot, tile):
            # 只給 HUD 初讀去重。送出前、買入結果、卡圖與金幣仍獨立核對。
            now = time.monotonic()
            if now >= deadline or not safe():
                raise MatchFrameExpired
            prior = self.shop_titles.get(slot)
            if prior is not None:
                old_stage, at, image, text = prior
                if old_stage == stage and 0 <= now-at < 6 and np.array_equal(image,tile):
                    return text
            text = normalize(extract_ocr_text(engine, tile))
            if text:
                self.shop_titles[slot] = stage, now, tile.copy(), text
            else:
                self.shop_titles.pop(slot, None)
            return text
        engine.shop_title = shop_title
        return engine

    def board_engine(self, stage, device, safe, deadline):
        """回合列用小尺寸 CPU OCR，商店維持原尺寸。兩者共用本次覆核期限。"""
        expires = min(deadline, time.monotonic() + 6.)
        engine = self.match_engine(stage, device, safe, expires)

        def stage_reader(tile):
            rows = self._run(_read_isolated_ocr, (tile, True), f"{stage} 棋盤回合", safe, expires, 4.)
            if rows is None or time.monotonic() >= expires or not safe():
                raise MatchFrameExpired
            return [(box, text, score) for text, box, score in rows], None

        engine.stage_reader = stage_reader
        return engine

    def economy_engine(self, stage, action, safe, deadline, *, level_strip=False):
        """共用常駐 CPU OCR。整組最多八秒，單張最多四秒，逾時不能解釋為空格。"""
        expires = min(deadline, time.monotonic() + 8.)
        def engine(tile, *, digits=False, xp=False):
            label = f"{stage} {action} 經濟OCR {tile.shape[1]}x{tile.shape[0]}"
            fn = _read_level_tile if level_strip or xp else _read_isolated_ocr
            args = (tile, True) if digits else (tile,)
            rows = self._run(fn, args, label, safe, expires,
                             7. if self.pool is None else 4.)
            if rows is None or time.monotonic() >= expires or not safe():
                print(f"[經濟覆核] {label} 逾時或控制中斷，丟棄本次結果")
                raise MatchFrameExpired
            return [(box, text, score) for text, box, score in rows], None
        if not level_strip:
            # 只縮短送出後回合、金幣與經驗小框的處理。不縮牌名或按鈕，仍共用同一時限。
            engine.digit_reader = lambda tile: engine(tile, digits=True)
            engine.xp_reader = lambda tile: engine(tile, xp=True)
        return engine

    def verify(self, before, card, band, stage, capture, safe, deadline, **kwargs):
        # 覆核所需的標題、回合、商店 OCR 都必須可中斷。逾時不能當作空字串再重試。
        expires = min(deadline, time.monotonic() + 8.)
        calls = 0

        def engine(tile, *, title=False):
            nonlocal calls
            calls += 1
            label = f"{stage} 覆核OCR#{calls} 區域={tile.shape[1]}x{tile.shape[0]}"
            start = time.monotonic()
            # 首次建立 Windows 子程序及載入 CPU 模型需要額外時間，仍共用 8 秒總額。
            rows = self._run(_read_isolated_ocr, (tile, title), label, safe, expires,
                             7. if self.pool is None else 4.)
            if rows is None:
                raise TimeoutError
            print(f"[海克斯] {label} 框數={len(rows)} 耗時={time.monotonic()-start:.2f}s")
            return [(box, text, score) for text, box, score in rows], None

        engine.title_reader = lambda tile: engine(tile, title=True)
        try:
            return verify_augment_target(before, card, band, stage, engine, capture, expires, **kwargs)
        except TimeoutError:
            return "覆核OCR中止，重新觀察"

    def observe(self, frame, mode, after_result, probe, safe, device="cpu", replay_check=False):
        start = time.monotonic()
        limit = 12. if self.pool is None else 6.
        result = self._run(_isolated_client_scan, (frame, mode, after_result, probe, device, replay_check),
                           "重排複讀" if replay_check else "回合與戰績辨識", safe, start+limit, limit)
        age = time.monotonic()-start
        if result is None or age >= 5.:
            # 冷啟可留用已就緒的引擎，但不能用舊畫面按鍵或回報名次。
            print(f"[續排恢復] {time.strftime('%H:%M:%S')} 耗時={age:.2f}s "
                  f"重建辨識={self.pool is None}，丟棄舊幀", flush=True)
            return None
        return result

    def _run(self, fn, args, label, safe, deadline, limit):
        start = time.monotonic()
        expires = min(deadline, start + limit)
        last_heartbeat = start - 1.0
        try:
            if start >= expires or not safe():
                return None
            if self.pool is None:
                self.pool = multiprocessing.get_context("spawn").Pool(1)
            job = self.pool.apply_async(fn, args)
            while True:
                remaining = expires - time.monotonic()
                now = time.monotonic()
                if now - last_heartbeat >= .8:
                    self._heartbeat(f"{label}（辨識中，剩餘 {max(0, remaining):.1f}s）")
                    last_heartbeat = now
                if remaining <= 0 or not safe():
                    reason = "逾時" if remaining <= 0 else "控制狀態改變"
                    break
                if job.ready():
                    result = job.get()
                    if time.monotonic() < expires and safe():
                        return result
                    reason = "結果已過期或控制狀態改變"
                    break
                job.wait(min(.05, remaining))
        except Exception as exc:
            reason = f"補讀程序異常 {type(exc).__name__}: {exc}"
        tag = ("經濟覆核" if "經濟OCR" in label else "對局恢復" if fn is _read_match_tile
               else "續排恢復" if fn is _isolated_client_scan else "海克斯")
        print(f"[{tag}] {label} {reason} 耗時={time.monotonic()-start:.2f}s，丟棄整組並重新觀察",
              flush=True)
        self.close()
        return None


def read_augment_choices(frame, cards, scans, known, engine, safe, *, reader=None, deadline=None, stage=""):
    """每次補讀前後確認控制權及原始期限，過期時不再處理後面的卡。"""
    readings = []
    for i, ((crop, rows), (x, y, _)) in enumerate(zip(scans, cards)):
        if not safe():
            return None
        start = time.monotonic()
        original = augment_crop(frame, x, y)
        if reader is None:
            reading = read_augment_card(engine, crop, known, rows=rows, with_band=True, original=original)
        else:
            label = f"{stage} 第{i+1}格補讀"
            reading = reader.read(crop, rows, known, original, label, safe, deadline)
            if reading is None:
                return None
        readings.append(reading)
        if not safe():
            print(f"[海克斯] 第{i+1}格補讀後停止 耗時={time.monotonic()-start:.2f}s，控制狀態或期限已變")
            return None
    return readings if len(readings) == len(cards) else None


def retry_augment_text(cache, frame, stage, cards):
    """慢讀逾時後僅供下一幀重用文字。三張卡位與標題都要重新確認，不沿用決策。"""
    if cache is None or len(cards) != 3:
        return None
    old_frame, old_stage, old_cards, readings = cache
    if stage != old_stage or len(old_cards) != len(cards):
        return None
    for card, old, (title, _, band) in zip(cards, old_cards, readings):
        if not title or abs(card[0]-old[0]) > .01 or abs(card[1]-old[1]) > .01:
            return None
        if not same_augment_title(old_frame, frame, old, band):
            return None
    return readings


def verify_augment_target(before, card, band, stage, engine, capture, expires, *,
                          reroll_band=None, expected_title="", require_text=False, known_titles=()):
    """僅重看畫面，不能以等待時間取代卡片身分。回傳原因供送出紀錄使用。"""
    if not stage:
        return "缺少原始回合"
    anchor = ""
    if band is None:
        if reroll_band is None:
            return "無標題定位"
        if time.monotonic() >= expires:
            return "畫面已過期"
        band = reroll_band
        anchor = read_augment_anchor(before, card, band, engine)
        if not anchor:
            return "重抽原格標題未確認"
    h, w = before.shape[:2]
    stage_roi = np.s_[:int(.043*h), int(.39*w):int(.465*w)]
    shop_roi = np.s_[int(.805*h):, int(.145*w):int(.25*w)]
    detail = None
    reason = ""
    expected = _anchor_text(expected_title)
    for attempt in range(2):
        if attempt:
            time.sleep(.08)
        if time.monotonic() >= expires:
            return "畫面已過期"
        recent = capture()
        if recent is None or recent.shape != before.shape:
            return "視窗或控制狀態已變"
        same = same_augment_title(before, recent, card, band, sending=True)
        text_box = None
        if expected and (not same or require_text or reason == "驗證期間換牌"):
            # 整列可能包含動畫。原圖及新幀均須重讀到決策原文，不做近似配對。
            if detail is None:
                detail = augment_anchor_detail(before, card, band, engine, expected=expected, expires=expires,
                                               retry_blank=not require_text, known_titles=known_titles)
                print(f"[海克斯標題] {stage} 原格={card[0]:.3f} 預期={expected!r} 原幀={detail[0]!r} 框={detail[1]}")
            if time.monotonic() >= expires:
                return "畫面已過期"
            original, text_box = detail
            if not original and not require_text:
                reason = "所選卡標題不符"
                continue
            if original != expected or text_box is None:
                return "所選卡標題不符"
            fresh, fresh_box = augment_anchor_detail(recent, card, band, engine, expected=expected,
                                                    expires=expires, reference=text_box, known_titles=known_titles)
            if time.monotonic() >= expires:
                return "畫面已過期"
            if fresh and fresh != expected:
                print(f"[海克斯標題] {stage} 新幀名稱衝突={fresh!r}")
                return "所選卡標題已變"
            radius = 2 * max(2, round(augment_crop(before, *card[:2]).shape[1] * .012))
            shift = max(abs(a-b) for a, b in zip(text_box, fresh_box)) if fresh_box is not None else None
            same = (fresh == expected and shift is not None and shift <= radius
                    and same_augment_title(before, recent, card, band, sending=True, text_box=text_box))
            if not same:
                print(f"[海克斯標題] {stage} 第{attempt+1}次 新幀={fresh!r} 框={fresh_box} "
                      f"位移={shift} 上限={radius} 筆畫={'未比對' if shift is None or shift > radius else '不符'}")
        if not same or (require_text and not expected):
            reason = "所選卡標題不符"
            continue
        # 原圖已確認回合與商店，像素完全一致才沿用該區的 OCR。
        if not np.array_equal(before[shop_roi], recent[shop_roi]) and shop_visible(recent, engine):
            return "商店已開啟"
        observed = stage if np.array_equal(before[stage_roi], recent[stage_roi]) else match_stage(
            recent, getattr(engine, "title_reader", engine))
        if observed and observed != stage:
            return "回合已變"
        if not observed:
            reason = "回合未讀到"
            continue
        if anchor:
            observed_title = read_augment_anchor(recent, card, band, engine)
            if time.monotonic() >= expires:
                return "畫面已過期"
            if observed_title and observed_title != anchor:
                return "重抽原格標題已變"
            if not observed_title:
                reason = "重抽原格標題未讀到"
                continue
        # OCR 也可能耗時，送出前再以新截圖確認相同標題仍在。
        if time.monotonic() >= expires:
            return "畫面已過期"
        final = capture()
        if time.monotonic() >= expires:
            return "畫面已過期"
        if final is None or final.shape != before.shape:
            return "視窗或控制狀態已變"
        if not same_augment_title(before, final, card, band, sending=True, text_box=text_box):
            print(f"[海克斯標題] {stage} 第{attempt+1}次 末幀筆畫不符 預期={expected!r} 框={text_box}")
            reason = "驗證期間換牌"
            continue
        stage_diff, shop_diff = (cv2.absdiff(recent[roi], final[roi]).mean() for roi in (stage_roi, shop_roi))
        if stage_diff > 6 or shop_diff > 6:
            print(f"[海克斯覆核] {stage} 第{attempt+1}次 末幀差異 回合={stage_diff:.2f} 商店={shop_diff:.2f} 上限=6")
            reason = "驗證期間回合或商店畫面變動"
            continue
        if text_box is not None:
            print(f"[海克斯] {stage} 原格標題補驗通過 {expected!r}")
        return "通過"
    return reason


def score_augment_card(
    title: str,
    full_text: str = "",
    *,
    guide=None,
    stage: str = "2-1",
    hp=100,
    board_traits=(),
) -> float:
    """輕量海克斯評分器（0..100）：結合攻略命中加分 + 經濟/戰力/裝備/轉職語意與當前血量階段。"""
    from tft_strategy import clean as _clean_aug

    t_norm = normalize_augment_ocr(title)
    f_norm = normalize_augment_ocr(full_text or title)
    if not t_norm and not f_norm:
        return 40.0

    score = 58.0
    q = _clean_aug(t_norm)
    q_base = re.sub(r"(?:iii|ii|i|\+)+$", "", q)

    # 1. 攻略庫匹配加分
    if guide is not None:
        aug_map = getattr(guide, "augments", None) or {}
        for cand_q in (q, q_base):
            if cand_q and cand_q in aug_map:
                row = aug_map[cand_q]
                score += 28.0 if row.get("stage") == stage else 18.0
                break
        else:
            g_pool = getattr(guide, "global_augments", None) or {}
            stage_pool = {k: sc for (st, k), sc in g_pool.items() if st == stage} or {
                k: sc for (st, k), sc in g_pool.items() if st is None
            }
            if stage_pool:
                matched_sc = stage_pool.get(q) if q in stage_pool else stage_pool.get(q_base)
                if matched_sc is not None:
                    vals = sorted(stage_pool.values())
                    med = vals[len(vals) // 2]
                    low_q = vals[max(0, int(len(vals) * 0.25))]
                    if matched_sc >= med:
                        score += 16.0
                    elif matched_sc < low_q:
                        score -= 8.0

    # 2. 語意關鍵字評分（對齊回合階段與血量危機度）
    combined = f"{t_norm} {f_norm}"
    major = int(stage[0]) if (stage and stage[0].isdigit()) else 3
    safe_hp = 100 if hp is None else int(hp)

    econ_kws = ("金幣", "利息", "經驗", "升級", "免費刷新", "對沖", "清晰頭腦", "耐心", "投資", "富貴", "買一送一", "儲蓄")
    combat_kws = ("攻擊", "法術", "攻速", "暴擊", "護盾", "生命", "治療", "吸血", "防禦", "雙防", "傷害", "飛升", "珠光", "戰鬥", "治癒")
    item_kws = ("裝備", "組件", "成裝", "聖光", "光明", "神器", "鐵砧", "鍛造", "潘朵拉", "竊賊", "手套", "百寶袋")
    emblem_kws = ("徽章", "紋章", "之冕", "之魂", "轉職")

    if any(k in combined for k in econ_kws):
        if major <= 2 and safe_hp >= 65:
            score += 18.0
        elif major == 3 and safe_hp >= 55:
            score += 8.0
        elif major >= 4 or safe_hp <= 40:
            score -= 14.0

    if any(k in combined for k in combat_kws):
        if major >= 4 or safe_hp <= 50:
            score += 19.0
        elif major == 3:
            score += 15.0
        else:
            score += 10.0

    if any(k in combined for k in item_kws):
        score += 16.0

    if any(k in combined for k in emblem_kws):
        comp_name = (getattr(guide, "comp", None) or {}).get("name", "") if guide is not None else ""
        trait_tokens = [str(tr) for tr in board_traits if tr]
        if comp_name:
            trait_tokens.append(comp_name[:2])
        if any(tok and tok in combined for tok in trait_tokens):
            score += 22.0
        elif major >= 3 or comp_name:
            score -= 14.0

    return float(max(0.0, min(100.0, round(score, 1))))


def decide_augment_action(
    card_texts,
    *,
    guide=None,
    stage: str = "2-1",
    hp=100,
    rerolled_slots=frozenset(),
    board_traits=(),
) -> tuple[str, int, list[float]]:
    """海克斯決策：有 >=70 分直接秒選；否則僅重抽 <55 分的弱格（每格最多 1 輪），絕不全洗好卡。"""
    scores = [
        score_augment_card(title, full, guide=guide, stage=stage, hp=hp, board_traits=board_traits)
        for title, full in card_texts
    ]
    if not scores:
        return "WAIT", 0, []
    best_i = max(range(len(scores)), key=lambda i: scores[i])
    if scores[best_i] >= 70.0:
        return "PICK", best_i, scores
    weak = [i for i, sc in enumerate(scores) if sc < 55.0 and i not in rerolled_slots]
    if weak:
        reroll_i = min(weak, key=lambda i: scores[i])
        return "REROLL", reroll_i, scores
    return "PICK", best_i, scores


def session_parent_ocr(device, backend, session):
    """Keep one full CUDA OCR copy in the match worker on small GPUs."""
    if session and str(device).startswith("cuda"):
        total = torch.cuda.get_device_properties(device).total_memory
        if total <= 8 * 1024**3:
            print("[OCR] 顯存不超過 8 GiB，對局子程序保留 GPU，主程序輔助讀取用兩執行緒 CPU")
            return _augment_cpu_engine()
    return load_ocr_engine(backend)


def main():
    parser = argparse.ArgumentParser(description="TFT 果蠅代理 v3")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observe-only", action="store_true", help="鎖定觀察模式，停用 F6、F7、F8")
    mode.add_argument("--test-match", type=int, metavar="HWND", help="限指定前景 TFT 對局，測一次買棋與升級後鎖定觀察")
    mode.add_argument("--play-match", type=int, metavar="HWND", help="限本場獨立版 TFT，離開前景停止，不續排")
    parser.add_argument("--recycle-test",action="store_true",help="一般連戰測試一次裝備回收，保留局部驗證圖")
    parser.add_argument("--equipped-only",action="store_true",help="測試只用已持有組件的候補，不另放測試組件")
    mode.add_argument("--normal-session", type=int, metavar="HWND", help="獨立版 TFT 自動連戰，搭配 --ranked 可切換積分對戰")
    parser.add_argument("--ranked", action="store_true", help="切換為積分對戰連戰模式")
    parser.add_argument("--resume-stage",help="重啟一般連戰時，僅接回已確認的同一回合或下一回合")
    parser.add_argument("--wait-opening", action="store_true", help="僅等待手動進入第一階段，限一場")
    parser.add_argument("--image", type=Path, help="離線單張截圖測試（不操作、不學習）")
    parser.add_argument("--baseline", action="store_true", help="忽略攻略，使用純基準族群")
    parser.add_argument("--autonomous", action="store_true", help="PPO 自主推演，24576 預設使用五套過渡攻略")
    parser.add_argument("--no-five-routes", action="store_true", help="停用五選一攻略，保留原有戰力推演")
    parser.add_argument("--think-mode", dest="think_mode", action="store_true", default=True, help="啟用攻略動態 Top-3 參考＋多步推演思考大腦（預設開啟）")
    parser.add_argument("--no-think-mode", dest="think_mode", action="store_false", help="停用多步推演思考引擎，退回單步反射模式")
    parser.add_argument("--brain", choices=("ppo", "commander", "auto"), default="ppo", help="決策大腦引擎（預設 ppo 端到端大腦，缺權重時自動退回 commander）")
    parser.add_argument("--legacy-brain", action="store_true", help="停用統一評分＋離線果蠅指揮官，改回舊規則模式")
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
    queue_mode = "ranked" if args.ranked else "normal"
    mode_name = "積分" if args.ranked else "一般"
    session = NormalSession(queue_mode=queue_mode) if args.normal_session is not None else None
    if args.resume_stage and (not session or not re.fullmatch(r"[1-9]-[1-7]",args.resume_stage)):
        parser.error("--resume-stage 需搭配 --normal-session 並指定一般場回合")
    if session:
        args.play_match = args.normal_session
    if args.test_match is not None:
        if args.test_match <= 0 or args.image:
            parser.error("請指定有效的對局視窗")
    if args.play_match is not None and (args.play_match <= 0 or args.image):
        parser.error("請指定有效的對局視窗")
    ranked_stop = None
    if args.play_match or args.test_match:
        # 只允許一個單場代理擁有此視窗，控制代碼由系統於程序結束時釋放。
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        mutex = kernel.CreateMutexW
        mutex.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        mutex.restype = wintypes.HANDLE
        match_handle = mutex(None, False, f"Local\\TFTFlyMatch_{args.play_match or args.test_match}")
        if not match_handle or ctypes.get_last_error() == 183:
            parser.error("無法取得獨佔權，請確認沒有另一個單場代理正在執行")
        if session and args.ranked and args.autonomous:
            # 同一個 TFT 視窗共用手動重設事件。前端可在模型載入期間先要求停止。
            kernel.CreateEventW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
            kernel.CreateEventW.restype = wintypes.HANDLE
            ranked_stop = kernel.CreateEventW(None, True, False, f"Local\\TFTFlyRankedStop_{args.play_match}")
            if not ranked_stop:
                raise ctypes.WinError(ctypes.get_last_error())

    def dashboard_stop_requested():
        return ranked_stop and kernel.WaitForSingleObject(wintypes.HANDLE(ranked_stop), 0) == 0

    if dashboard_stop_requested():
        return
    locked = args.observe_only or args.test_match is not None or args.play_match is not None
    if not BEST_PT.exists():
        raise FileNotFoundError(f"找不到 {BEST_PT}，請先確認訓練已完成")

    device = resolve_device(args.device)
    yolo = YOLO(str(BEST_PT))
    carousel_cpu = None
    ocr_engine = session_parent_ocr(device, args.device, session)
    if ocr_engine is None:
        raise RuntimeError("無法載入 RapidOCR")
    meta_guard = ChokoMetaGuard(None if args.baseline else META_FILE)
    pop = FlyPopulationManager(pop_dir=meta_guard.pop_dir, meta_version=meta_guard.meta_version, pop_size=4, device=device)
    queue_mgr = AutoQueueManager()
    learner = NormalSessionLearner(pop) if session else None
    last_pn = None
    hp, gold = None, None
    last_capture_region = None
    last_yolo_boxes = []
    last_det_counts = {}

    live_bridge = None
    if not args.legacy_brain:
        from tft_live_bridge import LiveCommanderBridge
        live_bridge = LiveCommanderBridge(
            BASE_DIR,
            brain=args.brain,
            device=device,
            autonomous=bool(args.autonomous or args.baseline),
            think_mode=bool(args.think_mode),
        )
        if args.baseline:
            live_bridge.think_engine.power_search = False
            live_bridge.think_engine.catalog.combat_v2 = False
            live_bridge.position_model = {}
        elif (args.autonomous and not args.no_five_routes and live_bridge.think_mode
              and live_bridge.think_engine.power_search):
            try:
                live_bridge.think_engine.enable_five_routes()
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                print(f"[五套營運] 資料載入失敗，沿用原本戰力推演 {exc}")
            else:
                print(f"[五套營運] {live_bridge.think_engine.five.patch} 按進牌、裝備及血量動態選陣")

    meter = None
    if live_bridge is not None:
        meter = ReadoutMonitor(ppo=live_bridge.ppo_brain,commander=live_bridge.commander,
                               checkpoint=(live_bridge.ppo_path if live_bridge.ppo_brain is not None
                                           else live_bridge.commander_path).name)

    def pulse(ctrl=False):
        # 非決策與戰鬥畫面持續執行 2~3 Hz PPO 大腦反事實推演，FLYLOCK 腦部全程真實活化。
        if live_bridge is not None and (live_bridge.ppo_brain is not None or live_bridge.commander is not None):
            return live_bridge.pulse(gold=gold, hp=hp, stage=previous_stage or "")
        return pop.active_fly.activity(resting_pn(last_pn, hp, gold, controlling=ctrl))

    last_neural = [0.] * 24
    blackbox = BlackboxRecorder(BASE_DIR / "debug_snapshots") if BlackboxRecorder is not None else None

    def emit_flylock(action_code, action_label, neural_24, hp_val, gold_val, *, controlling=False, lobby_buttons=None):
        nonlocal last_neural
        if neural_24 is not None:
            last_neural = list(neural_24)
        else:
            # 進度回報沿用上一次讀值。等待輸入或 OCR 時不在主執行緒額外啟動推演。
            neural_24 = last_neural
        think_payload = (
            live_bridge.last_think_summary
            if (live_bridge is not None and getattr(live_bridge, "think_mode", False))
            else None
        )
        if think_payload is not None and getattr(live_bridge, "unlocks", None) is not None:
            think_payload = dict(think_payload, unlocks=live_bridge.training_summary())
        activity = (getattr(pop.active_fly,"last_activity",None) if len(neural_24)==24
                    else meter.measurement if meter else None)
        if activity:
            activity = dict(activity, requested="Fly V3" if args.legacy_brain else args.brain,
                            context="背景推演" if (think_payload or {}).get("deliberating") else
                                    "對局推論" if controlling else "觀察推論")
        push_flylock(
            action_code, action_label, neural_24, hp_val, gold_val, pop.gen, pop.current_idx + 1,
            controlling=controlling, lobby_buttons=lobby_buttons,
            capture_region=last_capture_region, boxes=last_yolo_boxes, detections=last_det_counts,
            yolo_loaded=True, think=think_payload, activity=activity,
        )

    if args.image:
        print(f"[運算] YOLO 與果蠅大腦：{device}")
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"無法開啟截圖：{args.image}")
        model_frame = cv2.resize(frame, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
        result = yolo.predict(model_frame, imgsz=640, conf=0.32, device=device, verbose=False)[0]
        _, img_boxes, img_counts = extract_yolo_detections(result, YOLO_INPUT_SIZE)
        names, hp, gold = parse_shop_and_hud(frame, ocr_engine, None, None)
        print(f"[離線測試] YOLO：{[result.names[int(box.cls[0])] for box in result.boxes]}")
        print(f"[離線測試] 商店：{names} | HP：{hp} | 金幣：{gold}")
        pn = np.zeros(24, dtype=np.float32)
        pn[5] = min(1.0, (gold or 0) / 50.0)
        pn[6] = (hp or 0) / 100.0
        valid = np.zeros(15, dtype=np.float32)
        valid[ACT_IDX["WAIT"]] = 1.0
        _, neural = pop.active_fly.forward(pn, valid, np.zeros(15), record=False)
        push_flylock("WAIT", "IDLE", neural, hp, gold, pop.gen, pop.current_idx + 1,
                     boxes=img_boxes, detections=img_counts, yolo_loaded=True,
                     activity=dict(pop.active_fly.last_activity,context="離線截圖"))
        time.sleep(0.5)
        return

    print("==========================================")
    print("  TFT 果蠅神經網路代理 v3 (YOLO + FLYLOCK + 續排 + 防汙染)")
    print(f"  模型：{BEST_PT.name} | 裝置：{device}")
    print(f"  族群資料夾：{meta_guard.pop_dir.name}/ | 第 {pop.gen} 代 Fly #{pop.current_idx + 1}")
    print("  快捷鍵：")
    if session:
        print(f"    [{mode_name}連戰] 只配對{mode_name}對戰，切出暫停，F6 停止接管，F9 結束")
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
    augment_retry = None
    resumed_stage = None
    carousel_heading = None
    last_carousel = 0.
    carousel_zero_streak = 0
    carousel_fail_since = None
    carousel_contact = None
    playing = bool(args.play_match)
    used = []
    bench_retries = set()
    position_retries = []
    deferred_drag = None
    last_hud = time.monotonic()
    stop_at = float('inf') if session else last_hud + 3600
    started = threading.Event()
    stopped = threading.Event()
    interrupted = threading.Event()
    lost_at = 0.
    quit_requested = threading.Event()
    progress = MatchProgress()

    def watch_session():
        nonlocal lost_at
        # 前景暫失時中斷本幀；F6/F9 或超過三秒時不再恢復。
        while not quit_requested.wait(.04):
            if session:
                progress.check(time.monotonic())
            if dashboard_stop_requested() or user32.GetAsyncKeyState(VK_F9) & 0x8000:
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
                    print(f"[單場] TFT 已離開前景，暫停操作 {time.strftime('%H:%M:%S')}", flush=True)
                if not session and time.monotonic()-lost_at > 3:
                    stopped.set()
                    return

    if playing:
        from tft_board import canonical, correct_teams, BoardPlan, get_level, read_level_xp, roster, preparation, has_space, find_anvil, anvil_choice, bench_slot
        from tft_board import bench_anvils, anvil_highlight
        from tft_orbs import OrbDetector, crossing, crossing_scene, coins
        from tft_unlock_hud import LiveObjectives, read_portrait, confirm_portraits
        objectives = LiveObjectives()
        board_plan = BoardPlan(args.play_match)
        orbs = OrbDetector() if (BASE_DIR / "orb_model.npz").exists() else None
        orb_tries = {}
        orb_paths = {}
        shop_turns = ShopTurns()
        orb_space = OrbSpace("")
        draft_book, pending_carousel = DraftBook(), None
        orb_deferred = {}
        orb_ignore = []
        orb_stuck = {}
        orb_backoff = OrbBackoff()
        anvil_pending = False
        opening_hits = 0
        if args.wait_opening:
            print("[單場] 等待手動進入新對局，不操作大廳")
        threading.Thread(target=watch_session, daemon=True).start()

    with mss.MSS() as sct, closing(AugmentReader()) as augment_reader:
        mon = select_monitor(sct)
        mon_left, mon_top = mon["left"], mon["top"]
        scr_w, scr_h = mon["width"], mon["height"]

        def confirm_reroll(before):
            def frames():
                for delay in (.16, .12, .16, .20):
                    time.sleep(delay)
                    if stopped.is_set() or interrupted.is_set() or client_bounds(hwnd) != region:
                        return
                    yield cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)

            try:
                # Use the same GPU title reader as the live shop. Each changed
                # portrait still requires a fresh read, bypassing the HUD cache.
                reader = (augment_reader.board_engine(stage, args.device, buy_guard, buy_deadline)
                          if session else economy_engine("D_REROLL結果"))
                ok, balance, changed = verify_reroll_frames(
                    before, frames(), reader, stage, shop_names, gold)
            except MatchFrameExpired:
                print(f"[經濟覆核] {stage} 刷新結果不明，不補送")
                return False
            if ok and live_bridge is not None:
                live_bridge.failed_shop_slots.clear()
                if live_bridge.think_engine.power_search:
                    live_bridge.just_bought_this_stage.clear()
                if getattr(live_bridge, "unlocks", None) is not None:
                    if live_bridge.unlocks.reroll(stage):
                        print(f"[解鎖追蹤] {stage} 早期重抽覆核達標，瑟菈紛待商店確認")
            print(f"[驗證] D_REROLL 畫面符合={ok} 金幣={gold}→{balance} 候補={board_plan.capacity} 已驗換牌數={changed}")
            return ok

        # OCR and board verification can span several seconds. Keep the UI
        # heartbeat current without sending input or changing a decision.
        augment_reader.heartbeat = lambda label: emit_flylock(
            "WAIT", label, None, hp, gold, controlling=playing
        )

        while True:
            t0 = time.time()
            loop_started = time.monotonic()
            if session:
                progress.begin(session.games if session.state == "match" else 0,
                               previous_stage, loop_started)
            previous_augment, augment_retry = augment_retry, None

            # 快捷鍵偵測
            if quit_requested.is_set() or dashboard_stop_requested() or key_pressed_once(VK_F9, key_state):
                if learner and learner.active:
                    learner.abort()
                if live_bridge is not None:
                    live_bridge.abort_match()
                if dirty or (learner and learner.dirty):
                    pop.save_all()
                    dirty = False
                    if learner:
                        learner.dirty = False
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
                        print(f"[{mode_name}連戰] 已停止")
                        break
                    if hwnd!=args.play_match or window_kind!="tft":
                        session.last = None
                        session.observe_progress(None, time.monotonic())
                        emit_flylock("WAIT","切出暫停，等待 TFT",pulse(),None,None)
                        time.sleep(.5)
                        continue
                    if interrupted.is_set():
                        interrupted.clear()
                        session.last = None
                        session.observe_progress(None, time.monotonic())
                        print(f"[續排] TFT 已回到前景 {time.strftime('%H:%M:%S')}，重新取幀", flush=True)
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
                            emit_flylock("WAIT","等待手動進入新對局",pulse(),None,None)
                            time.sleep(.75)
                            continue
                        last_hud = time.monotonic()
                        print(f"[單場] 連續確認新對局 {opening}")
                if playing and not started.is_set() and not stopped.is_set():
                    if hwnd == args.play_match and window_kind == "tft":
                        started.set()
                        print("[單場] 已連接指定 TFT 視窗，等待回合辨識")
                    elif time.monotonic() < last_hud + 60:
                        emit_flylock("WAIT", "等待本場 TFT 回到前景", pulse(), None, None)
                        time.sleep(.4)
                        continue
                if playing and not session and interrupted.is_set() and not stopped.is_set():
                    if time.monotonic()-lost_at>3 or not previous_stage:
                        stopped.set()
                    elif hwnd!=args.play_match or window_kind!="tft":
                        time.sleep(.08)
                        continue
                    else:
                        resumed = observe_client(sct,hwnd,ocr_engine, queue_mode=queue_mode)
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
                    emit_flylock("WAIT", "等待遊戲視窗", pulse(), None, None)
                    time.sleep(1)
                    continue
                if window_kind == "tft":
                    bounds = client_bounds(hwnd)
                    if bounds:
                        last_capture_region = bounds
                    observed_at = time.monotonic()
                    def scan_safe():
                        return (playing and not interrupted.is_set() and not stopped.is_set()
                                and not quit_requested.is_set() and bounds is not None
                                and client_bounds(hwnd) == bounds)
                    observation = observe_client(sct, hwnd, ocr_engine, queue_mode=queue_mode,
                                                 after_result=bool(session and session.after_result),
                                                 reader=augment_reader if session else None,
                                                 safe=scan_safe, probe=bool(session and session.probe_result()),
                                                 replay_check=bool(session and session.pending_replay(bounds, observed_at)),
                                                 device=args.device)
                    if observation is None:
                        if not session:
                            playing = False
                        else:
                            session.last = None
                            if session.observe_progress("讀取中止" if scan_safe() else None, time.monotonic()):
                                augment_reader.close()
                        trial.clear()
                        time.sleep(.25)
                        continue
                    stage, frame, region, end_rank = observation
                    if session and session.observe_progress(None if stage else frame, time.monotonic()):
                        augment_reader.close()
                        continue
                    if not stage:
                        last_yolo_boxes = []
                        last_det_counts = {}
                        page, buttons = frame, region
                        if session:
                            if learner and end_rank:
                                settled_fit = learner.report(end_rank)
                                if settled_fit is not None:
                                    session.after_result = True
                                    if blackbox is not None:
                                        blackbox.reset_match()
                                    if live_bridge is not None:
                                        ppo_loss = live_bridge.on_match_end(end_rank)
                                        if board_plan.equipment_learner is not None:
                                            try:
                                                board_plan.equipment_learner.finish(end_rank, ppo_loss)
                                            except Exception as exc:
                                                print(f"[配裝學習] 略過存檔 {exc}")
                            rank_page = "TFT 戰績" if page == "TFT 積分戰績" else page
                            waiting_rank = bool(learner and learner.awaiting_rank(rank_page, time.monotonic()))
                            def menu_safe():
                                return (playing and not stopped.is_set() and not interrupted.is_set()
                                        and not quit_requested.is_set() and time.monotonic()-observed_at < 5.
                                        and bounds and bounds==client_bounds(hwnd) and tft_window_foreground(mon,hwnd)=="tft")
                            if waiting_rank:
                                session.last = None
                                action = None
                            else:
                                action = session.arm(page,buttons,bounds,time.monotonic()) if menu_safe() else None
                            if action:
                                label,x,y = action
                                if move_and_click(bounds["left"]+x,bounds["top"]+y,guard=menu_safe):
                                    session.sent(label,time.monotonic())
                                    print(f"[{mode_name}連戰] {page} 已送出 {label} ({x},{y})")
                                else:
                                    session.until = time.monotonic()+10
                            label_text = f"{page}（確認名次中）" if waiting_rank else page
                            emit_flylock("WAIT",label_text,pulse(playing),None,None,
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
                        emit_flylock("WAIT", page, pulse(), None, None, lobby_buttons=buttons)
                        time.sleep(1.5)
                        continue
                    last_capture_region = region
                    mon_left, mon_top = region["left"], region["top"]
                    scr_w, scr_h = region["width"], region["height"]
                    if session:
                        if args.resume_stage:
                            a,b = map(int,args.resume_stage.split("-"))
                            next_stage = f"{a}-{b+1}" if b<7 else f"{a+1}-1"
                            if stage not in (args.resume_stage,next_stage) or time.monotonic()-last_hud>60:
                                print(f"[{mode_name}連戰] 回合不符，停止接回 {stage}")
                                break
                            if client_bounds(hwnd)!=region or match_stage(cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR),ocr_engine)!=stage:
                                continue
                            session.state,session.games = "match",1
                            resumed_stage = args.resume_stage
                            learner.begin(1, stage, resumed=True)
                            args.resume_stage = None
                            print(f"[{mode_name}連戰] 已接回先前{mode_name}場 {stage}")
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
                            mid_attach = not stage.startswith("1-")
                            resumed_stage = stage if mid_attach else None
                            previous_stage = hp = gold = None
                            last_pn = None
                            used.clear()
                            board_plan = BoardPlan(hwnd)
                            objectives = LiveObjectives()
                            draft_book, pending_carousel = DraftBook(), None
                            orb_ignore.clear()
                            orb_stuck.clear()
                            orb_backoff = OrbBackoff()
                            orb_deferred.clear()
                            if live_bridge is not None:
                                live_bridge.reset_match()
                            if live_bridge is not None and args.autonomous and not args.baseline:
                                from tft_equipment_learning import begin_match
                                board_plan.equipment_learner = begin_match(live_bridge, args.ranked, mid_attach)
                            meta_guard.reset_match()
                            anvil_pending = False
                            learner.begin(session.games, stage, resumed=mid_attach)
                            print(f"[{mode_name}連戰] 第 {session.games} 場開始，回合 {stage}{'（中途自動接管）' if mid_attach else ''} "
                                  f"時間={time.strftime('%H:%M:%S')}", flush=True)
                        progress.observed(session.games, stage, observed_at, time.monotonic())
                    if previous_stage and stage < previous_stage:
                        if session:
                            time.sleep(.2)
                            continue
                        trial.clear()
                        playing = False
                    if stage != previous_stage:
                        used.clear()
                        bench_retries.clear()
                        position_retries.clear()
                        deferred_drag = None
                        carousel_heading = None
                        carousel_zero_streak = 0
                        carousel_fail_since = None
                        carousel_contact = None
                        if playing:
                            orb_tries.clear()
                            orb_paths.clear()
                            shop_turns = ShopTurns()
                            orb_space = OrbSpace(stage)
                            orb_deferred.clear()
                            board_plan.merge_failed.clear()
                            if live_bridge is not None:
                                live_bridge.on_stage_change(stage, hp)
                    if resumed_stage and resumed_stage!=stage:
                        resumed_stage = None
                    last_hud = time.monotonic()
                    previous_stage = stage
                    frame_engine = (augment_reader.match_engine(stage, args.device, scan_safe, last_hud + 25.)
                                    if session else ocr_engine)
                    # 獎勵提示可能蓋在商店或棋盤上，先核對，不能讓後續操作穿透提示。
                    try:
                        if playing and stage != resumed_stage and not anvil_pending:
                            def reward_safe():
                                return (time.monotonic() < min(stop_at, observed_at + 25)
                                        and not stopped.is_set() and not interrupted.is_set()
                                        and not quit_requested.is_set() and hwnd == args.play_match
                                        and client_bounds(hwnd) == region)

                            if handle_true_damage(
                                    frame, stage, frame_engine, used,
                                    lambda: fly_reward_label(pop.active_fly, last_pn, hp, gold, stage),
                                    lambda: cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR),
                                    lambda x, y: move_and_click(mon_left+x, mon_top+y, guard=reward_safe),
                                    reward_safe):
                                time.sleep(.15)
                                continue
                        shop_open = shop_visible(frame, frame_engine)
                    except MatchFrameExpired:
                        continue
                    if (playing and stage!=resumed_stage and stage[0] != "1" and stage.endswith("-4")
                            and not shop_open and not anvil_pending and carousel_visible(frame)):
                        if pending_carousel is None or pending_carousel[0] != stage:
                            baseline, source = draft_book.freeze(stage)
                            slots, field, items = baseline or (None, (), None)
                            print(f"[選秀基準] {stage} 來源={source} 候補={slots} 場上={len(field)} "
                                  f"組件={len(items) if items is not None else None} 己方色相={draft_book.hue}")
                            pending_carousel = stage, baseline
                            draft_evidence = DraftEvidence()
                        waiting = carousel_wait(used)
                        if waiting:
                            emit_flylock("WAIT", stage + " " + waiting,
                                         pulse(not stopped.is_set()), hp, None, controlling=not stopped.is_set())
                            time.sleep(.32)
                            continue

                        def carousel_safe():
                            return (not stopped.is_set() and not interrupted.is_set()
                                    and not quit_requested.is_set() and client_bounds(hwnd) == region
                                    and time.monotonic() < min(stop_at, last_hud + 4)
                                    and user32.GetForegroundWindow() == hwnd
                                    and tft_window_foreground(mon, hwnd) == "tft")

                        if time.monotonic() - last_carousel > 2.5:
                            carousel_heading = None
                        detector = carousel_cpu if carousel_cpu is not None else yolo
                        tracking_device = "cpu" if carousel_cpu is not None else device
                        pair_frame = None
                        def capture_pair_frame():
                            nonlocal pair_frame
                            pair_frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                            return pair_frame
                        pair = carousel_pair(
                            capture_pair_frame,
                            lambda images: detector.predict(images, imgsz=640, conf=.32,
                                                            device=tracking_device, verbose=False),
                            carousel_safe, carousel_heading,
                            locate=(lambda image: own_tactician(image, draft_book.hue)) if session else None,
                            track=(lambda a, start, b, end: draft_evidence.track_pair(a, start, b, end, board_plan.refs))
                            if session and draft_evidence.probe else None)
                        if pair is None:
                            print(f"[選秀] {stage} 畫面或控制已變，取消本次追蹤，未確認拿牌")
                            time.sleep(.15)
                            continue
                        before, now, second, dt, age, elapsed, player, pick, result, first_player = pair
                        _, last_yolo_boxes[:], c_counts = extract_yolo_detections(result, YOLO_INPUT_SIZE)
                        last_det_counts.clear()
                        last_det_counts.update(c_counts)
                        print(f"[選秀] {stage} 追蹤候選={len(before)}/{len(now)} 間隔={dt:.2f}s "
                              f"末幀年齡={age:.2f}s 推論={elapsed:.2f}s 裝置={tracking_device} "
                              f"自身位置={first_player}→{player} 配對成功={pick is not None}")
                        if age >= .55 or not .045 <= dt <= .85 or not carousel_safe():
                            if elapsed >= .55 and carousel_cpu is None and str(device).startswith("cuda"):
                                # Keep the main model on its original device.
                                carousel_cpu = YOLO(str(BEST_PT))
                                print("[選秀] 推論逾時，下一次改用獨立 CPU 模型重拍")
                            continue
                        if carousel_entered(first_player, player) and "RELEASED" not in used:
                            used.append("RELEASED")
                            print(f"[選秀] {stage} 已離開出生區 依據={'前幀' if player is None else '末幀'}")
                        released = "RELEASED" in used
                        if not before and not now:
                            carousel_zero_streak += 1
                        else:
                            carousel_zero_streak = 0
                        if released and pick is None:
                            if carousel_fail_since is None:
                                carousel_fail_since = time.monotonic()
                        else:
                            carousel_fail_since = None
                        if released:
                            draft_evidence.observe_pair(first_player, player, second, dt, carousel_heading, now)
                            if session:
                                follower = draft_evidence.moving_follower(pair_frame, player, second)
                                if follower:
                                    draft_evidence.hold_trailer(second, follower)
                                    print(f"[選秀] {stage} 跨幀確認離圈棋子跟隨，停止改追，等待回場覆核")
                            def still_present(predicted, speed, item):
                                if not carousel_safe():
                                    return False
                                elapsed_since = time.monotonic() - second
                                fresh = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                                return (carousel_safe() and elapsed_since < .55 and carousel_visible(fresh)
                                        and (draft_marker(fresh, predicted+speed*elapsed_since, board_plan.refs,
                                                          icons=draft_evidence.icons) or ())[:2] == item)
                            state = draft_evidence.after_contact(player, second, now, still_present)
                            if state == "stop":
                                used.append("PICK_DONE")
                                print(f"[選秀] {stage} 選秀疑似拿牌，停止追點，等待回場覆核")
                                continue
                            if state == "wait":
                                print(f"[選秀] {stage} 已抵達落點，暫停所有追點，未確認拿牌")
                                time.sleep(.15)
                                continue
                            if state == "retry":
                                carousel_contact = None
                                carousel_fail_since = None
                                carousel_heading = draft_evidence.retry_heading
                                print(f"[選秀] {stage} 原目標仍連續可見且組件相符，重新取幀追蹤")
                                continue
                        picked = carousel_contact_result(carousel_contact, player, now, second)
                        if (not picked and carousel_contact is None and released and "CAROUSEL" in used
                                and carousel_heading is not None and 0 <= second-last_carousel < 1.2):
                            matched = [u for u in now if abs(delta(angle(u), carousel_heading)) <= .45
                                       and contact(player, [u])]
                            if matched:
                                closest = min(matched, key=lambda u: abs(delta(angle(u), carousel_heading)))
                                carousel_contact = (second, angle(closest))
                                print(f"[選秀] {stage} 接近原目標，暫停確認")
                        if carousel_contact and not picked:
                            if second - carousel_contact[0] < 1.:
                                time.sleep(.15)
                                continue
                            if on_ring(player) or second - carousel_contact[0] > 2.5:
                                carousel_contact = None
                            elif player is not None:
                                time.sleep(.15)
                                continue
                        fail_sec = time.monotonic() - carousel_fail_since if carousel_fail_since is not None else 0.
                        stop_car, stop_reason = should_stop_carousel(
                            released=released, zero_candidate_streak=carousel_zero_streak,
                            ring_track_fail_sec=fail_sec, picked_or_transitioned=picked)
                        if stop_car:
                            used.append("PICK_DONE" if picked else "PICK_ABORT")
                            waiting = carousel_wait(used)
                            print(f"[選秀] {stage} {waiting}" + ("" if picked else f"（{stop_reason}）"))
                            emit_flylock("WAIT", stage + " " + waiting,
                                         pulse(not stopped.is_set()), hp, None, controlling=not stopped.is_set())
                            time.sleep(.25)
                            continue
                        if released and carousel_heading is not None and now:
                            if min(abs(delta(angle(u), carousel_heading)) for u in now) > .56:
                                carousel_heading = None
                                print("[選秀] 原目標已消失或被搶，改鎖定下一顆棋子")
                        label = "選秀追蹤"
                        if session and draft_evidence.probe_gap and draft_evidence.probe:
                            print(f"[選秀] {stage} 標記短暫遮擋，保留角度等下一幀，暫不點擊")
                            continue
                        approaching = bool(session and not released and first_player and player
                            and math.hypot((player[0]-first_player[0])*1280,
                                           (player[1]-first_player[1])*720) >= 10
                            and math.dist(player[:2],(.5,.397)) < math.dist(first_player[:2],(.5,.397)))
                        if (pick and (player is not None or ("APPROACH" not in used and not released))
                                and second-last_carousel>=(.42 if released or approaching or draft_evidence.last_orbit else 1.65)
                                and carousel_contact is None and carousel_safe()):
                            target, heading = pick
                            from tft_carousel import ring_motion
                            motion = ring_motion(before, rotating_candidates(before, now, dt), dt)
                            omega = motion[1] if motion else 0.
                            waypoint = carousel_waypoint(player, target, omega) if session else None
                            dest = waypoint or target
                            px, py = int(dest[0]*scr_w), int(dest[1]*scr_h)
                            draft_age = time.monotonic() - second
                            last_frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                            def click_safe():
                                return carousel_safe() and time.monotonic() - second < .55
                            if carousel_visible(last_frame) and click_safe():
                                if released and session:
                                    latest = own_tactician(last_frame, draft_book.hue)
                                    trailer = trailing_champion(last_frame, first_player, latest)
                                    if trailer and (draft_evidence.pending or draft_evidence.last_orbit):
                                        draft_evidence.hold_trailer(second+draft_age, trailer)
                                        print(f"[選秀] {stage} 偵測到離圈棋子跟隨，暫停改追 等待回場覆核")
                                        continue
                                    if latest is None:
                                        continue
                                    if ("CONTACT_CHECK" not in used and draft_evidence.pending
                                            and draft_evidence.foreign_contact(
                                                latest, second+draft_age, [*now, *carousel_badges(last_frame)])):
                                        used.append("CONTACT_CHECK")
                                        print(f"[選秀] {stage} 入圈接觸非目標，等下一幀確認是否帶棋")
                                        continue
                                    if (carousel_heading is None and draft_evidence.pending
                                            and "ENTRY_CHECK" not in used and "CAROUSEL" not in used):
                                        used.append("ENTRY_CHECK")
                                        print(f"[選秀] {stage} 入圈時原目標丟失，先覆核是否已帶棋")
                                        continue
                                if waypoint and draft_evidence.repeat_orbit(player, waypoint, second):
                                    time.sleep(.15)
                                    continue
                                observed_angle = heading - omega*(.75-draft_age) if motion else None
                                marker = draft_marker(last_frame, observed_angle, board_plan.refs,
                                                      icons=draft_evidence.icons)
                                if session and not draft_evidence.accepts_marker(marker, second+draft_age):
                                    print(f"[選秀] {stage} 送出前裝備或角度不符，重拍再追")
                                    continue
                                if session and not waypoint and (released or approaching):
                                    speed = draft_evidence.probe[3] if draft_evidence.probe else omega
                                    lead = moving_intercept(first_player,player,dt,marker,speed,draft_age)
                                    if lead and not carousel_waypoint(player,lead,speed):
                                        target = lead
                                        px,py = int(target[0]*scr_w),int(target[1]*scr_h)
                                        print(f"[選秀攔截] {stage} 進場={approaching} 組件={marker[0]} "
                                              f"角速={speed:.2f} 落點={(px,py)}")
                                if not move_and_click(mon_left+px, mon_top+py, right=True, guard=click_safe):
                                    continue
                                last_carousel = time.monotonic()
                                carousel_heading = heading
                                draft_evidence.follow(marker, second+draft_age, omega)
                                entering = not released and on_ring(player)
                                if (session and not waypoint and player and (not released or on_ring(player))
                                        and not draft_evidence.hold):
                                    draft_probe(draft_evidence, marker, second+draft_age, omega,
                                                board_plan.refs,
                                                lambda: cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR),
                                                lambda x,y,guard: move_and_click(mon_left+x, mon_top+y, guard=guard),
                                                carousel_safe, draft_book.hue, released=released, entering=entering,
                                                approaching=approaching)
                                item = marker[:2] if marker else (None, False)
                                if waypoint:
                                    draft_evidence.pending = draft_evidence.proposed = None
                                    draft_evidence.last_orbit = player, waypoint, last_carousel
                                    print(f"[選秀繞行] {stage} 外圈落點={(px,py)} 目標={item[0]}，未接觸")
                                    time.sleep(.15)
                                    continue
                                if released or session:
                                    draft_evidence.clicked(target, last_carousel, item,
                                                           heading=observed_angle, omega=omega,
                                                           approach=not released)
                                if released:
                                    print(f"[選秀目標] {stage} 落點={(px,py)} 組件={item[0]} 可見唯一={item[1]}")
                                used.append("CAROUSEL" if released else "APPROACH")
                                label = "選秀移動"
                                print(f"[選秀] {stage} 執行=CAROUSEL 右鍵=({px},{py}) 信心={target[2]:.2f} 已解鎖={released} 第{used.count('CAROUSEL' if released else 'APPROACH')}次")
                        emit_flylock("CAROUSEL" if label=="選秀移動" else "WAIT",stage+" "+label,
                                     pulse(not stopped.is_set()),hp,None,controlling=not stopped.is_set())
                        time.sleep(.15)
                        continue
                    selected = None
                    if playing and not shop_open and (anvil_pending in (True, "masterwork") or (
                            not anvil_pending and "AUGMENT" in used and "BONUS_CHOICE" not in used)):
                        try:
                            selected = anvil_choice(frame, frame_engine, board_plan.guide,
                                                    masterwork=anvil_pending == "masterwork")
                        except MatchFrameExpired:
                            continue
                        if selected and not anvil_pending:
                            used.append("BONUS_CHOICE")
                            print("[海克斯] 辨識到追加的裝備選擇")
                            anvil_pending = True
                    if playing and anvil_pending:
                        if not shop_open:
                            if selected and client_bounds(hwnd)==region and not stopped.is_set():
                                (name,x,y),cards = selected
                                fresh = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                                try:
                                    confirmed = anvil_choice(fresh, frame_engine, board_plan.guide,
                                                             masterwork=anvil_pending == "masterwork")
                                except MatchFrameExpired:
                                    continue
                                def choice_safe():
                                    return (scan_safe() and user32.GetForegroundWindow() == hwnd
                                            and time.monotonic() < min(stop_at, last_hud+6))
                                if (confirmed == selected and choice_safe()
                                        and move_and_click(mon_left+x,mon_top+y,guard=choice_safe)):
                                    if anvil_pending == "masterwork" and board_plan.upgrade_holder:
                                        board_plan.upgrade_holder = (*board_plan.upgrade_holder[:3], name)
                                        print(f"[傑作升級] 已選={name} 等待道具欄覆核")
                                    anvil_pending = "clicked"
                                    print(f"[鐵砧] 候選={cards} 已選={name}")
                                    time.sleep(.65)
                                    continue
                            emit_flylock("WAIT", "鐵砧：等待選擇裝備", pulse(playing), hp, gold, controlling=playing)
                            time.sleep(.5)
                            continue
                        print(f"[鐵砧] 商店已恢復，發出選擇={anvil_pending=='clicked'}")
                        anvil_pending = False
                    if playing and not stopped.is_set() and (shop_open or stage.startswith("1-") or stage.endswith("-7")):
                        original = frame
                        frame = canonical(original)
                        def screen(x,y):
                            return mon_left+round(x*scr_w/1920),mon_top+round(y*scr_h/1057)
                        def safe():
                            return (not stopped.is_set() and not interrupted.is_set() and not quit_requested.is_set()
                                    and user32.GetForegroundWindow() == hwnd and client_bounds(hwnd) == region
                                    and time.monotonic() < min(stop_at, last_hud + 25))

                        def current():
                            return canonical(cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR))

                        last_action_heartbeat = [0.0]
                        def action_heartbeat(label):
                            """Keep the dashboard live during multi-frame board verification."""
                            now = time.monotonic()
                            if now - last_action_heartbeat[0] < .8:
                                return
                            last_action_heartbeat[0] = now
                            emit_flylock("WAIT", stage + " " + label, None, hp, gold,
                                         controlling=True)

                        def verified_board_frame():
                            if not safe():
                                return None
                            image = current()
                            check = augment_reader.board_engine(stage, args.device, safe, min(stop_at, last_hud+25))
                            try:
                                if not board_hud_matches(frame, image, stage, check, shop_confirmed=shop_open):
                                    return None
                            except MatchFrameExpired:
                                print(f"[棋盤覆核] {stage} 回合或商店辨識中止，不送出拖曳")
                                return None
                            # Never return an unchecked later frame after a slow read.
                            if not safe():
                                return None
                            final = current()
                            try:
                                if not board_hud_matches(image, final, stage, check):
                                    return None
                            except MatchFrameExpired:
                                return None
                            return final if safe() else None

                        def drag_frames(*, bench_drop=False, deploying=False, equipping=False, swapping=False, positioning=False):
                            delays = (.36, .14, .14, .14)
                            if bench_drop or equipping:
                                delays += (.20, .22)
                            if deploying or equipping:
                                delays += (.22, .26)
                            if swapping or positioning:
                                # Only consumed when the original samples fail to stabilize.
                                delays += (.22, .26)
                            if equipping:
                                check = augment_reader.board_engine(stage, args.device, safe, min(stop_at, last_hud+25))
                                # canonical 畫面的回合區，與 match_stage 的裁切一致。
                                strip = np.s_[:int(.043*1057), int(.39*1920):int(.465*1920)]
                                checked = frame[strip]
                            for delay in delays:
                                time.sleep(delay)
                                if not safe():
                                    yield None
                                    return
                                action_heartbeat("棋盤覆核中")
                                sample = current()
                                if equipping:
                                    if not np.array_equal(checked, sample[strip]):
                                        try:
                                            observed = match_stage(sample, check.stage_reader)
                                        except MatchFrameExpired:
                                            print(f"[裝備覆核] {stage} 回合辨識逾時或控制中斷")
                                            yield None
                                            return
                                        if observed != stage:
                                            print(f"[裝備覆核] {stage} 回合已變或無法確認")
                                            yield None
                                            return
                                        checked = sample[strip]
                                    if not safe():
                                        yield None
                                        return
                                yield sample

                        near = OrbSpace.near

                        def indicate(code, label):
                            emit_flylock(code, stage+" "+label, None, hp, gold, controlling=True)

                        board, bench = roster(frame)
                        if (shop_open and board and "HIDE_SHOP_HINT" not in used
                                and board_plan.collapsed(bench) and bench_tooltip(frame) and safe()):
                            cursor = wintypes.POINT()
                            if (user32.GetCursorPos(ctypes.byref(cursor))
                                    and .18 < (cursor.x - mon_left)/scr_w < .80
                                    and .32 < (cursor.y - mon_top)/scr_h < 1. and safe()):
                                used.append("HIDE_SHOP_HINT")
                                user32.SetCursorPos(*screen(955, 235))
                                print(f"[備戰覆核] {stage} 商店說明遮住候補，移開游標後重新取幀")
                                time.sleep(.15)
                                continue
                        home = board_plan.observe(frame,stage)
                        if shop_open:
                            expected = board_plan.field_limit(stage, live_bridge.last_level if live_bridge else 0)
                            draft_book.observe(stage, frame, board, bench, board_plan, home, expected)
                            if (home and safe() and draft_book.needs_second(stage, board, bench, board_plan.same_tile)):
                                confirm = current()
                                fresh_field, fresh_bench = roster(confirm)
                                if safe() and not carousel_visible(confirm):
                                    draft_book.observe(stage, confirm, fresh_field, fresh_bench, board_plan,
                                                       bool(fresh_field and not board_plan.collapsed(fresh_bench)),
                                                       expected)
                        inspect_return = None
                        if pending_carousel and stage != pending_carousel[0]:
                            draft, baseline = pending_carousel
                            before_slots = baseline[0] if baseline else None
                            pending_carousel = None
                            draft_evidence.return_attempts += 1
                            snapshots = []
                            merged = False
                            first = second = field_count = None
                            if stage == draft[:-1]+"5" and shop_open and safe():
                                first, second, field_count = carousel_return_frames(
                                    frame, current, safe, roster, preparation, observations=snapshots)
                            target_kind, unique = draft_evidence.receipt_target()
                            extra_item = False
                            gained = None
                            if first is not None and baseline:
                                inspect_return = draft_new_unit(baseline, snapshots, board_plan.same_tile)
                                if not inspect_return:
                                    inspect_return = draft_merge_unit(baseline, draft_book.stars,
                                                                      snapshots, board_plan.same_tile,
                                                                      field_stars=draft_book.field_stars)
                                    merged = bool(inspect_return)
                                    if merged:
                                        print(f"[選秀合星] {draft} 雙幀一升二 位置={inspect_return[1]} 僅覆核棋名")
                                gained = draft_inventory_gain(baseline[2], [
                                    [k for k,_ in board_plan.components(img)] for _,_,img in snapshots])
                                extra_item = gained is not None and gained == target_kind
                            if (not inspect_return and baseline and stage == draft[:-1]+"5"
                                    and draft_evidence.return_attempts == 1 and safe()):
                                pending_carousel = draft, baseline
                                print(f"[選秀補驗] {draft} 首次未定位，等待新幀 回場={first}/{second} 場上={field_count}")
                                continue
                            from tft_board import COMPONENT_ITEMS
                            evidence = carousel_receipt(before_slots, first, second)
                            print(f"[選秀回場] {draft}→{stage} 前={before_slots} 回場={first}/{second} 場上={field_count} "
                                  f"{evidence} 初次={draft_evidence.initial} 首次抵達={draft_evidence.arrival} "
                                  f"目標組件={target_kind} 可見唯一={unique} 庫存新增={COMPONENT_ITEMS.get(gained)} "
                                  f"庫存吻合={extra_item}，未確認拿到指定棋子")
                            if not inspect_return or not snapshots or not safe():
                                print(f"[選秀結果] {draft} 未確認：新增格不明或已中止 "
                                      f"來源=回場定位 基準={bool(baseline)} 回場幀={len(snapshots or [])} "
                                      f"接觸面板={bool(draft_evidence.reached)} 追蹤={draft_evidence.panel_state}")
                                if live_bridge is not None:
                                    live_bridge.record_draft_outcome("未確認：新增格不明或已中止",
                                                                      event_id=str(draft))
                                continue
                        scan_cap = scan_budget_for_round(stage, gold, hp)
                        # One field identity and one reserve identity can both be
                        # required for a swap. Neither may be crowded out by a tooltip.
                        review_unknown = (live_bridge is not None and live_bridge.think_engine.power_search
                                          and board and bench and not board_plan.collapsed(bench)
                                          and ("FIELD_INFO" in used or any(p not in board_plan.roles for p in board))
                                          and any(x not in board_plan.known for x, _ in bench))
                        if review_unknown:
                            scan_cap = max(2, scan_cap)
                        def scans_done():
                            return (used.count("INSPECT") + used.count("FIELD_INFO")
                                    + (0 if review_unknown else used.count("SPECIAL_SCAN")))

                        def sale_bar(img, x, y):
                            field_bars, bench_bars = roster(img)
                            if not field_bars or board_plan.collapsed(bench_bars):
                                return None
                            same_slot = [p for p in bench_bars if bench_slot(p[0]) == bench_slot(x)]
                            if len(same_slot) == 1:
                                return match_roster_slot(x, y - 48, same_slot)

                        def read_verification_slot(x, y, field):
                            def locate(img):
                                if not field:
                                    return sale_bar(img, x, y)
                                field_bars, bench_bars = roster(img)
                                if bench_bars and not board_plan.collapsed(bench_bars):
                                    # Field bars can move vertically during the swap animation.
                                    # Use the same bounded matcher as the preflight path instead
                                    # of exact-tile equality, while still requiring one unique bar.
                                    return match_roster_slot(x, y - 48, field_bars, field=True)

                            img = current()
                            bar = locate(img)
                            # The detail panel can still hide the last bench bar. Observe
                            # once more even if the first closing frame has no visible bench.
                            for delay in (.10, .18) if field else (.10,):
                                if bar is not None or not safe():
                                    break
                                time.sleep(delay)
                                if not safe():
                                    return img, None
                                img = current()
                                bar = locate(img)
                            return img, bar

                        def inspect_slot(x,y,field=False,verify_only=False,*,swap_title=False):
                            if not safe():
                                return
                            if verify_only:
                                before, matched_bar = read_verification_slot(x, y, field)
                            else:
                                before = current()
                                if not preparation(before):
                                    return
                                units_now = roster(before)[0 if field else 1]
                                matched_bar = match_roster_slot(x, y - 48, units_now, field=field)
                            if matched_bar is None:
                                if verify_only:
                                    print(f"[棋名覆核] {stage} 開啟前未定位 場上={field} 座標={(x,y)}")
                                return
                            click_x, click_y = matched_bar[0], matched_bar[1] + 48
                            offset=14 if field or (click_y - 48)<675 else 0
                            if not move_and_click(*screen(click_x,click_y+offset),right=True,guard=safe):
                                return
                            # 身分驗證只右鍵一次。面板動畫或小字漏讀時，沿用開啟前的基準圖補讀。
                            delays = (.18, .12, .10) if verify_only else (.18,)
                            name = None
                            panel_engine = augment_reader.match_engine(
                                stage, args.device, safe, min(stop_at, last_hud + 25, time.monotonic()+5.))
                            aborted = False
                            title_frames = []
                            for attempt, delay in enumerate(delays):
                                time.sleep(delay)
                                if not safe():
                                    return
                                detail = current()
                                # 右欄可能遮住末格血條，關閉面板後才核對原格。
                                if verify_only and not preparation(detail):
                                    continue
                                try:
                                    name = board_plan.inspect_name(before, detail, panel_engine,
                                                                   for_sale=verify_only, zoom=attempt == 2,
                                                                   swap_title=swap_title and attempt == 0)
                                    if not name and verify_only and (inspect_return or field or swap_title):
                                        title_frames.append(detail[32:812,1390:].copy())
                                        if attempt == 2 and len(title_frames) >= 2:
                                            panels = (before[32:812,1390:], *title_frames[-2:])
                                            name = draft_title(panels, board_plan, panel_engine)
                                            if field or swap_title:
                                                print(f"[棋名補驗] {stage} 場上={field} x={click_x} 雙幀標題={name}")
                                except MatchFrameExpired:
                                    print(f"[棋名覆核] {stage} 詳情讀取中止 場上={field} x={click_x}")
                                    aborted = True
                                    break
                                if name:
                                    break
                            inspect_slot.panel = detail
                            if safe() and preparation(detail):
                                closed = move_and_click(*screen(955,235),guard=safe)
                                if verify_only and not closed:
                                    return
                            if aborted:
                                return
                            location = "場上詳情" if field else "候補詳情"
                            panel_diff = float(cv2.absdiff(detail[32:812,1390:],before[32:812,1390:]).mean())
                            print(f"[{location}] {stage} x={click_x} 棋名={name} 右欄差異={panel_diff:.1f}")
                            if not name and not verify_only and safe():
                                if field:
                                    miss_key = (round(click_x / 40), round((click_y - 48) / 40))
                                    board_plan.board_unknown_misses[miss_key] = board_plan.board_unknown_misses.get(miss_key, 0) + 1
                                else:
                                    bslot = bench_slot(click_x)
                                    board_plan.bench_unknown_misses[bslot] = board_plan.bench_unknown_misses.get(bslot, 0) + 1
                                    if panel_diff < 5.0:
                                        board_plan.ghost_bench_slots.add(bslot)
                            if name and safe():
                                if verify_only:
                                    _, confirmed_bar = read_verification_slot(x, y, field)
                                    if confirmed_bar is None or not safe():
                                        print(f"[棋名覆核] {stage} 關閉後未定位 場上={field} x={click_x} 讀值={name}")
                                        return
                                    return name
                                board_plan.remember_panel(matched_bar, name, field=field)
                                if not field:
                                    if recycle and recycle.state=="search":
                                        from tft_recycle import inspect_component
                                        component=inspect_component(board_plan,detail)
                                        if component:
                                            board_plan.held[name]=component
                                            board_plan.record_component(matched_bar, component[0], False)
                                            print(f"[候補裝備] {name} 組件={component[0]}")
                                        else:
                                            board_plan.held.pop(name,None)
                                return name
                        if inspect_return:
                            field, (ux, uy) = inspect_return
                            name = inspect_slot(ux, uy + 48, field=field, verify_only=True)
                            component = None
                            if name:
                                from tft_recycle import inspect_component
                                worn = inspect_component(board_plan, inspect_slot.panel)
                                component = worn[0] if worn else None
                            target_name = None
                            if draft_evidence.reached and safe():
                                try:
                                    target_name = draft_title(draft_evidence.reached, board_plan, frame_engine)
                                except MatchFrameExpired:
                                    print(f"[選秀詳情] {draft} 標題讀取中止")
                            if not target_name:
                                print(f"[選秀詳情] {draft} 無目標棋名 探查次數={draft_evidence.probes} "
                                      f"接觸時保有同一棋面板={bool(draft_evidence.reached)} "
                                      f"首次接近組件={draft_evidence.first_approach}")
                            complete = draft_complete_field(baseline, snapshots, field, board_plan.same_tile)
                            verdict = draft_verdict(target_name, name, target_kind, gained, component,
                                                    located=complete, reached=bool(draft_evidence.hold and unique))
                            if merged:
                                verdict = "疑似自動合星，無法確認指定棋子"
                            matched = target_kind is not None and target_kind == component
                            name_status = "棋名覆核通過" if name else "棋名覆核未通過"
                            print(f"[選秀驗收] {draft} {'合星' if merged else '新增'}位置={(ux,uy)} 場上={field} 棋名={name} {name_status} "
                                  f"持裝={component} 目標組件={target_kind} 持裝吻合={matched} "
                                  f"庫存吻合={extra_item} 目標棋名={target_name} "
                                  f"來源={draft_evidence.receipt_source(target_name, merged=merged)} "
                                  f"棋盤完整={complete} 唯一接觸={bool(draft_evidence.hold and unique)} 結果={verdict}")
                            if live_bridge is not None:
                                live_bridge.record_draft_outcome(verdict, event_id=str(draft))
                            continue
                        def _sell_bench_anvil(ax, ay, reason, *, confirmed=None):
                            indicate("SELL", "開啟鐵砧")
                            user32.SetCursorPos(*screen(ax, ay))
                            time.sleep(.16)
                            if not safe():
                                return False, False
                            last = current()
                            last_board, last_bench = roster(last)
                            slot = bench_slot(ax)
                            slots = observed_bench_slots(last_bench)
                            if (not last_board or not preparation(last) or board_plan.collapsed(last_bench)
                                    or slots is None or slot in slots):
                                print(f"[鐵砧] {stage} 格位={slot+1} 血條或備戰已變，取消開啟")
                                return False, False
                            if confirmed is not None:
                                before, prior_slots, style = confirmed
                                same = bench_anvils(last, last_bench).get(slot) == ((ax,ay),style)
                                if slots != prior_slots or not (same or anvil_highlight(before, last, ax)):
                                    print(f"[鐵砧] {stage} 格位={slot+1} 末幀物件或格位改變，取消開啟")
                                    return False, False
                            cursor = wintypes.POINT()
                            if (not user32.GetCursorPos(ctypes.byref(cursor)) or not safe()
                                    or (cursor.x, cursor.y) != screen(ax, ay)):
                                return False, False
                            used.append("ANVIL")
                            if not tap_key("e"):
                                return False, False
                            time.sleep(.80)
                            opened = False
                            if safe():
                                chk = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                                try:
                                    opened = (not shop_visible(chk, frame_engine)) or bool(
                                        anvil_choice(chk, frame_engine, board_plan.guide))
                                except MatchFrameExpired:
                                    print(f"[鐵砧] {stage} E 已送出，覆核中斷，下一幀重新確認選單")
                                    return True, True
                            print(f"[鐵砧] {stage} {reason} ({ax},{ay}) 已送出 E 開啟確認={opened}")
                            return True, opened

                        if shop_open and stage!=resumed_stage and used.count("ANVIL") < 3 and not board_plan.collapsed(bench) and safe():
                            candidates = bench_anvils(frame, bench) if home and preparation(frame) else {}
                            special = next((i for i in candidates if f"ANVIL_CHECK_{i}" not in used), None)
                            if special is not None:
                                chk = current()
                                bars = roster(chk)[1]
                                point, style = candidates[special]
                                if (safe() and preparation(chk)
                                        and observed_bench_slots(bars) == observed_bench_slots(bench)
                                        and bench_anvils(chk, bars).get(special) == (point,style)):
                                    print(f"[鐵砧] {stage} {style}鐵砧占位，英雄={len(bench)} 格位={special+1}")
                                    used.extend(("GOLD_ANVIL_CHECK", f"ANVIL_CHECK_{special}"))
                                    sent_a, opened_a = _sell_bench_anvil(
                                        *point, style+"三幀確認", confirmed=(chk, observed_bench_slots(bars), style))
                                    if sent_a and opened_a:
                                        anvil_pending = True
                                    continue
                            anvil = find_anvil(frame)
                            anvil2 = find_anvil(current()) if (anvil and safe()) else None
                            if (anvil and anvil2 and abs(anvil[0]-anvil2[0]) <= 18 and abs(anvil[1]-anvil2[1]) <= 18
                                    and f"ANVIL_CHECK_{bench_slot(anvil2[0])}" not in used):
                                used.append(f"ANVIL_CHECK_{bench_slot(anvil2[0])}")
                                sent_a, opened_a = _sell_bench_anvil(anvil2[0], anvil2[1], "範本確認")
                                if sent_a:
                                    if opened_a:
                                        anvil_pending = True
                                    continue
                            elif (not shop_turns.purchase_target and not shop_turns.urgent(stage,hp,gold)
                                  and "GOLD_ANVIL_CHECK" not in used and used.count("ANVIL_PROBE") < 1 and home and preparation(frame)
                                  and (len(bench) == 8 or ((stage.startswith(("1-", "2-")) or stage.endswith("-1"))
                                                          and (hp is None or hp > 35)))):
                                probe_list = board_plan.anvil_probe_slots(frame, bench, stage)
                                if probe_list:
                                    slot_i, px, py = probe_list[0]
                                    used.append("ANVIL_PROBE")
                                    board_plan.anvil_probed[slot_i] = stage
                                    before_p = current()
                                    if safe():
                                        user32.SetCursorPos(*screen(px, py))
                                        time.sleep(.30)
                                    if safe():
                                        hover_p = current()
                                        y1, y2 = max(0, py - 390), min(1057, py - 10)
                                        x1, x2 = max(0, px - 260), min(1920, px + 260)
                                        ok_a, title_a = False, ""
                                        if cv2.absdiff(hover_p[y1:y2, x1:x2], before_p[y1:y2, x1:x2]).mean() > 5.5:
                                            rows_a = read_ocr(ocr_engine, hover_p[y1:y2, x1:x2])
                                            ok_a, title_a = board_plan.is_anvil_tooltip(rows_a)
                                        if not ok_a and safe():
                                            # 若懸停未跳出提示，補右鍵讀右側詳情欄（英雄會被排除並自動記名）
                                            if move_and_click(*screen(px, py), right=True, guard=safe):
                                                time.sleep(.28)
                                                if safe():
                                                    det_p = current()
                                                    if cv2.absdiff(det_p[32:812, 1390:1920], before_p[32:812, 1390:1920]).mean() > 9.0:
                                                        cname = board_plan.inspect_name(before_p, det_p, ocr_engine)
                                                        if cname:
                                                            board_plan.remember_unit((px, None), cname)
                                                        else:
                                                            rows_r = read_ocr(ocr_engine, det_p[32:812, 1390:1920])
                                                            ok_a, title_a = board_plan.is_anvil_tooltip(rows_r)
                                                    if safe() and preparation(det_p):
                                                        move_and_click(*screen(955, 235), guard=safe)
                                        if ok_a and safe():
                                            sent_a, opened_a = _sell_bench_anvil(px, py, f"自動偵測[{title_a}]")
                                            if sent_a and opened_a:
                                                anvil_pending = True
                                                board_plan.anvil_probed.pop(slot_i, None)
                                            continue
                                        if safe():
                                            user32.SetCursorPos(*screen(955, 235))
                                        continue
                        def can_collect(img):
                            return can_collect_loot(img, stage, home, board_plan)
                        loot = []
                        transferring = board_plan.recovery or (recycle and recycle.state not in ("search","stop","done"))
                        # A successful input restarts the loop. In a busy loot scene
                        # every new frame used to enter pickup again until combat.
                        # Only yield a fresh frame, never reuse the pre-move shop.
                        check_deploy = shop_turns.check_deploy(
                            used, has_space(frame), home and shop_open and board and bench and not transferring
                            and stage != resumed_stage and not orb_space.retry and not orb_space.blocked)
                        if shop_turns.late_review(stage, gold, hp=hp, level=getattr(live_bridge,"last_level",None), eligible=(
                                live_bridge is not None and live_bridge.think_engine.power_search
                                and not check_deploy and not transferring and stage != resumed_stage
                                and home and shop_open and board and bench and not has_space(frame)
                                and not board_plan.pending_pair and not orb_space.retry and not orb_space.blocked)):
                            print(f"[後期經濟] {stage} 上次餘額={gold} 先重讀商店、等級與餘額")
                        prep_left = shop_turns.seconds_left(frame, stage, observed_at) if home and shop_open else None
                        if (live_bridge is not None and live_bridge.think_engine.power_search
                                and not check_deploy and home and shop_open and board and bench
                                and not transferring and stage != resumed_stage and not has_space(frame)
                                and not board_plan.pending_pair and not orb_space.retry and not orb_space.blocked
                                and not stage.endswith("-7") and not stage.startswith("1-")
                                and shop_turns.due_for_shop(prep_left)):
                            print(f"[操作預算] {stage} 剩{prep_left}秒，保留首次商店讀取")
                        gear_window = (not check_deploy and home and shop_open and board and bench
                                       and not (shop_turns.pending and shop_turns.shop_deadline_used
                                                and not board_plan.pending_pair and not shop_turns.checked)
                                       and not (shop_turns.pending and not board_plan.pending_pair
                                                and (shop_turns.purchase_target or shop_turns.urgent(stage,hp,gold)))
                                       and live_bridge is not None and live_bridge.think_engine.power_search
                                       and not transferring and stage != resumed_stage and not has_space(frame)
                                       and not orb_space.retry and not orb_space.blocked
                                       and equipment_window(board_plan, frame, board, used,
                                           shop_checked=shop_turns.checked and not shop_turns.pending,
                                           seconds=prep_left,
                                           urgent=bool(stage[:1] in "456789" and hp is not None and 0 < hp <= 20
                                                       and not shop_turns.pending)))
                        shop_turn = not check_deploy and not gear_window and shop_turns.take(
                            shop_open=shop_open,
                            home=home, board=board, bench=bench, transferring=transferring,
                            resumed=stage == resumed_stage, orb_retry=orb_space.retry)
                        is_pve_stage = stage.startswith("1-") or stage.endswith("-7")
                        orb_cap = 7 if is_pve_stage else 3
                        if check_deploy:
                            print(f"[人口覆核] {stage} 優先核對上場空位與換人，場上={len(board)} 候補={len(bench)}")
                        elif gear_window:
                            used.append("EQUIP_WINDOW")
                            print(f"[配裝] {stage} 優先檢查合裝 待合={board_plan.pending_pair}")
                        elif shop_turn:
                            print(f"[經濟診斷] {stage} 優先重讀商店 候補={len(bench)} 攔截後重算={shop_turns.replanned}")
                        elif not transferring and can_collect(frame) and (used.count("LOOT_ORB") < orb_cap or orb_space.retry is not None):
                            loot.extend(("金幣",p,coins) for p in coins(frame) if not any(near(ig, p) for ig in orb_ignore))
                            if orbs:
                                min_sim = orb_space.threshold
                                found_orbs = orbs.find(frame)
                                orb_sizes = orbs.sizes.copy()
                                if orb_space.retry is not None:
                                    target = orb_space.take_retry(found_orbs, bench, frame)
                                    print(f"[晶球騰位] {stage} 候補={len(bench)} 原球重新定位={target} 未確認入帳")
                                    if orb_space.retry is not None:
                                        print(f"[晶球騰位] {stage} 原球信心不足，重讀 {orb_space.weak_reads}/2")
                                        continue
                                    loot = [("晶球", target, orbs.find)] if target is not None else []
                                    if target is not None:
                                        # 騰位前的失敗不能觸發騰位後的跨回合暫緩。
                                        orb_backoff.failed.pop((round(target[0]*1920), round(target[1]*1057),
                                                                orb_sizes[target]), None)
                                        for old in list(orb_tries):
                                            if old[2] == "晶球" and near(old, target):
                                                del orb_tries[old]
                                else:
                                    loot.extend(("晶球",p,orbs.find) for p in found_orbs if p[2] >= min_sim
                                                and not orb_backoff.paused(
                                                    (round(p[0]*1920), round(p[1]*1057), orb_sizes[p]), time.monotonic()))
                                if found_orbs:
                                    print(f"[晶球掃描] {stage} 門檻={min_sim} 中心/模板像素/相似度="
                                          f"{[(round(p[0]*1920),round(p[1]*1057),orb_sizes[p],round(p[2],3)) for p in found_orbs]}")
                        moved = False
                        for kind,ball,detect in loot:
                            key = next((p for p in orb_tries if p[2]==kind and near(p,ball)), (*ball[:2],kind))
                            if (kind=="晶球" and board_plan.blocked and orb_tries.get(key,0)
                                    and orb_space.completed_route_near(ball)):
                                # A late reappearance after a short occlusion must still go
                                # through the normal full-bench verification before a sale.
                                if safe() and orb_space.observe_stuck(ball, bench, found_orbs, frame):
                                    shop_turns.pending = True
                                    print(f"[晶球騰位] {stage} 同回合原球再次出現，九格全滿，等新幀覆核")
                                continue
                            if orb_tries.get(key,0) >= 2 or not safe():
                                continue
                            fresh = current()
                            orb_min_sim = min_sim if kind == "晶球" else None
                            fresh_loot = detect(fresh) if can_collect(fresh) else []
                            if (not loot_target_present(ball, fresh_loot, near, orb_min_sim)
                                    or not safe()):
                                if kind == "晶球":
                                    print(f"[晶球覆核] {stage} 新幀未通過，場地、目標或控制狀態已變 中心={key[:2]}")
                                continue
                            x,y = round(ball[0]*1920), round(ball[1]*1057)
                            retry = bool(orb_tries.get(key, 0))
                            if kind == "晶球":
                                orb_space.located(ball, slots=orb_space.occupied(fresh, bench),
                                                  confidence=ball[2])
                                route = orb_route(frame, fresh, ball, retry, crossing, deferred=orb_deferred,
                                                  released=any(near(ball,p) for p in orb_space.serviced),
                                                  alternatives=orb_crossings(frame, crossing, orb_paths.get(key, ()),
                                                                             prepare=crossing_scene))
                                if route is None:
                                    continue
                                if len(route) != 1:
                                    reason = "重試" if retry else "球心受阻"
                                    if route:
                                        offset = (route[0][0]+route[1][0]-2*x, route[0][1]+route[1][1]-2*y)
                                        detail = "偏移穿越" if offset != (0, 0) else "原線穿越"
                                    else:
                                        detail = "遮擋不變暫緩5秒" if (x,y) in orb_deferred else "未暫緩"
                                    print(f"[晶球覆核] {stage} ({x},{y}) {reason} 穿越={route or '無安全路徑'} {detail}")
                            else:
                                route = crossing(fresh,ball) if retry else ((x,y),)
                            if not route:
                                continue
                            loot_reader = augment_reader.board_engine(stage, "cpu", safe, min(stop_at, last_hud+25))
                            try:
                                before_gold = read_balance(original,loot_reader) if kind=="金幣" and shop_open else None
                            except MatchFrameExpired:
                                break
                            indicate("LOOT_ORB", "拾取"+kind)
                            if not safe():
                                break
                            sent_points = follow_loot_route(
                                route, kind, ball, stage, current=current, safe=safe, can_collect=can_collect,
                                detect=detect, near=near, screen=screen, engine=loot_reader.stage_reader,
                                orb_min_sim=orb_min_sim)
                            moved = sent_points > 0
                            if kind == "晶球":
                                orb_space.routed(ball, route, sent_points)
                                if sent_points != len(route):
                                    print(f"[晶球覆核] {stage} ({x},{y}) 路徑只送出 {sent_points}/{len(route)} 點，保留重試")
                            if not moved:
                                break
                            orb_tries[key] = orb_tries.get(key,0)+1
                            if kind == "晶球":
                                orb_paths[key] = route if sent_points == len(route) else ()
                            print(f"[{kind}] {stage} 嘗試 ({x},{y}) 相似度={ball[2]:.2f}")
                            used.append("LOOT_ORB")
                            orb_cleared = orb_visible = False
                            orb_reason = None
                            def same_loot_stage(img):
                                try:
                                    return safe() and match_stage(img, loot_reader.stage_reader) == stage and safe()
                                except MatchFrameExpired:
                                    print(f"[{kind}覆核] {stage} 回合讀取中止，結果未確認")
                                    return False

                            time.sleep(.72)
                            if safe():
                                after = current()
                                remaining_loot = detect(after)
                                missing = not any(near(ball,p) for p in remaining_loot)
                                if missing and can_collect(after) and same_loot_stage(after):
                                    time.sleep(.22)
                                    if not safe():
                                        break
                                    confirm = current()
                                    under_icons = kind == "晶球" and 440 <= x <= 580 and 211 <= y <= 271
                                    valid_scene = can_collect(confirm)
                                    final_loot = detect(confirm) if valid_scene else []
                                    clear = (valid_scene and not any(near(ball,p) for p in final_loot)
                                             and same_loot_stage(confirm))
                                    if clear and under_icons:
                                        from tft_orbs import augment_strip
                                        under_icons = bool(augment_strip(frame) or augment_strip(fresh))
                                    if clear and under_icons:
                                        time.sleep(.55)
                                        if not safe():
                                            break
                                        late = current()
                                        clear = (can_collect(late) and same_loot_stage(late)
                                                 and obscured_orb_clear(late, ball, detect, near))
                                        if not clear:
                                            print(f"[晶球覆核] {stage} 海克斯圖示附近仍有遮擋或藍邊，保留重試 ({x},{y})")
                                    if clear:
                                        print(f"[{kind}] {stage} ({x},{y}) 同回合連續兩幀消失")
                                        if kind == "晶球":
                                            orb_space.disappeared(ball, same_stage=True, confirmed=True)
                                            orb_cleared = True
                                            orb_backoff.failed.pop((x, y, orb_sizes[ball]), None)
                                            gain = None
                                            if transferring:
                                                orb_reason = "轉場中"
                                            elif not isolated_orb_change(
                                                    ball, (found_orbs, fresh_loot, remaining_loot, final_loot), orb_min_sim):
                                                orb_reason = "多球變動或目標不唯一"
                                            elif any(coins(img) for img in (frame, fresh, after, confirm)):
                                                orb_reason = "同時有金幣"
                                            else:
                                                reward_frames = frame, fresh, after, confirm
                                                def next_clear():
                                                    if not safe():
                                                        return
                                                    sample = current()
                                                    if (can_collect(sample) and same_loot_stage(sample)
                                                            and not coins(sample) and isolated_orb_change(
                                                                ball, (found_orbs, fresh_loot, final_loot,
                                                                       detect(sample)), orb_min_sim)):
                                                        return sample
                                                gain = orb_reward_delta(reward_frames, board_plan, next_clear)
                                                if not gain and is_pve_stage:
                                                    gain = pve_orb_component(reward_frames, board_plan, stage, next_clear)
                                                if gain:
                                                    orb_space.reward(ball, gain)
                                                else:
                                                    orb_reason = "未取得穩定候補或散件增量"
                                            print(f"[晶球證據] {stage} ({x},{y}) {orb_space.evidence_summary(ball)} "
                                                  f"{gain or '獎勵未獨立確認'}")
                                        if kind=="金幣" and safe() and shop_open:
                                            ending = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                                            try:
                                                balance = read_balance(ending,loot_reader) if same_loot_stage(ending) else None
                                            except MatchFrameExpired:
                                                balance = None
                                            gain = before_gold is not None and balance is not None and balance>before_gold
                                            print(f"[金幣] {stage} 餘額 {before_gold}→{balance} 增加確認={gain}")
                                            if gain:
                                                orb_space.reward(ball, True)
                                        if kind == "金幣" or orb_cleared:
                                            orb_tries[key] = 2
                                elif not missing and kind == "晶球":
                                    if can_collect(after) and same_loot_stage(after):
                                        orb_visible = loot_target_present(ball, remaining_loot, near, orb_min_sim)
                                        if not board_plan.blocked:
                                            orb_backoff.visible_after_move((x, y, orb_sizes[ball]), stage, time.monotonic())
                                        elif (sent_points == len(route) and
                                              orb_space.observe_stuck(ball, roster(after)[1], remaining_loot, after)):
                                            shop_turns.pending = True
                                            print(f"[晶球騰位] {stage} ({x},{y}) 移動後原球仍在且九格全滿，交回經濟決策")
                                    print(f"[晶球覆核] {stage} ({x},{y}) 仍可見 次數={orb_tries[key]}/2 "
                                          f"滿席鎖定={board_plan.blocked} " +
                                          ("下拍重新辨識" if orb_tries[key] < 2 else "本回合已達重試上限"))
                                elif not missing and kind == "金幣" and orb_tries.get(key, 0) >= 2 and not board_plan.blocked:
                                    sk = next((p for p in orb_stuck if near(p, ball)), ball[:2])
                                    orb_stuck[sk] = orb_stuck.get(sk, 0) + 1
                                    if orb_stuck[sk] >= 2:
                                        orb_ignore.append(ball[:2])
                                        print(f"[金幣] {stage} 連續多回合未消失，將 ({x},{y}) 加入本場假目標略過名單")
                            if kind == "晶球":
                                orb_space.finish_pickup(ball, orb_tries[key], orb_visible, live_bridge,
                                                        f"{stage}:{key}", orb_reason)
                            if live_bridge is not None and live_bridge.think_engine.power_search:
                                shop_turns.picked_up(kind, orb_cleared, orb_tries[key], board_plan.blocked)
                            break
                        else:
                            if not shop_turn and shop_open and stage!=resumed_stage and home and bench and safe():
                                try:
                                    level_reader = augment_reader.economy_engine(
                                        stage, "備戰等級", safe, observed_at + 25, level_strip=True)
                                    level = get_level(frame, level_reader)
                                except MatchFrameExpired:
                                    continue
                                if board_plan.recovery and board_plan.recovery.state in ("done","stop"):
                                    board_plan.recovery = None
                                job = board_plan.recovery or recycle
                                craft = None
                                if (not job and live_bridge is not None and live_bridge.think_engine.power_search
                                        and shop_turns.checked and not shop_turns.pending and not check_deploy
                                        and not gear_window and not has_space(frame) and not orb_space.retry
                                        and not orb_space.blocked and hp is not None and hp > 20
                                        and "SELL" not in used and "SELL_UNCONFIRMED" not in used
                                        and "RECOVER_CRAFT" not in used and used.count("EQUIP") < 4
                                        and short_countdown(frame, stage) is None):
                                    from tft_recycle import recovery_candidate
                                    craft = recovery_candidate(board_plan, board, bench, level,
                                                               live_bridge.just_bought_this_stage)
                                    if craft and bench_slot(craft[0][0]) in live_bridge.sell_failed_slots:
                                        craft = None
                                if craft or (job and job.state not in ("stop","done")):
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
                                    if craft:
                                        from tft_recycle import recover_craft
                                        def craft_ready(recheck=False):
                                            return ready(recheck) and (not recheck or
                                                (short_countdown(current(), stage) is None and safe()))
                                        recover_craft(board_plan, craft, stage, used, inspect_slot, current,
                                                      craft_ready, sell_holder, handoff, live_bridge.confirmed_sale,
                                                      confirm_bench_sale)
                                        if "SELL" in used:
                                            shop_turns.pending = True
                                        continue
                                    if job.run(board_plan,stage,frame,used,inspect_slot,current,ready,handoff,sell_holder,tooltip):
                                        continue
                                if live_bridge is not None and live_bridge.think_mode:
                                    _core_now, _ = live_bridge.think_engine.dynamic_target_sets()
                                else:
                                    _core_now = meta_guard.comps[meta_guard.locked_idx]["core"] if meta_guard.locked_idx is not None else ()
                                def _pick_board_plan(img):
                                    if live_bridge is not None:
                                        return live_bridge.choose_board_plan(
                                            board_plan, img, level, used,
                                            stage=stage, hp=hp, gold=gold,
                                            core_names=_core_now, shop_names=shop_names,
                                        )
                                    return board_plan.plan(img, level, used, allow_swap=True)
                                remaining = shop_turns.seconds_left(frame,stage,observed_at)
                                if (board_plan.swap_review and not gear_window and not check_deploy and not board_plan.pending_pair
                                        and (remaining is None or remaining > 5)
                                        and scans_done() < scan_cap and level and len(board_plan.population_bars(board)) <= level
                                        and not board_plan.collapsed(bench) and safe()):
                                    if board_plan.review_swap_slots(frame, stage, partial(inspect_slot,swap_title=True),
                                                                    verified_board_frame, used,
                                                                    scan_cap - scans_done()):
                                        continue
                                # 上棋前優先認名，避免未知棋亂擺角落或上重複棋（受單回合總掃描上限約束）
                                known_fit = check_deploy and level and any(
                                    board_plan.known.get(x) and board_plan.can_fit(board_plan.known[x], level, board)
                                    for x, _ in bench)
                                if (level and not known_fit and (remaining is None or remaining > 4)
                                        and board_plan.can_fit(None, level, board) and scans_done() < scan_cap
                                        and safe() and has_space(frame)):
                                    pre_unknown = board_plan.next_inspection(bench, stage)
                                    if pre_unknown:
                                        ux, uy = pre_unknown
                                        used.append("INSPECT")
                                        inspect_slot(ux, uy + 48)
                                        continue
                                    if (live_bridge is not None and live_bridge.position_model
                                            and used.count("FIELD_INFO") < 1):
                                        # Check a field identity without consuming the whole deploy window.
                                        unknown_field = board_plan.next_board_inspection(board, stage)
                                        if unknown_field:
                                            ux, uy = unknown_field
                                            used.append("FIELD_INFO")
                                            inspect_slot(ux, uy+48, True)
                                            continue
                                plan_start = time.monotonic()
                                plan = _pick_board_plan(frame)
                                remaining = shop_turns.seconds_left(frame,stage,observed_at)
                                if plan:
                                    print(f"[操作預算] {stage} {plan[0]} 剩餘={remaining} "
                                          f"取幀後={time.monotonic()-observed_at:.2f}s 推演={time.monotonic()-plan_start:.2f}s")
                                if plan and plan[0] == "EQUIP":
                                    holder = board_plan.roles.get((plan[2][0], plan[2][1]-48))
                                    item = plan[3][3]
                                    fit = board_plan.guide.holder_fit(item, holder)
                                    print(f"[配裝] {stage} 棋子={holder} 裝備={item} 依據={('通用','跨陣同棋','本陣同棋')[fit]}")
                                if board_time_short(plan, remaining):
                                    if (live_bridge is not None and plan and plan[0] == "EQUIP"):
                                        recipe = plan[3][3] if len(plan) > 3 and len(plan[3]) > 3 else None
                                        live_bridge.record_gear_countdown_skip(stage, recipe)
                                    print(f"[備戰倒數] {stage} 取幀剩{remaining}秒，略過耗時操作 {plan[0]}")
                                    plan = None
                                # 同一筆送出前攔截後讓出一輪，避免一直重讀同一格擋住其他操作。
                                if deferred_drag is not None:
                                    if plan == deferred_drag:
                                        plan = None
                                    deferred_drag = None
                                print(f"[備戰] 等級={level} 已上場={len(board)} 候補={len(bench)} 裝備={list(board_plan.items(frame))} 血條={bench}")
                                if plan and plan[0] == "EQUIP" and board_plan.equipment_full((plan[2][0], plan[2][1] - 48)):
                                    # 外部決策也要核對可用欄位，不自行改派另一隻棋子。
                                    plan = None
                                if plan and plan[0]=="EQUIP" and recycle and not recycle.equipped_only and recycle.state=="search" and not stage.startswith(("4-","5-","6-","7-")):
                                    plan=None
                                if plan and safe():
                                    fresh = current()
                                    if plan != _pick_board_plan(fresh) or not safe():
                                        continue
                                    if board_time_short(plan, shop_turns.seconds_left(fresh, stage)):
                                        if live_bridge is not None and plan[0] == "EQUIP":
                                            recipe = plan[3][3] if len(plan) > 3 and len(plan[3]) > 3 else None
                                            live_bridge.record_gear_countdown_skip(stage, recipe)
                                        print(f"[備戰倒數] {stage} 新幀時間不足，不送出 {plan[0]}")
                                        continue
                                    code,(x,y),(tx,ty),key = plan
                                    if code in ("POSITION","BENCH") and live_bridge is not None and live_bridge.position_model:
                                        from tft_position_learning import probability
                                        who = (board_plan.roles.get((x,y-48)) if code=="POSITION"
                                               else board_plan.known.get(x))
                                        back_p = probability(live_bridge.position_model, board_plan, who)
                                        print(f"[站位學習] {stage} {code} 棋名={who} "
                                              f"後排估計={round(back_p,3) if back_p is not None else '未知'} "
                                              f"目標={(tx,ty)} 場上同名={bool(who and who in board_plan.roles.values())}")
                                    grab_y = bench_grab_y(y - 47) if code == "BENCH" else y
                                    if code == "POSITION":
                                        position_source = (x, y - 48)
                                        position_name = board_plan.roles.get(board_plan.same_tile(position_source, board_plan.roles))
                                        if any(dest == (tx, ty) and old_name == position_name
                                               and board_plan.same_tile(position_source, [bar])
                                               for bar, dest, old_name in position_retries):
                                            # 保留本輪規劃次數，但已補拖的同一指令不再送第三次。
                                            used.append(code)
                                            print(f"[站位覆核] {stage} 同回合已校正，略過重送 {position_source} → {(tx, ty)}")
                                            continue
                                        grab_y = position_source[1] + 62
                                    if code == "SWAP":
                                        swap_start = time.monotonic()
                                        action_heartbeat("交換前置覆核")
                                        inspect_swap = partial(inspect_slot, swap_title=True)
                                        pair, reason = board_plan.confirm_swap_pair(plan, fresh, inspect_swap, verified_board_frame)
                                        print(f"[交換覆核] {stage} 送出前{'通過' if pair else '取消'} "
                                              f"耗時={time.monotonic()-swap_start:.2f}s 配對={key} 結果={reason}")
                                        if not pair:
                                            continue
                                        if not safe():
                                            continue
                                        left = shop_turns.seconds_left(current(), stage)
                                        if board_time_short(plan, left, pair_checked=True):
                                            print(f"[備戰倒數] {stage} 兩格覆核後剩{left}秒，取消交換")
                                            continue
                                        # 只使用兩格詳情剛確認的棋身，保留原計畫供事後核對。
                                        (x, grab_y), (tx, ty) = swap_drag_points(pair[1], pair[0])
                                    if code in ("EQUIP", "POSITION", "BENCH"):
                                        check_start = time.monotonic()
                                        latest = verified_board_frame()
                                        reason = board_plan.drag_ready(plan, fresh, latest)
                                        print(f"[棋盤操作] {stage} {code} 送出前={reason or '通過'} "
                                              f"覆核耗時={time.monotonic()-check_start:.2f}s")
                                        if reason or not safe():
                                            deferred_drag = plan
                                            if code == "EQUIP" and board_plan.equipment_learner is not None:
                                                board_plan.equipment_learner.pending = None
                                            continue
                                        fresh = latest
                                    label = {"BENCH":"上棋", "POSITION":"調整站位", "EQUIP":"分配裝備", "SWAP":"替換核心上陣"}[code]
                                    indicate({"BENCH":"BENCH", "POSITION":"POSITION", "SWAP":"POSITION"}.get(code, "WAIT"), label)
                                    used.append(code)
                                    drag_start = time.monotonic()
                                    dragged = drag_unit(*screen(x,grab_y),*screen(tx,ty),guard=safe,
                                                        bench_retry=code in ("POSITION", "SWAP"),
                                                        check_cursor=code in ("EQUIP", "BENCH"))
                                    dropped_at = time.monotonic()
                                    # 連續整理棋盤可能耗完整個備戰期。只交出新幀，不沿用拖曳前的商店。
                                    # 首件合裝尚有第二件待處理時保留原流程。
                                    if (dragged and live_bridge is not None and live_bridge.think_engine.power_search
                                            and (code != "EQUIP" or key[1] is None)):
                                        if code == "BENCH":
                                            shop_turns.deployed(stage, hp, gold)
                                        else:
                                            shop_turns.request_observation()
                                    if code == "EQUIP":
                                        if not dragged:
                                            if board_plan.equipment_learner is not None:
                                                board_plan.equipment_learner.pending = None
                                            if key[1] is None:
                                                board_plan.pending_pair = None
                                            print(f"[棋盤] {stage} {label} {plan} 變化符合=None 原因=拖曳中斷")
                                            continue
                                        ok = board_plan.verify_equip_frames(
                                            plan, drag_frames(equipping=True), before=fresh)
                                        print(f"[棋盤操作] {stage} EQUIP 拖曳={dropped_at-drag_start:.2f}s "
                                              f"覆核={time.monotonic()-dropped_at:.2f}s")
                                        if ok is not True and board_plan.equipment_learner is not None:
                                            board_plan.equipment_learner.pending = None
                                        if ok is False:
                                            board_plan.record_equip_failure(plan[2])
                                            print(f"[裝備] {stage} 目標 {plan[2]} 組件仍在原格，加入本回合黑名單")
                                        elif ok is None:
                                            # 第二件可能已消耗，不能讓舊的待合裝紀錄卡住後續操作。
                                            if key[1] is None:
                                                board_plan.pending_pair = None
                                            print(f"[裝備] {stage} 目標 {plan[2]} 畫面不穩或驗證中斷，無法確認給裝")
                                        print(f"[棋盤] {stage} {label} {plan} 變化符合={ok}")
                                        continue
                                    if not dragged:
                                        if code == "SWAP":
                                            board_plan.remember_unit(pair[0], None, field=True)
                                            board_plan.remember_unit(pair[1], None)
                                        print(f"[棋盤] {stage} {label} {plan} 變化符合=None 原因=拖曳中斷")
                                        continue
                                    if code == "BENCH":
                                        def retry_bench(bar):
                                            if not safe():
                                                return None
                                            bench_retries.add(bench_slot(bar[0]))
                                            # 沿用右鍵已命中棋身的位置；只放慢抓取，不改棋子或落點。
                                            bx, by = bar
                                            print(f"[上棋覆核] {stage} 原棋未移動，補拖一次 {bar} → {(tx, ty)}")
                                            if drag_unit(*screen(bx, bench_grab_y(by)),
                                                         *screen(tx, ty), guard=safe, bench_retry=True):
                                                return drag_frames(bench_drop=True, deploying=True)
                                            return None

                                        ok = board_plan.verify_bench_frames(
                                            plan, fresh, drag_frames(bench_drop=True, deploying=True),
                                            inspect_slot=inspect_slot, current=verified_board_frame,
                                            retry_drag=None if bench_slot(x) in bench_retries else retry_bench,
                                        )
                                        if ok is not True:
                                            board_plan.bench_failed_slots.add(bench_slot(x))
                                            reason = "原備戰格未移動" if ok is False else "原格與落點無法確認"
                                            print(f"[棋盤] {stage} {label} {plan} 變化符合={ok} 原因={reason}")
                                            continue
                                    elif code == "SWAP":
                                        def retry_swap(bench_bar, field_bar):
                                            # 只校正同一對棋子的抓取點，不重新選棋或累加決策次數。
                                            if not swap_retry_fits(time.monotonic() - loop_started):
                                                print(f"[交換覆核] {stage} 本輪不足以完成二次拖動與雙格覆核")
                                                return False
                                            check = verified_board_frame()
                                            if check is None:
                                                return
                                            if not swap_retry_fits(time.monotonic() - loop_started, short_countdown(check, stage)):
                                                print(f"[交換覆核] {stage} 本輪耗時或倒數不足，取消追加拖動")
                                                return False
                                            field_now, bench_now = roster(check)
                                            src = board_plan.same_tile(bench_bar, bench_now)
                                            dst = board_plan.same_tile(field_bar, field_now)
                                            if not src or not dst or board_plan.collapsed(bench_now):
                                                return
                                            grab, drop = swap_drag_points(src, dst, retry=True)
                                            print(f"[交換覆核] {stage} 兩格棋名未變，原配對校正一次 {grab} → {drop}")
                                            if drag_unit(*screen(*grab), *screen(*drop), guard=safe, bench_retry=True):
                                                return drag_frames(bench_drop=True, deploying=True, swapping=True)

                                        ok = board_plan.verify_swap_frames(
                                            plan, drag_frames(bench_drop=True, deploying=True, swapping=True), inspect_swap,
                                            verified_board_frame,
                                            retry_drag=retry_swap, before=fresh, recheck_missing=True,
                                        )
                                        if ok is None:
                                            board_plan.swap_review = (stage,key[0],bench_slot(key[1]))
                                            print(f"[棋盤] {stage} {label} {plan} 變化符合=None 原因=兩格位置或棋名無法確認")
                                            continue
                                        if ok and live_bridge is not None:
                                            live_bridge.record_swap(key[2], key[3], stage)
                                        print(f"[交換耗時] {stage} 拖曳={dropped_at-drag_start:.2f}s "
                                              f"雙向覆核={time.monotonic()-dropped_at:.2f}s 原配對={key} 結果={ok}")
                                    elif code == "POSITION":
                                        def retry_position(bar):
                                            if not safe():
                                                return None
                                            # 詳情右鍵已在血條下方 62px 命中，沿用同一棋身和原定落點。
                                            position_retries.append((bar, (tx, ty), position_name))
                                            print(f"[站位覆核] {stage} 原棋未移動，校正抓取一次 {bar} → {(tx, ty)}")
                                            # 長距離補拖縮短每步位移，仍只放在原定落點。
                                            steps = max(12, math.ceil(math.dist((bar[0], bar[1]+62), (tx, ty)) / 30))
                                            if drag_unit(*screen(bar[0], bar[1]+62), *screen(tx, ty),
                                                         guard=safe, bench_retry=True, steps=steps):
                                                return drag_frames(bench_drop=True, deploying=True, positioning=True)
                                            return None

                                        ok = board_plan.verify_position_frames(
                                            plan, fresh, drag_frames(bench_drop=True, deploying=True, positioning=True),
                                            inspect_slot=inspect_slot, current=verified_board_frame,
                                            retry_drag=retry_position,
                                        )
                                        print(f"[棋盤操作] {stage} POSITION 拖曳={dropped_at-drag_start:.2f}s "
                                              f"覆核={time.monotonic()-dropped_at:.2f}s")
                                        if ok is not True:
                                            reason = "棋子仍在原格" if ok is False else "原格與指定落點無法確認"
                                            print(f"[棋盤] {stage} {label} {plan} 變化符合={ok} 原因={reason}")
                                            continue
                                    print(f"[棋盤] {stage} {label} {plan} 變化符合={ok}")
                                    continue
                                reserve_shop = (live_bridge is not None and live_bridge.think_engine.power_search
                                                and shop_turns.reserve_shop_time(remaining, blocked_orb=orb_space.blocked)
                                                and not has_space(frame) and not board_plan.blocked)
                                if reserve_shop or (remaining is not None and remaining <= 4):
                                    # Do not spend the last seconds opening additional detail panels.
                                    scan_cap = 0
                                if (remaining is None or remaining > 4) and used.count("SPECIAL_EQUIP") < 4 and board and preparation(frame) and not board_plan.collapsed(bench) and safe():
                                    special_acted = False
                                    for sy, (sx, sy_c), ssig, sinfo in board_plan.special_candidates(
                                            frame, scans_done() < scan_cap):
                                        if not safe():
                                            break
                                        if sinfo is None:
                                            if reserve_shop:
                                                continue  # A batch of unknown tooltips can outlive the scan budget.
                                            board_plan.special_scanned.append(ssig.copy())
                                            used.append("SPECIAL_SCAN")
                                            hover_pos = screen(sx, sy_c)
                                            user32.SetCursorPos(*hover_pos)
                                            time.sleep(.38)
                                            cursor = wintypes.POINT()
                                            if (not safe() or not user32.GetCursorPos(ctypes.byref(cursor))
                                                    or (cursor.x, cursor.y) != hover_pos):
                                                special_acted = True
                                                break
                                            tip_frame = current()
                                            if not safe():
                                                break
                                            user32.SetCursorPos(*screen(955, 235))
                                            time.sleep(.14)
                                            tip_roi = np.s_[max(0, sy - 220):min(1057, sy + 180), 52:640]
                                            tip_crop = tip_frame[tip_roi]
                                            opened = cv2.absdiff(frame[tip_roi], tip_crop).mean() > 5.5
                                            tooltip_engine = augment_reader.match_engine(
                                                stage, args.device, safe, min(stop_at, last_hud+25, time.monotonic()+6.))
                                            try:
                                                ocr_rows = read_ocr(tooltip_engine, tip_crop) if opened and safe() else []
                                                ocr_rows = board_plan.new_tooltip_rows(frame[tip_roi], tip_crop, ocr_rows)
                                                sinfo = board_plan.classify_special_tooltip(ocr_rows, icon=ssig)
                                                if opened and safe() and sinfo["kind"] in ("unknown","boost"):
                                                    title = board_plan.special_title_crop(frame[tip_roi],tip_crop)
                                                    if title is not None:
                                                        rows = read_ocr(getattr(tooltip_engine,"unit_title_reader",tooltip_engine),title)
                                                        initial = sinfo
                                                        sinfo = board_plan.special_from_title(initial,rows)
                                                        print(f"[道具標題] {stage} y={sy} 初讀={initial['name']} "
                                                              f"標題={[(s,round(float(p),2)) for s,_,p in rows[:3]]} "
                                                              f"採用={sinfo is not initial}")
                                                if (opened and safe() and (board_plan.special_scan_limit > 1
                                                        or sinfo["name"] == "賊手套")
                                                        and sinfo["kind"] in ("unknown", "boost")):
                                                    # 小字徽章可能只讀到屬性。限同次提示補讀，不再移動滑鼠。
                                                    large = cv2.resize(tip_crop, None, fx=1.5, fy=1.5,
                                                                       interpolation=cv2.INTER_CUBIC)
                                                    enlarged_rows = board_plan.new_tooltip_rows(
                                                        frame[tip_roi], tip_crop, read_ocr(tooltip_engine, large), 1.5)
                                                    retry = board_plan.classify_special_tooltip(enlarged_rows, icon=ssig)
                                                    if sinfo["name"] in ("賊手套", "手套", "重器"):
                                                        print(f"[道具補讀] {stage} 初讀={sinfo['name']} 放大={retry['name']} 類型={retry['kind']}")
                                                    sinfo = board_plan.resolve_special_retry(sinfo, retry)
                                            except MatchFrameExpired:
                                                print(f"[特殊道具] {stage} 格y={sy} 提示辨識中止，未登記名稱")
                                                special_acted = True
                                                break
                                            if safe() and board_plan.special_icon_at(current(), sy, ssig):
                                                board_plan.remember_special(ssig, sinfo)
                                            print(f"[特殊道具] {stage} 格y={sy} 類型={sinfo['kind']} 名稱={sinfo['name']} 定位={sinfo['role']}")
                                            special_acted = True
                                            break
                                        if sinfo["kind"] == "anvil":
                                            indicate("SELL", f"開啟{sinfo['name']}")
                                            used.append("SPECIAL_EQUIP")
                                            if move_and_click(*screen(sx, sy_c), guard=safe):
                                                time.sleep(.75)
                                                anvil_pending = True
                                                print(f"[鐵砧] {stage} 裝備欄左鍵開啟 {sinfo['name']} y={sy}")
                                                special_acted = True
                                                break
                                        if sinfo["kind"] not in ("equip", "boost", "chest", "masterwork", "contract"):
                                            continue
                                        contract = sinfo["kind"] == "contract"
                                        chest = sinfo["kind"] == "chest"
                                        upgrade = sinfo["kind"] == "masterwork"
                                        tried_targets = {t for (fy, t) in board_plan.special_failed if fy == sy}
                                        target_u = None
                                        if (sinfo["kind"] == "equip" and board_plan.upgrade_holder
                                                and safe() and board_plan.special_icon_at(current(), sy, ssig)):
                                            target_u = board_plan.returned_upgrade(sinfo["name"],board)
                                        if target_u is None:
                                            target_u = board_plan.pick_special_target(sinfo, board, exclude=tried_targets)
                                        if target_u is None:
                                            if chest and "CHEST_WAIT" not in used:
                                                used.append("CHEST_WAIT")
                                                print(f"[裝備寶箱] {stage} 沒有已認名且可裝備的目標，保留原格 y={sy}")
                                            continue
                                        tx, ty = target_u
                                        if contract:
                                            holder = board_plan.roles[target_u]
                                            if remaining is not None and remaining <= 5:
                                                continue
                                            if inspect_slot(tx,ty+48,field=True,verify_only=True) != holder:
                                                board_plan.special_failed.add((sy,target_u))
                                                print(f"[唱片合約] {stage} {holder} 身分未確認，取消使用")
                                                special_acted = True
                                                break
                                        if upgrade:
                                            if "MASTERWORK" in used or (remaining is not None and remaining <= 8):
                                                continue
                                            used.append("MASTERWORK")
                                            holder = board_plan.roles[target_u]
                                            if inspect_slot(tx,ty+48,field=True,verify_only=True) != holder:
                                                print(f"[傑作升級] {stage} 目標身分未確認，保留道具")
                                                special_acted = True
                                                break
                                        before_sp = verified_board_frame()
                                        bars, reserves = roster(before_sp) if before_sp is not None else ([], [])
                                        wearable = sinfo["kind"] == "equip"
                                        if (not reserves or board_plan.collapsed(reserves)
                                                or board_plan.same_tile(target_u, bars) != target_u
                                                or ((wearable or chest) and board_plan.equipment_full(target_u))
                                                or not board_plan.special_icon_at(before_sp, sy, ssig) or not safe()
                                                or (upgrade and short_countdown(before_sp, stage) in range(7))):
                                            print(f"[特殊道具] {stage} 格y={sy} 回合、原格或目標未確認，取消拖曳")
                                            special_acted = True
                                            break
                                        indicate("WAIT", f"穿戴{sinfo['name']}")
                                        used.append("SPECIAL_EQUIP")
                                        ok_sp = None
                                        if drag_unit(*screen(sx, sy_c), *screen(tx, ty + 48), guard=safe, check_cursor=True):
                                            if upgrade:
                                                board_plan.upgrade_holder = (stage,target_u,holder,None)
                                                anvil_pending = "masterwork"
                                                print(f"[傑作升級] {stage} 已拖至={holder} 等待聖光裝備選單，未記入穿裝")
                                                time.sleep(.75)
                                                special_acted = True
                                                break
                                            ok_sp = board_plan.verify_emblem_frames(
                                                target_u, sinfo["name"], sy, before_sp, drag_frames(equipping=True),
                                                record_item=wearable)
                                        if ok_sp is False and not sinfo.get("emblem"):
                                            board_plan.special_failed.add((sy, target_u))
                                        elif not ok_sp:
                                            # 來源可能已消耗。未確認前不能把同圖示立刻再拖一次。
                                            board_plan.emblem_unconfirmed.append(ssig.copy())
                                        if contract:
                                            if ok_sp is True:
                                                board_plan.recording_artists[holder] = target_u
                                            print(f"[唱片合約] {stage} 目標={holder} 原格消耗確認={ok_sp} 不占裝備格")
                                            special_acted = True
                                            break
                                        if chest:
                                            if ok_sp is True:
                                                board_plan.reserve_chest_slot(target_u)
                                            print(f"[裝備寶箱] {stage} y={sy} 目標={board_plan.roles.get(target_u)} "
                                                  f"原格消耗確認={ok_sp} 實際裝備名尚未確認")
                                            special_acted = True
                                            break
                                        kind_label = "徽章覆核" if sinfo.get("emblem") else "特殊道具"
                                        print(f"[{kind_label}] {stage} 格y={sy} {sinfo['name']} 目標={target_u} "
                                              f"穿戴確認={ok_sp} 本回合掃描={used.count('SPECIAL_SCAN')}")
                                        special_acted = True
                                        break
                                    if special_acted:
                                        continue
                                _urgent_econ = (hp is not None and hp <= 30) or (gold is not None and gold >= 70)
                                field_limit = 1 if review_unknown or (recycle and recycle.state=="search") else 2
                                if ((not _urgent_econ or review_unknown or shop_turns.checked)
                                        and scans_done() < scan_cap and used.count("FIELD_INFO") < field_limit
                                        and not board_plan.collapsed(bench) and safe()):
                                    if recycle and recycle.state=="search":
                                        unscanned = [p for p in board if p not in board_plan.roles]
                                        if unscanned:
                                            prefer_back = any(k not in (2, 3, 7) for k,_ in board_plan.components(frame))
                                            target_b = unscanned[-1 if prefer_back else 0]
                                        else:
                                            target_b = None
                                    else:
                                        target_b = board_plan.next_board_inspection(board, stage)
                                    if target_b:
                                        x,y = target_b
                                        used.append("FIELD_INFO")
                                        inspect_slot(x,y+48,True)
                                        continue
                                if len(bench)>=1 and scans_done() < scan_cap and safe():
                                    unknown = board_plan.next_inspection(bench,stage)
                                    if unknown:
                                        x,y = unknown
                                        used.append("INSPECT")
                                        inspect_slot(x,y+48)
                                        continue
                            elif not shop_turn and shop_open and stage!=resumed_stage and home and board and preparation(frame) and not board_plan.collapsed(bench) and scans_done() < scan_cap and safe():
                                target_b = board_plan.next_board_inspection(board, stage)
                                if target_b:
                                    x,y = target_b
                                    used.append("FIELD_INFO")
                                    inspect_slot(x,y+48,True)
                                    continue
                        if moved:
                            continue
                        frame = original
            if not stage:
                last_capture_region = mon
                raw = np.array(sct.grab(mon))
                frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            disp = cv2.resize(frame, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), interpolation=cv2.INTER_AREA)

            res = yolo.predict(disp, imgsz=640, conf=0.32, device=device, verbose=False)[0]
            dets, last_yolo_boxes, last_det_counts = extract_yolo_detections(
                res, YOLO_INPUT_SIZE,
                frame_for_teams=canonical(frame) if (playing and stage) else None,
                team_corrector=correct_teams if (playing and stage) else None,
            )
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
                    last_yolo_boxes = []
                    last_det_counts = {}
                    emit_flylock("WAIT", "IDLE", pulse(), None, None, lobby_buttons=queue_mgr.buttons)
                    step_count += 1
                    time.sleep(1.5)
                    continue

            # 3. 商店與金幣 OCR（每 2 拍更新一次，奇數拍沿用快取避免閃爍）
            previous_hp = hp
            refresh_shop = bool(stage) or step_count % 2 == 0 or pending_guide_buy is not None
            if refresh_shop:
                if stage:
                    try:
                        shop_names, hp, gold = read_stage_hud(frame, frame_engine, hp, shop_open)
                    except MatchFrameExpired:
                        print(f"[經濟診斷] {stage} 未進決策 畫面讀取逾時或控制中斷")
                        continue
                else:
                    shop_names, hp, gold = parse_shop_and_hud(frame, ocr_engine, hp, gold)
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
                if learner and playing:
                    learner.observe(stage, hp)
                _owned_now = (list(board_plan.roles.values()) + list(board_plan.known.values())) if playing else None
                if live_bridge is not None and live_bridge.think_mode:
                    last_shop_hits = [1.0 if (s and s in board_plan.targets) else 0.0 for s in shop_names]
                else:
                    last_shop_hits = meta_guard.match_shop(shop_names, owned_names=_owned_now, stage=stage)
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
            pn[7] = 1.0 if (control_enabled or playing) else 0.25
            pn[8] = min(1.0, len(dets["my_unit"]) / 8.0)
            pn[9] = min(1.0, len(dets["enemy_unit"]) / 8.0)
            pn[10] = min(1.0, len(dets["carousel_unit"]) / 6.0)
            pn[11] = min(1.0, len(dets["item_component"]) / 6.0)
            pn[12] = 1.0 if len(dets["augment_card"]) > 0 else 0.0
            pn[13] = min(1.0, len(dets["loot_orb"]) / 4.0)
            pn[14] = 1.0 if gold is not None and gold >= 50 else 0.0
            pn[15] = 1.0 if gold is not None and gold >= 10 else 0.0
            pn[16] = int(stage[0]) / 7.0 if stage and stage[0].isdigit() else 0.0
            pn[17] = int(stage[2]) / 7.0 if stage and len(stage) >= 3 and stage[2].isdigit() else 0.0
            pn[18] = 1.0 if meta_guard.locked_idx is not None else 0.0
            pn[19] = min(1.0, board_plan.capacity / 9.0) if playing else 0.0
            pn[20] = min(1.0, len(board_plan.roles) / 8.0) if playing else 0.0
            _tc = {}
            if playing:
                for _c in board_plan.roles.values():
                    for _t in board_plan.guide.traits_of(_c):
                        _tc[_t] = _tc.get(_t, 0) + 1
            pn[21] = min(1.0, sum(1 for _v in _tc.values() if _v >= 2) / 5.0)
            pn[22] = 1.0 if (playing and any(board_plan.can_merge_buy(n) for n in shop_names if n)) else 0.0
            pn[23] = 1.0 if (hp is not None and hp <= 35) else (0.5 if (hp is not None and hp <= 60) else 0.0)
            last_pn = pn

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

            # 6. 果蠅大腦／統一指揮官前向決策
            if playing and stage:
                last_hud = time.monotonic()
                buy_deadline = min(stop_at, observed_at + 25)

                def buy_guard():
                    return (time.monotonic() < buy_deadline and not interrupted.is_set()
                            and not stopped.is_set() and not quit_requested.is_set()
                            and client_bounds(hwnd) == region and user32.GetForegroundWindow() == hwnd
                            and tft_window_foreground(mon, hwnd) == "tft")

                def economy_engine(action, *, level_strip=False):
                    return augment_reader.economy_engine(stage, action, buy_guard, buy_deadline,
                                                         level_strip=level_strip)

                def capture_shop():
                    if not buy_guard():
                        return None
                    return cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)

                def confirm_purchase(source, code):
                    slot = int(code[-1]) - 1
                    start = time.monotonic()
                    try:
                        reason = verify_shop_purchase(source, slot, shop_names[slot], gold, stage,
                                                      economy_engine(code), capture_shop, buy_deadline)
                    except MatchFrameExpired:
                        reason = "覆核OCR中止，重新觀察"
                    # Shop animations can briefly alter only the title or button ROI.  Keep
                    # the original rejection as the safe default, then allow one fresh-frame
                    # recheck.  The action is still sent only when the complete verifier passes.
                    if (reason.startswith("覆核期間畫面變動(") and buy_guard()
                            and time.monotonic() - loop_started < 8 and time.monotonic() + 0.2 < buy_deadline):
                        fresh = capture_shop()
                        if fresh is not None and buy_guard():
                            retry_start = time.monotonic()
                            try:
                                retry_reason = verify_shop_purchase(
                                    fresh, slot, shop_names[slot], gold, stage,
                                    economy_engine(code), capture_shop, buy_deadline)
                            except MatchFrameExpired:
                                retry_reason = "覆核OCR中止，重新觀察"
                            print(f"[買棋覆核] {stage} {code} 新鮮幀重驗="
                                  f"{time.monotonic()-retry_start:.2f}s 結果={retry_reason}")
                            reason = retry_reason
                    now = time.monotonic()
                    print(f"[買棋覆核] {stage} {code} 目標={shop_names[slot]!r} 金幣={gold} "
                          f"覆核={now-start:.2f}s dt={now-last_hud:.2f}s 結果={reason}")
                    if (live_bridge is not None and live_bridge.think_engine.power_search
                            and shop_turns.replan(reason)):
                        print(f"[經濟診斷] {stage} {code} 暫時攔截 下次新幀重算一次 原因={reason}")
                    return reason == "通過"

                def confirm_purchase_result(source, code, first_delay):
                    slot = int(code[-1]) - 1
                    start = time.monotonic()
                    receipts = [] if stage.endswith("-3") else None
                    try:
                        ok, after, balance, reason = verify_shop_result(
                            source, slot, gold, stage, economy_engine(code+"結果"), capture_shop, buy_guard,
                            first_delay, confirmed_frames=receipts)
                    except MatchFrameExpired:
                        ok, after, balance, reason = None, None, None, "結果不明，不補送"
                    if ok:
                        before_buy, after_buy = canonical(source), canonical(after)
                        board_plan.bought(before_buy, after_buy, shop_names[slot])
                        if stage.endswith("-3"):
                            draft_book.purchased(stage, after_buy, board_plan,
                                                 board_plan.field_limit(stage, live_bridge.last_level if live_bridge else 0),
                                                 prior=canonical(receipts[0]) if receipts else None,
                                                 before=before_buy)
                        if orb_space.after_purchase(before_buy, after_buy, shop_turns):
                            print(f"[晶球騰位] {stage} 買入後占格減少，下一幀核對空位與原球")
                        if live_bridge is not None:
                            live_bridge.confirmed_purchase(shop_names[slot])
                        if last_shop_hits[slot] > 0.5 or shop_names[slot] in board_plan.targets:
                            pop.active_fly.guide_hits += 1
                    elif ok is False:
                        if live_bridge is not None:
                            live_bridge.failed_shop_slots.add(slot)
                        if board_plan.capacity >= 9 or board_plan.blocked:
                            board_plan.merge_failed.add(shop_names[slot])
                            board_plan.blocked = True
                            board_plan.blocked_reason = f"{stage} {code} 滿席買入驗證失敗"
                            board_plan.free_reads = 0
                        else:
                            print(f"[買棋] {stage} {code} 僅暫停原格，候補={board_plan.capacity} 未滿席")
                    print(f"[驗證] {code} 畫面符合={ok} 金幣={gold}→{balance} 候補={board_plan.capacity} "
                          f"回合={stage} 目標={shop_names[slot]!r} 耗時={time.monotonic()-start:.2f}s 結果={reason}")
                    return ok

                def confirm_level(source):
                    start = time.monotonic()
                    try:
                        reason = (verify_level_target(source, stage, gold, economy_engine("F_LEVEL"), capture_shop,
                                                      buy_deadline) if shop_open else "原畫面商店未確認")
                    except MatchFrameExpired:
                        reason = "覆核OCR中止，重新觀察"
                    now = time.monotonic()
                    print(f"[升等覆核] {stage} 金幣={gold} 覆核={now-start:.2f}s "
                          f"dt={now-last_hud:.2f}s 結果={reason}")
                    if reason == "通過" and now-loop_started >= 9:
                        print(f"[升等覆核] {stage} 單輪已耗時 {now-loop_started:.2f}s，未送出並重新觀察")
                        return False
                    return reason == "通過"

                def confirm_level_result(source, sent, progress=None):
                    try:
                        ok, count, balance, reason = verify_level_result(
                            source, stage, gold, sent, economy_engine("F_LEVEL結果"), capture_shop, buy_guard, progress)
                    except MatchFrameExpired:
                        ok, count, balance, reason = None, 0, None, "結果不明，不補送"
                    print(f"[驗證] F_LEVEL x{sent} 畫面符合={ok} 金幣={gold}→{balance} 候補={board_plan.capacity} "
                          f"回合={stage} 確認次數={count} 結果={reason}")
                    return ok, count, balance

            fly = pop.active_fly
            live_decision = None
            if playing and stage:
                if live_bridge is not None:
                    live_bridge.on_stage_change(stage, hp)
                try:
                    streak = streak_value(frame, economy_engine("連勝")) if shop_open and gold else 0
                except MatchFrameExpired:
                    continue
                valid = match_choices(valid, coach, stage, used, gold, hp, shop_names, dets, streak, allow_multi_roll=True)
                if live_bridge is not None and live_bridge.think_mode:
                    if not live_bridge.autonomous and live_bridge.think_engine.top_routes:
                        board_plan.guide.choose(live_bridge.think_engine.top_routes[0].name)
                elif meta_guard.locked_idx is not None:
                    board_plan.guide.choose(meta_guard.comps[meta_guard.locked_idx]["name"])
                aug_start = time.monotonic()
                probe_aug = (
                    not valid[ACT_IDX["AUGMENT"]]
                    and not shop_open
                    and stage in ("2-1", "3-2", "4-2")
                    and used.count("AUGMENT") < 2
                )
                if probe_aug or valid[ACT_IDX["AUGMENT"]]:
                    augment_deadline = min(stop_at, observed_at + 25)

                    def augment_safe():
                        return (time.monotonic() < augment_deadline and not stopped.is_set()
                                and not interrupted.is_set() and not quit_requested.is_set()
                                and user32.GetForegroundWindow() == hwnd and client_bounds(hwnd) == region)

                    if not augment_safe():
                        continue
                    cards = ([(0.278, 0.49, 0.85), (0.500, 0.49, 0.85), (0.722, 0.49, 0.85)]
                             if probe_aug else sorted(dets["augment_card"], key=lambda b: b[0]))
                    readings = retry_augment_text(previous_augment, frame, stage, cards)
                    reused_text = readings is not None
                    if not reused_text:
                        try:
                            sheet_engine = augment_reader.augment_sheet_engine(
                                stage, "首讀", augment_safe, augment_deadline)
                            aug_rows = scan_augment_cards(frame, cards, sheet_engine)
                        except MatchFrameExpired:
                            continue
                        if not augment_safe():
                            print("[海克斯] 首讀後控制狀態或期限已變，重新觀察")
                            continue
                    if probe_aug and (reused_text or sum(
                        any(p > .42 and len(normalize_augment_ocr(t)) >= 2 for t, _, p in rows)
                        for _, rows in aug_rows
                    ) >= 2):
                        dets["augment_card"] = cards
                        valid[:] = 0
                        valid[ACT_IDX["AUGMENT"]] = 1
                if valid[ACT_IDX["AUGMENT"]]:
                    aug_scanned = time.monotonic()
                    known = set(board_plan.guide.augments)
                    known.update(name for _, name in board_plan.guide.global_augments)
                    known.update(augment_catalog_titles())
                    recovered_titles = False
                    if not reused_text:
                        readings = read_augment_choices(
                            frame, cards, aug_rows, known, ocr_engine, augment_safe,
                            reader=augment_reader, deadline=augment_deadline, stage=stage)
                        if readings is None:
                            continue
                        if not any(t for t, _, _ in readings):
                            try:
                                title_engine = augment_reader.augment_sheet_engine(
                                    stage, "全格補讀", augment_safe, augment_deadline)
                                readings = recover_augment_titles(frame, cards, readings, title_engine)
                            except MatchFrameExpired:
                                continue
                            if not readings:
                                log_augment_titles(stage, [""] * len(cards), known)
                                print(f"[海克斯] {stage} 全格缺標題，補讀未確認，重新觀察")
                                continue
                            if not augment_safe():
                                continue
                            recovered_titles = True
                    aug_read = time.monotonic()
                    card_texts = [(title, full) for title, full, _ in readings]
                    labels = [title for title, _ in card_texts]
                    log_augment_titles(stage, labels, known)
                    if live_bridge is not None:
                        live_bridge.observe_augments(labels, stage, hp, gold)
                    rerolled_set = {i for i in range(len(cards)) if f"AUG_REROLL_{i}" in used}
                    active_traits = []
                    for _ch in board_plan.roles.values():
                        active_traits.extend(board_plan.guide.traits_of(_ch))
                    if not augment_safe():
                        continue
                    aug_mode, aug_idx, aug_scores = decide_augment_action(
                        card_texts,
                        guide=board_plan.guide,
                        stage=stage,
                        hp=hp,
                        rerolled_slots=rerolled_set,
                        board_traits=active_traits,
                    )
                    aug_decided = time.monotonic()
                    if aug_mode == "WAIT" or not 0 <= aug_idx < len(cards):
                        continue
                    selected_card = cards[aug_idx]
                    title_band = readings[aug_idx][2]

                    def capture_augment():
                        if not augment_safe():
                            return None
                        return cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)

                    def confirm_augment():
                        nonlocal augment_retry
                        started = time.monotonic()
                        hint = (augment_reroll_band(frame, cards, readings, aug_idx)
                                if aug_mode == "REROLL" and title_band is None else None)
                        reason = augment_reader.verify(
                            frame, selected_card, title_band, stage, capture_augment, augment_safe,
                            augment_deadline, reroll_band=hint, expected_title=labels[aug_idx],
                            require_text=recovered_titles or bool(re.search(r"I{2,3}$", labels[aug_idx])),
                            known_titles=known)
                        now = time.monotonic()
                        if reason == "畫面已過期" and not reused_text and not recovered_titles and now < stop_at:
                            augment_retry = (frame, stage, cards, readings)
                        print(f"[海克斯覆核] {stage} {aug_mode} 第{aug_idx+1}格 首讀={aug_scanned-aug_start:.2f}s "
                              f"補讀={aug_read-aug_scanned:.2f}s 決策={aug_decided-aug_read:.2f}s "
                              f"覆核={now-started:.2f}s 畫面年齡={now-observed_at:.2f}s "
                              f"沿用文字={reused_text} 重抽補定位={hint is not None} "
                              f"全格補讀={recovered_titles} 結果={reason}")
                        return reason == "通過"

                    if aug_mode == "REROLL":
                        if len(cards) < 2 or not confirm_augment():
                            continue
                        rx_n, ry_n, _ = selected_card
                        btn_x = mon_left + int(rx_n * scr_w)
                        btn_y = mon_top + int(min(0.835, max(0.775, ry_n + 0.305)) * scr_h)
                        if move_and_click(btn_x, btn_y, guard=augment_safe):
                            used.append(f"AUG_REROLL_{aug_idx}")
                            print(f"[海克斯] 單格重抽第 {aug_idx + 1} 格({stage}) 原卡={labels[aug_idx]!r} 分數={aug_scores[aug_idx]:.1f} 點擊=({btn_x - mon_left},{btn_y - mon_top})")
                            time.sleep(.55)
                        else:
                            print(f"[海克斯] {stage} 重抽未送出，重新辨識")
                        continue
                    dets["augment_card"] = [selected_card]
                    valid[:] = 0
                    valid[ACT_IDX["AUGMENT"]] = 1
                    print(f"[海克斯] 評分決策({stage}) 候選={labels} 分數={[round(s, 1) for s in aug_scores]} -> 秒選第 {aug_idx + 1} 格 {labels[aug_idx]!r}")
                if shop_open:
                    if live_bridge is not None and live_bridge.think_mode:
                        _core_kws, _flex_kws = live_bridge.think_engine.dynamic_target_sets()
                        board_plan.targets = set(_core_kws | _flex_kws)
                    elif meta_guard.locked_idx is not None:
                        from tft_strategy import clean as _clean_name
                        _raw_kws = {_clean_name(k) for k in meta_guard.comps[meta_guard.locked_idx]["keywords"]}
                        board_plan.targets = {k for k in board_plan.stats if _clean_name(k) in _raw_kws}
                        _core_kws = meta_guard.comps[meta_guard.locked_idx]["core"]
                    else:
                        board_plan.targets = set()
                        _core_kws = ()
                if shop_open and board_plan.bad_shop>=3:
                    print(f"[經濟診斷] {stage} 未進決策 商店連續無法辨識={board_plan.bad_shop} 金幣={gold}")
                    emit_flylock("WAIT","商店文字受遮擋，暫停消費",pulse(playing),hp,gold,controlling=playing)
                    time.sleep(.45)
                    continue
                if live_bridge is not None and (not shop_open or valid[ACT_IDX["AUGMENT"]] or stage == resumed_stage):
                    cause = "商店未開或未辨識" if not shop_open else "海克斯處理中" if valid[ACT_IDX["AUGMENT"]] else "中途接管首輪"
                    print(f"[經濟診斷] {stage} 未進決策 {cause} 金幣={gold}")
                if shop_open and not stopped.is_set() and live_bridge is not None and not valid[ACT_IDX["AUGMENT"]]:
                    if stage == resumed_stage:
                        live_decision = None
                    else:
                        burst_actions_done = 0
                        burst_consumed = False
                        cur_raw = frame
                        shop_captured = observed_at
                        for burst_idx in range(MAX_ECON_BURST):
                            if key_pressed_once(VK_F9, key_state):
                                quit_requested.set()
                            if not safe() or not buy_guard():
                                burst_consumed = True
                                print(f"[經濟診斷] {stage} 第{burst_idx+1}拍停止 控制、視窗、期限或F9 畫面已過={time.monotonic()-last_hud:.2f}s")
                                break
                            if burst_idx > 0:
                                # 一拍可能包含多次 OCR 和兩幀結果確認。保留單筆覆核，
                                # 連發已耗時時交回外層取新幀，避免延用十多秒前的操作環境。
                                if burst_expired(burst_idx, time.monotonic() - last_hud,
                                                 time.monotonic() - loop_started, before_read=True):
                                    burst_consumed = True
                                    print(f"[經濟診斷] {stage} 本輪已耗時 {time.monotonic()-loop_started:.2f}s，結束連發並重新觀察")
                                    break
                                if tft_window_foreground(mon) != "tft":
                                    print(f"[經濟診斷] {stage} 連發中止 離開前景")
                                    break
                                shop_captured = time.monotonic()
                                cur_raw = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                                burst_engine = (augment_reader.match_engine(stage, args.device, buy_guard, buy_deadline)
                                                if session else ocr_engine)
                                refreshed = read_burst_hud(cur_raw, burst_engine, stage, hp)
                                if refreshed is None or not buy_guard():
                                    print(f"[經濟診斷] {stage} 連發中止 回合、商店或控制複核未過 畫面已過={time.monotonic()-last_hud:.2f}s")
                                    break
                                raw_s, hp_b, gold_b = refreshed
                                shop_names = board_plan.shop(raw_s)
                                if hp_b is not None:
                                    hp = hp_b
                                gold = gold_b
                                if gold is None or board_plan.bad_shop >= 3:
                                    print(f"[經濟診斷] {stage} 連發中止 金幣={gold} 商店連續無法辨識={board_plan.bad_shop}")
                                    break
                            canon_now = canonical(cur_raw)
                            if burst_idx > 0:
                                board_plan.observe(canon_now, stage)
                                _owned_b = list(board_plan.roles.values()) + list(board_plan.known.values())
                                if live_bridge.think_mode:
                                    last_shop_hits = [1.0 if (s and s in board_plan.targets) else 0.0 for s in shop_names]
                                else:
                                    last_shop_hits = meta_guard.match_shop(shop_names, owned_names=_owned_b, stage=stage)
                            cur_board, cur_bench = roster(canon_now)
                            try:
                                cur_lv, seen_xp, seen_need = read_level_xp(
                                    canon_now, economy_engine("讀取等級", level_strip=True))
                            except MatchFrameExpired:
                                # Do not fall back to the outer single-action executor.
                                burst_consumed = True
                                break
                            player_bars = board_plan.population_bars(cur_board)
                            live_bridge.sync_level(cur_lv, len(player_bars), seen_xp, seen_need)
                            # Two identical missed bars can still describe a full board.
                            has_open_now = has_space(canon_now)
                            if (not has_open_now and cur_lv and cur_board and cur_bench and cur_lv == live_bridge.last_level
                                    and board_plan.can_fit(None, cur_lv, cur_board) and buy_guard()):
                                check_frame = capture_shop()
                                if check_frame is not None:
                                    second = canonical(check_frame)
                                    check_board, check_bench = roster(second)
                                    if (has_space(second) and observed_bench_slots(cur_bench) is not None
                                            and observed_bench_slots(cur_bench) == observed_bench_slots(check_bench)
                                            and verified_population_gap(board_plan, cur_lv, cur_board, check_board, check_bench)):
                                        has_open_now = True
                                        print(f"[人口覆核] {stage} 新幀確認藍字，兩幀場上={len(cur_board)} 等級={cur_lv}")
                            in_prep_now = economy_preparation(board_plan, cur_lv, cur_board, cur_bench, has_open_now)
                            if stage.endswith(("-2", "-3")):
                                draft_book.observe(stage, canon_now, cur_board, cur_bench, board_plan,
                                                   in_prep_now, board_plan.field_limit(stage, cur_lv))
                            if cur_bench and board_plan.partial_field(cur_board, has_open_now):
                                print(f"[人口覆核] {stage} 場上血條 {board_plan.last_field_size}→{len(cur_board)} "
                                      "未見人口空位，保留棋名與持裝，略過本幀營運")
                            # OCR can use up the remaining burst budget after the loop-entry check.
                            if burst_expired(burst_idx, time.monotonic() - last_hud, time.monotonic() - loop_started):
                                burst_consumed = True
                                print(f"[經濟診斷] {stage} 商店重讀後本輪已耗時 {time.monotonic()-loop_started:.2f}s，交回新幀")
                                break
                            board_plan.anvil_slots = bench_anvil_slots(canon_now, cur_bench) if in_prep_now else set()
                            if board_plan.anvil_slots and len(cur_bench) + len(board_plan.anvil_slots) >= 9:
                                board_plan.blocked = True
                                board_plan.blocked_reason = f"{len(cur_bench)}名英雄與{len(board_plan.anvil_slots)}個鐵砧占滿候補"
                            blocked_orb = orb_space.still_blocked(canon_now, cur_bench, orbs)
                            seconds = shop_turns.seconds_left(canon_now, stage, shop_captured)
                            if shop_turns.shop_closed(seconds, in_prep_now):
                                burst_consumed = True
                                print(f"[操作預算] {stage} 商店剩{seconds}秒，停止本幀消費推演")
                                break
                            if live_bridge.think_engine.power_search:
                                seconds = shop_turns.budget(stage, hp, gold, seconds)
                            allow_sell = bool(
                                in_prep_now
                                and (seconds is None or seconds > 3)
                                and safe()
                                and (not recycle or recycle.state in ("stop", "done", "search"))
                            )
                            # Normal inspection shares a tight budget with items and field OCR.
                            # A full bench can otherwise have no identifiable sale target at all.
                            if (live_bridge.think_mode and live_bridge.think_engine.power_search
                                    and allow_sell and (seconds is None or seconds > 5)
                                    and not board_plan.recovery and not has_open_now
                                    and not shop_turns.defer_inspection(stage,hp,gold,cur_lv,blocked_orb)
                                    and (board_plan.blocked or not shop_turns.reserve_shop_time(
                                        seconds, blocked_orb=blocked_orb))
                                    and "SELL_UNCONFIRMED" not in used
                                    and used.count("SELL") < 2 and burst_idx + 1 < MAX_ECON_BURST
                                    and buy_guard() and time.monotonic() + 1.5 < buy_deadline):
                                probe = board_plan.pressure_inspection(
                                    cur_bench, stage, used, live_bridge.just_bought_this_stage,
                                    live_bridge.sell_failed_slots, blocked_orb=blocked_orb, shop=shop_names,
                                    late=stage[:1] in ("5","6","7"),
                                    proactive=(seconds is None and stage[:1] in "3456789"
                                               and "INSPECT" not in used and not shop_turns.checked))
                                if probe:
                                    used.append("FULL_INSPECT")
                                    x, y = probe
                                    inspect_slot(x, y + 48)
                                    if blocked_orb:
                                        shop_turns.pending = True
                                    print(f"[滿席補認] {stage} 第{bench_slot(x)+1}格 "
                                          f"棋名={board_plan.known.get(x)} 已認名={len(board_plan.known)}/{len(cur_bench)} 重讀商店")
                                    # The details overlay invalidates the old shop and gold.
                                    continue
                            live_decision = live_bridge.decide_economy(
                                board_plan, canon_now, shop_names, gold, cur_lv, used,
                                board_positions=cur_board, bench_positions=cur_bench,
                                stage=stage, hp=hp, streak=streak,
                                core_names=_core_kws, shop_hits=last_shop_hits,
                                blocked_orb=blocked_orb, allow_sell=allow_sell,
                                # Reroll confirmation and the next shop read took
                                # 8-9s at 6-1. Leave time to buy a hit before combat.
                                allow_reroll=seconds is None or seconds > 9,
                                prep_seconds=seconds,
                                in_prep=in_prep_now,
                                board_full_ui=(not has_open_now),
                            )
                            if in_prep_now and gold is not None and any(shop_names):
                                if shop_turns.purchase_target:
                                    print(f"[換買覆核] {stage} 原目標={shop_turns.purchase_target} "
                                          f"仍在商店={shop_turns.purchase_target in shop_names} 重估={live_decision.summary}")
                                shop_turns.observed()
                            print(f"[經濟診斷] {stage} 第{burst_idx+1}拍 金幣={gold} 血量={hp} 等級={cur_lv} "
                                  f"備戰判定={in_prep_now} 上場={len(cur_board)} 候補血條={len(cur_bench)} "
                                  f"鐵砧格={sorted(i+1 for i in board_plan.anvil_slots)} 缺人口={has_open_now} "
                                  f"記憶格數={board_plan.capacity} 已認名={len(board_plan.known)} "
                                  f"滿席鎖定={board_plan.blocked} 連續有空位={board_plan.free_reads} "
                                  f"鎖定來源={board_plan.blocked_reason if board_plan.blocked else '無'} "
                                  f"晶球受阻={blocked_orb} 畫面已過={time.monotonic()-last_hud:.2f}s "
                                  f"{live_bridge.economy_trace} 決策={live_decision.act_code} 說明={live_decision.summary}")
                            if not in_prep_now:
                                # No clicks or team planner edits. Sample at most
                                # two trait descriptions per combat, never in prep.
                                tracker = getattr(live_bridge,"unlocks",None)
                                if (tracker and not cur_bench and cur_board and not preparation(canon_now)
                                        and tracker.observe_balance(stage,cur_lv,gold)):
                                    print(f"[解鎖追蹤] {stage} 戰鬥金幣複讀={gold} 推定派克門檻達成，等待商店")
                                if (tracker and playing and not cur_bench and cur_board and stage
                                        and not stage.endswith("-4") and not stage.startswith("1-")
                                        and (objectives.round!=stage or objectives.reads<2)
                                        and not preparation(canon_now) and safe() and buy_guard()):
                                    try:
                                        reader = augment_reader.match_engine(stage,args.device,safe,
                                                     min(stop_at,last_hud+12,time.monotonic()+5.))
                                        choice = objectives.select(stage,canon_now,
                                            lambda tile:reader(tile,short_side=260,field="解鎖羈絆"),tracker)
                                        if not choice or not safe():
                                            break
                                        label,cy = choice
                                        tiles=objectives.inspect(label,cy,current,
                                            lambda x,y:user32.SetCursorPos(*screen(x,y)),safe,preparation)
                                        verify_id=os.environ.get("VERIFY_ID","")
                                        if not tiles:
                                            print(f"[解鎖數值] {stage} {label} 未定位上鎖詳情，保留前次進度 原因={objectives.inspect_status}")
                                        for n,(left,right) in enumerate(tiles):
                                            if not safe():
                                                break
                                            if re.fullmatch(r"[0-9]{8}-[0-9]{6}",verify_id):
                                                for idx,tile in enumerate((left,right)):
                                                    cv2.imwrite(str(BASE_DIR/"reports"/verify_id/
                                                        f"{stage}-trait-{objectives.reads}-{n}-{idx}.png"),tile)
                                            def portrait_ocr(tile):
                                                return reader(tile,short_side=384,field="解鎖詳情")
                                            first_read = read_portrait(left,portrait_ocr,label,diagnostic=True)
                                            second_read = (read_portrait(right,portrait_ocr,label,diagnostic=True)
                                                           if first_read[0] and safe() else ({}, [], "not_read"))
                                            confirmed, status = (confirm_portraits(tracker,cur_lv or live_bridge.last_level,
                                                                                    stage,first_read,second_read)
                                                                 if safe() else ({}, "interrupted"))
                                            print(f"[解鎖數值] {stage} {label} 兩幀進度={confirmed or '未知'} "
                                                  f"原因={status} 雙幀={first_read[0]}/{second_read[0]} "
                                                  f"來源=上鎖面板 提示={first_read[1]}")
                                    except MatchFrameExpired:
                                        print(f"[解鎖數值] {stage} 提示讀取逾時，保留前次進度")
                                break
                            if seconds is not None and seconds <= 3 and live_decision.act_code != "WAIT":
                                burst_consumed = True
                                print(f"[備戰倒數] {stage} 商店只剩{seconds}秒，取消 {live_decision.act_code} 並重讀")
                                break
                            if burst_expired(burst_idx, time.monotonic() - last_hud, time.monotonic() - loop_started):
                                burst_consumed = True
                                print(f"[經濟診斷] {stage} 推演後超出連發時間，本拍不送出")
                                break

                            # A. 備戰席賣牌，滿席也須確認原格棋名。
                            if live_decision.sell_target is not None:
                                sx, sy, sname, sreason = live_decision.sell_target
                                if not safe() or not preparation(current()):
                                    print(f"[經濟執行] {stage} SELL 未送出 重認前控制或備戰結束")
                                    break
                                v_name = inspect_slot(sx, sy, verify_only=True)
                                if not safe() or not preparation(current()):
                                    print(f"[經濟執行] {stage} SELL 未送出 重認後控制或備戰結束")
                                    break
                                veto = board_plan.sale_veto(sx, sname, v_name)
                                if veto:
                                    bslot_err = bench_slot(sx)
                                    used.append("SELL_MISS")
                                    live_bridge.sell_failed_slots.add(bslot_err)
                                    print(f"[賣出] {sname} 本格身分重認為 {v_name!r}，略過本格（{veto}，{sreason}）")
                                    if used.count("SELL_MISS") < 2:
                                        continue
                                    break
                                time.sleep(.08)
                                if not safe() or match_stage(cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR), ocr_engine) != stage:
                                    print(f"[經濟執行] {stage} SELL 未送出 回合或控制已變")
                                    break
                                before_sale = current() if safe() else None
                                live_bench_bars = roster(before_sale)[1] if before_sale is not None else []
                                live_bar = sale_bar(before_sale, sx, sy) if before_sale is not None else None
                                if live_bar is None or observed_bench_slots(live_bench_bars) is None or not safe():
                                    print(f"[經濟執行] {stage} SELL 未送出 原格血條或控制未確認")
                                    break
                                tx_s, ty_s = live_bar[0], live_bar[1] + 48
                                user32.SetCursorPos(*screen(tx_s, ty_s))
                                time.sleep(.15)
                                cursor = wintypes.POINT()
                                before_bench_len = len(live_bench_bars)
                                last_sale = current() if safe() else None
                                sale_seconds = short_countdown(last_sale,stage) if last_sale is not None else None
                                if sale_seconds is not None and sale_seconds <= 2:
                                    print(f"[備戰倒數] {stage} 賣出前僅剩{sale_seconds}秒，取消出售 {sname}")
                                    break
                                if blocked_orb and (last_sale is None or not orb_space.still_blocked(
                                        last_sale, roster(last_sale)[1], orbs)):
                                    print(f"[晶球騰位] {stage} 原球或滿席未確認，取消賣出")
                                    break
                                actual = (cursor.x,cursor.y) if user32.GetCursorPos(ctypes.byref(cursor)) else None
                                expected_cursor = screen(tx_s, ty_s)
                                last_bar = sale_bar(last_sale, sx, sy) if last_sale is not None else None
                                before_slots = observed_bench_slots(live_bench_bars)
                                last_slots = observed_bench_slots(roster(last_sale)[1]) if last_sale is not None else None
                                controlled = safe()
                                if (actual == expected_cursor and last_bar is not None and before_slots is not None
                                        and last_slots == before_slots and controlled):
                                    used.append("SELL")
                                    sent = tap_key("e")
                                    print(f"[經濟執行] {stage} SELL {'已按鍵' if sent else '按鍵失敗'} {sname} 候補血條={before_bench_len}")
                                    freed = confirm_bench_sale(board_plan, live_bench_bars, tx_s, current, safe, used, sent=sent)
                                    print(f"[經濟執行] {stage} SELL 空位確認={freed} 預期剩餘={before_bench_len-1}")
                                    print(f"[賣出][指揮官] {sname} 空位確認={freed} 原因={sreason}")
                                    if not freed:
                                        live_bridge.sell_failed_slots.add(bench_slot(tx_s))
                                        if (sent and cur_lv and len(player_bars) == cur_lv + 1
                                                and len(live_bench_bars) == 9 and stage.endswith("-5")
                                                and carousel_refill(stage, cur_lv, gold,
                                                    getattr(live_bridge.catalog.get(sname), "cost", None),
                                                    last_sale, capture_shop, buy_guard, economy_engine("賣出回補"),
                                                    plan=board_plan)):
                                            # Only release the sale veto. The bench is still full.
                                            used.remove("SELL_UNCONFIRMED")
                                            live_bridge.confirmed_sale(sname)
                                            shop_turns.pending = shop_turns.refill_review = True
                                            print(f"[經濟執行] {stage} 選秀超員回補 仍滿席，排除原格後重讀")
                                        break
                                    if safe():
                                        from tft_recycle import RecycleTrial
                                        refreshed = current()
                                        changes = board_plan.returned_slots(before_sale, refreshed)
                                        if changes:
                                            board_plan.recovery = RecycleTrial.from_sale(
                                                board_plan, inspect_slot.panel, before_sale, refreshed
                                            )
                                        print(f"[賣出] 裝備欄新增候選格={changes}")
                                        if (not blocked_orb and before_slots == set(range(9)) and orbs
                                                and not board_plan.recovery and not board_plan.pending_pair
                                                and (not recycle or recycle.state in ("search","stop","done"))
                                                and can_collect_loot(before_sale, stage, home, board_plan)
                                                and can_collect_loot(refreshed, stage, home, board_plan)):
                                            blocked_orb = orb_space.sale_candidate(before_sale, refreshed, orbs, orb_ignore)
                                    live_bridge.confirmed_sale(sname)
                                    burst_actions_done += 1
                                    review = getattr(live_decision, "review_shop_for", None)
                                    if blocked_orb:
                                        orb_space.released(shop_turns, review_shop_for=review)
                                        next_step = "覆核原球" + (f"，再重估換買 {review}" if review else "")
                                        print(f"[晶球騰位] {stage} 已確認空位，停止商店連發，下一幀先{next_step}")
                                        break
                                    if review:
                                        shop_turns.review_purchase(review)
                                        break
                                    if (live_bridge.think_engine.power_search and not board_plan.recovery
                                            and shop_turns.review_balance(stage,gold)):
                                        shop_turns.pending = True
                                        print(f"[後期經濟] {stage} 賣出已確認，下一幀重算可買棋與升等")
                                        break
                                    continue
                                else:
                                    print(f"[經濟執行] {stage} SELL 未送出 棋名={sname} 游標={actual}/{expected_cursor} "
                                          f"原格={live_bar}→{last_bar} 格位={before_slots}→{last_slots} 控制={controlled}")
                                break

                            # B. WAIT 或單場測試模式：交回外層迴圈
                            b_code = live_decision.act_code
                            if not trial and shop_turns.before_refresh(live_decision, blocked=(
                                    blocked_orb or orb_space.retry or board_plan.pending_pair or board_plan.recovery
                                    or not cur_bench or not cur_board or stage == resumed_stage
                                    or seconds is not None and seconds <= 3)):
                                burst_consumed = True
                                print(f"[後期補強] {stage} 暫緩{b_code}，先覆核候補換人，再重讀商店")
                                break
                            if b_code == "WAIT" or bool(trial):
                                break

                            # C. 經濟連發執行（F_LEVEL / D_REROLL / SHOP_1..5）
                            burst_buy_checked = b_code.startswith("SHOP_")
                            burst_level_checked = b_code == "F_LEVEL"
                            # Never replay a rejected burst action in the outer executor.
                            burst_consumed = True
                            if not buy_guard():
                                print(f"[經濟執行] {stage} {b_code} 未送出 前景、視窗或期限改變")
                                break
                            if burst_buy_checked:
                                if not confirm_purchase(cur_raw, b_code):
                                    print(f"[略過] {stage} {b_code} 未通過送出檢查 (stable=False, dt={time.monotonic()-last_hud:.1f}s, fg={tft_window_foreground(mon)})")
                                    break
                            elif not burst_level_checked:
                                recent_b = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                                try:
                                    check = economy_engine(b_code)
                                    valid_b = (match_stage(recent_b, _hud_reader(check, "digit_reader")) == stage
                                               and shop_visible(recent_b, check))
                                except MatchFrameExpired:
                                    break
                                if not valid_b:
                                    print(f"[經濟執行] {stage} {b_code} 連發未送出 回合或商店不符")
                                    break

                            b_id = ACT_IDX[b_code]
                            b_label = ACTIONS[b_id][1]
                            if b_code == "F_LEVEL":
                                if cur_lv is None or cur_lv != live_bridge.last_level or cur_lv < len(player_bars):
                                    print(f"[經濟覆核] {stage} F_LEVEL 等級不明或衝突，取消送出 "
                                          f"讀值={cur_lv} 記憶={live_bridge.last_level} 上場={len(cur_board)}")
                                    break
                                if not confirm_level(cur_raw):
                                    print(f"[略過] {stage} {b_code} 未通過送出檢查 (stable=False, dt={time.monotonic()-last_hud:.1f}s, fg={tft_window_foreground(mon)})")
                                    break
                                lv_now = live_bridge.sync_level(cur_lv, len(player_bars))
                                xp_need_b = live_bridge.catalog.xp_needed(lv_now) if lv_now < 10 else 0
                                rem_xp_b = max(4, xp_need_b - int(getattr(live_bridge, "live_xp", 0)))
                                want_f = (rem_xp_b + 3) // 4
                                res_f = 0 if (gold >= 76 or (live_bridge.think_mode and live_bridge.think_engine.memory.urgency >= 0.70)) else (live_bridge.think_engine.memory.reserve_gold if live_bridge.think_mode else 50)
                                afford_f = max(1, (gold - res_f) // 4)
                                # Follow the evaluated XP spend, including a single pre-level tap.
                                planned_f = live_decision.level_clicks or afford_f
                                # Send verified chunks instead of a ten-key burst.
                                # This avoids flooding the game input queue.
                                n_f = min(want_f, planned_f, gold // 4, MAX_LEVEL_KEYS_PER_BURST)
                                if n_f <= 0:
                                    break
                                print(f"[指揮官][速射x{n_f}] {stage} {live_decision.summary}")
                                emit_flylock(b_code, f"{b_label} x{n_f}", live_decision.neural_24, hp, gold, controlling=True)
                                f_sent = send_level_keys(
                                    cur_raw, stage, n_f, capture_shop, buy_guard,
                                    augment_reader.board_engine(stage, args.device, buy_guard, buy_deadline))
                                if f_sent <= 0:
                                    break
                                ok_b, spent_f, bal_after = confirm_level_result(
                                    cur_raw, f_sent, (cur_lv, seen_xp, seen_need))
                                if ok_b:
                                    live_bridge.on_level_click(spent_f)
                                    used.extend(["F_LEVEL"] * spent_f)
                                    if learner:
                                        learner.commit(b_id)
                                    burst_actions_done += spent_f
                                if not ok_b:
                                    break
                                gold = bal_after
                                if f_sent < n_f or spent_f < f_sent:
                                    print(f"[升等連發] {stage} 部分送出或扣款，結束本輪重讀盤面")
                                    break
                                if live_bridge.think_engine.power_search and spent_f >= want_f:
                                    shop_turns.after_level = True
                                    print(f"[戰力推演] {stage} 升等經驗已確認，先重讀上場空位與候補")
                                    break
                                if (live_bridge.think_engine.power_search and not blocked_orb
                                        and shop_turns.continue_xp(stage, min(want_f,planned_f), spent_f)):
                                    print(f"[後期經濟] {stage} 經驗已確認 {spent_f} 次，餘額={gold} 下一幀重算升等、刷新與合星")
                                    break
                                continue
                            print(f"[指揮官][連發#{burst_idx + 1}] {stage} {live_decision.summary}")
                            emit_flylock(b_code, b_label, live_decision.neural_24, hp, gold, controlling=True)
                            sent_b = execute_action(
                                b_code, dets, mon_left, mon_top, scr_w, scr_h,
                                guard=buy_guard,
                            )
                            if not sent_b:
                                print(f"[輸入] {stage} {b_code} 連發送出未完成，等待重新辨識")
                                break
                            used.append(b_code)
                            if learner:
                                learner.commit(b_id)
                            burst_actions_done += 1
                            print(f"[單場] {stage} 執行={b_code} HP={hp} 金幣={gold} 商店={shop_names} 本回合={used}")
                            if b_code == "D_REROLL":
                                if not confirm_reroll(recent_b):
                                    break
                                if live_bridge.think_engine.power_search and not blocked_orb:
                                    shop_turns.pending = True
                                    print(f"[後期經濟] {stage} 刷新已確認，下一幀先檢查新商店能否合星")
                                    break
                                continue
                            if burst_buy_checked:
                                if not confirm_purchase_result(cur_raw, b_code, .16):
                                    break
                                if orb_space.retry is not None:
                                    break
                                if live_bridge.think_engine.power_search and (
                                        has_open_now or getattr(live_decision,"review_board",False)):
                                    if (not has_open_now and not blocked_orb and not board_plan.pending_pair
                                            and not shop_turns.urgent(stage,hp,gold)
                                            and shop_turns.review_balance(stage,gold)):
                                        shop_turns.pending = True
                                    else:
                                        shop_turns.after_purchase = True
                                    print(f"[戰力推演] {stage} 買入已確認，重讀人口、合星與換人機會")
                                    break
                                continue
                            time.sleep(.16)
                            if stopped.is_set() or interrupted.is_set() or client_bounds(hwnd) != region:
                                break
                            after_b = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                            if match_stage(after_b, ocr_engine) != stage or not shop_visible(after_b, ocr_engine):
                                break
                            _, _, bal_after = parse_shop_and_hud(after_b, ocr_engine, None, None)
                            ok_b = bal_after is not None and gold is not None and bal_after < gold
                            print(f"[驗證] {b_code} 畫面符合={ok_b} 金幣={gold}→{bal_after} 候補={board_plan.capacity}")
                            if not ok_b:
                                break

                        # 覆核攔截或送出結果不明，都不能在外層沿用同一筆買牌或升等決策。
                        if burst_consumed or burst_actions_done > 0:
                            continue
                elif shop_open:
                    savings = bank_reserve(stage,gold,hp,streak)
                    filter_shop_slots_for_match(valid, coach, shop_names, gold, savings, board_plan)
                    if board_plan.blocked:
                        valid[ACT_IDX["D_REROLL"]]=0
                    if (stage!=resumed_stage and board_plan.capacity>=9 and not any(valid[:5]) and "SELL" not in used and safe()
                            and (not recycle or recycle.state in ("stop","done","search"))):
                        sale_frame = canonical(frame)
                        blocked_orb = orb_space.still_blocked(sale_frame, roster(sale_frame)[1], orbs)
                        budget = max(0,(gold or 0)-savings)
                        sale = board_plan.replaceable(canonical(frame),shop_names,budget,blocked_orb)
                        if sale and sale==board_plan.replaceable(current(),shop_names,budget,blocked_orb) and safe():
                            x,y,name = sale
                            verified_name = inspect_slot(x, y, verify_only=True)
                            if not safe():
                                continue
                            veto = board_plan.sale_veto(x, name, verified_name)
                            if veto:
                                used.append("SELL")
                                print(f"[賣出] {veto}，取消 x={x} 預期={name!r} 實讀={verified_name!r}")
                                continue
                            time.sleep(.15)
                            if not safe() or match_stage(current(),ocr_engine)!=stage or not safe():
                                continue
                            user32.SetCursorPos(*screen(x,y))
                            time.sleep(.16)
                            cursor = wintypes.POINT()
                            user32.GetCursorPos(ctypes.byref(cursor))
                            before_sale = current() if safe() else None
                            if (before_sale is not None and (cursor.x,cursor.y)==screen(x,y)
                                    and observed_bench_slots(roster(before_sale)[1]) == set(range(9))
                                    and (not blocked_orb or orb_space.still_blocked(before_sale, roster(before_sale)[1], orbs))
                                    and sale==board_plan.replaceable(before_sale,shop_names,budget,blocked_orb) and safe()):
                                used.append("SELL")
                                sent = tap_key("e")
                                freed = confirm_bench_sale(board_plan, roster(before_sale)[1], x, current, safe, used, sent=sent)
                                print(f"[賣出] {name} 空位確認={freed} 原因={'晶球' if blocked_orb else '目標牌'}")
                                if freed:
                                    if safe():
                                        from tft_recycle import RecycleTrial
                                        refreshed=current()
                                        changes = board_plan.returned_slots(before_sale,refreshed)
                                        if changes:
                                            board_plan.recovery=RecycleTrial.from_sale(board_plan,inspect_slot.panel,before_sale,refreshed)
                                        print(f"[賣出] 裝備欄新增候選格={changes}")
                                    if blocked_orb:
                                        orb_space.released(shop_turns)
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
            if valid[ACT_IDX["AUGMENT"]] > 0.5 and dets["augment_card"] and not testing:
                act_code = "AUGMENT"
                act_id = ACT_IDX[act_code]
                act_label = ACTIONS[act_id][1]
                neural_24 = pulse(True)
            elif live_decision is not None and not testing:
                act_code = "WAIT" if live_decision.act_code == "SELL" else live_decision.act_code
                act_id = ACT_IDX[act_code]
                act_label = ACTIONS[act_id][1]
                neural_24 = live_decision.neural_24
                if act_code != "WAIT":
                    print(f"[指揮官] {stage} {live_decision.summary}")
            else:
                act_id, neural_24 = fly.forward(pn, valid, coach, eps=0.12 if acting else 0.08, record=acting)
                act_code, act_label = ACTIONS[act_id]
            if (testing or playing) and stage and act_code != "WAIT" and hwnd == (args.test_match or args.play_match) and client_bounds(hwnd) == region:
                if playing and act_code.startswith("SHOP_"):
                    stable = shop_open and confirm_purchase(frame, act_code)
                elif playing and act_code == "F_LEVEL":
                    stable = confirm_level(frame)
                else:
                    # 其他動作沿用原本的回合、金幣、商店覆核。
                    recent = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                    stable = all(cv2.absdiff(frame[y1:y2, x1:x2], recent[y1:y2, x1:x2]).mean() < 2.0
                                 for x1, y1, x2, y2 in (
                                     (int(.398*scr_w), 0, int(.46*scr_w), int(.034*scr_h)),
                                     (int(.49*scr_w), int(.81*scr_h), int(.52*scr_w), int(.85*scr_h)),
                                     (int(.25*scr_w), int(.965*scr_h), int(.76*scr_w), scr_h),
                                     (int(.15*scr_w), int(.86*scr_h), int(.206*scr_w), int(.92*scr_h))))
                    if not stable and playing and shop_open and act_code == "D_REROLL":
                        try:
                            check = economy_engine(act_code)
                            stable = match_stage(recent, check) == stage and shop_visible(recent, check)
                        except MatchFrameExpired:
                            continue
                    if playing and act_code=="AUGMENT":
                        stable = not shop_open and confirm_augment()
                if stable and time.monotonic() < (min(stop_at, last_hud+25) if playing else deadline) and tft_window_foreground(mon) == "tft":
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
                    emit_flylock(act_code, act_label, neural_24, hp, gold, controlling=True)
                    if interrupted.is_set():
                        continue
                    if client_bounds(hwnd) != region or stopped.is_set():
                        if not session:
                            playing = False
                        trial.clear()
                        continue
                    sent = execute_action(act_code, dets, mon_left, mon_top, scr_w, scr_h,
                                          guard=augment_safe if playing and act_code == "AUGMENT" else
                                          buy_guard if playing and (act_code.startswith("SHOP_") or act_code in ("F_LEVEL", "D_REROLL")) else
                                          lambda: client_bounds(hwnd)==region and not interrupted.is_set() and not stopped.is_set())
                    if not sent:
                        print(f"[輸入] {stage} {act_code} 未完成，等待重新辨識")
                        if blackbox is not None:
                            blackbox.note_action_outcome(ok=False, reason=f"{act_code}_not_sent")
                        time.sleep(.6)
                        continue
                    if playing:
                        used.append(act_code)
                        if blackbox is not None:
                            blackbox.note_action_outcome(ok=True)
                        if learner:
                            learner.commit(act_id)
                        print(f"[單場] {stage} 執行={act_code} HP={hp} 金幣={gold} 商店={shop_names} 本回合={used}")
                        if act_code == "D_REROLL":
                            confirm_reroll(recent)
                            continue
                        if act_code.startswith("SHOP_"):
                            confirm_purchase_result(frame, act_code, .35)
                            continue
                        if act_code == "F_LEVEL":
                            confirm_level_result(frame, 1)
                            continue
                        time.sleep(.35)
                        if not stopped.is_set() and not interrupted.is_set() and client_bounds(hwnd)==region:
                            after = cv2.cvtColor(np.array(sct.grab(region)),cv2.COLOR_BGRA2BGR)
                            after_stage = match_stage(after,ocr_engine)
                            if act_code == "AUGMENT" and after_stage != stage:
                                print(f"[海克斯] 選擇後回合未確認 原={stage} 新={after_stage!r} 第{aug_idx+1}格")
                            if after_stage == stage:
                                if act_code=="AUGMENT":
                                    recovered = shop_visible(after,ocr_engine)
                                    print(f"[海克斯] 選擇後商店恢復={recovered}")
                                    if recovered and live_bridge is not None and 0 <= aug_idx < len(labels):
                                        confirmed = live_bridge.confirm_augment(labels[aug_idx])
                                        if confirmed and labels[aug_idx] == "獨自升等":
                                            board_plan.solo_start = stage
                                            if stage == "2-1":
                                                print("[人口覆核] 獨自升等已確認，至 2-6 限一人，保留真實等級")
                                        if confirmed and labels[aug_idx] == "皮納塔":
                                            board_plan.pinata = True
                                        if labels[aug_idx] == "黃金巨龍":
                                            board_plan.golden_dragon = True
                                elif shop_visible(after,ocr_engine):
                                    _,_,balance = parse_shop_and_hud(after,ocr_engine,None,None)
                                    ok = balance is not None and gold is not None and balance<gold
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
                elif playing:
                    print(f"[略過] {stage} {act_code} 未通過送出檢查 (stable={stable}, dt={time.monotonic()-last_hud:.1f}s, fg={tft_window_foreground(mon)})")
                    if blackbox is not None:
                        blackbox.note_action_outcome(ok=False, reason=f"{act_code}_skipped")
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

            # 8. 推送真實神經放電與動作給 FLYLOCK 儀表板（戰鬥與等待幀以 2~3 Hz 背景反事實推演驅動 全層神經元）
            if playing:
                act_code, act_label = "WAIT", f"{stage} 思考推演" if (live_bridge is not None and live_bridge.think_mode) else f"{stage} 等待"
            if act_code == "WAIT" and live_bridge is not None and live_bridge.think_mode:
                neural_24, _ = live_bridge.deliberate_background(gold=gold, hp=hp, stage=stage or (previous_stage or ""))
            emit_flylock(act_code, act_label, neural_24, hp, gold, controlling=acting or playing)

            det_summary = " ".join(f"{k}:{len(v)}" for k, v in dets.items() if len(v) > 0) or "無物件"
            mode_tag = "LIVE" if control_enabled or playing else "觀察"
            q_tag = "+續排" if auto_queue_enabled else ""
            route_tag = (
                f"路線:{live_bridge.format_routes()}"
                if (live_bridge is not None and live_bridge.think_mode)
                else f"鎖陣:{meta_guard.active_comp_name}"
            )
            print(
                f"[{mode_tag}{q_tag}][G{pop.gen} F#{pop.current_idx + 1}] "
                f"動作:{act_label:<9} | 金幣:{str(gold) if gold is not None else '?'} | {route_tag} | YOLO:{det_summary}"
                + (f" | 時間={time.strftime('%H:%M:%S')} 單輪={time.time()-t0:.2f}s" if session else ""),
                flush=bool(session),
            )
            if blackbox is not None and stage and (playing or acting):
                idle_items_cnt = 0
                try:
                    if board_plan is not None and frame is not None:
                        idle_items_cnt = len(list(board_plan.items(frame)))
                except Exception:
                    idle_items_cnt = 0
                blackbox.observe(
                    frame=frame,
                    stage=stage,
                    hp=hp,
                    gold=gold,
                    shop_names=list(shop_names or ()),
                    dets=dets,
                    act_code=act_code,
                    act_label=act_label,
                    decision_summary=(live_decision.summary if live_decision is not None else ""),
                    idle_items_count=idle_items_cnt,
                    used=used,
                )

            step_count += 1
            if step_count % 30 == 0 and dirty and acting:
                pop.save_all()

            dt = time.time() - t0
            time.sleep(max(0.03, (.11 if playing else 1.25) - dt))

        if learner and learner.active:
            if getattr(learner, "pending_rank", None):
                print(f"[結算待確認] 安全退出前僅讀到一次名次={learner.pending_rank}，未完成雙讀，未結算")
            learner.abort()
        if dirty or (learner and learner.dirty):
            pop.save_all()
            print("[演化] 已儲存族群權重")


if __name__ == "__main__":
    main()
