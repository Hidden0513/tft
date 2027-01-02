import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tft_runtime import resolve_device
import cv2
import mss
import numpy as np
import psutil
from tft_auto_queue import select_monitor

try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
BEST_PT = BASE_DIR / "runs" / "tft_yolo" / "weights" / "best.pt"
HOST, PORT = "0.0.0.0", 8765


def measured_activity(model, device, layers, checkpoint=None):
    """原始層輸出中非零的比例，包含負值，計算時不使用顯示亮度。"""
    regions = []
    if hasattr(layers[0], "detach"):
        import torch
        counts = torch.stack([x.detach().count_nonzero() for x in layers]).tolist()
        sizes = [x.numel() for x in layers]
    else:
        counts = [int(np.count_nonzero(x)) for x in layers]
        sizes = [int(np.size(x)) for x in layers]
    for active,total in zip(counts,sizes):
        regions.append({"active":active, "total":total})
    return {"model":model, "device":str(device), "checkpoint":checkpoint,
            "regions":regions, "active":sum(counts), "total":sum(sizes),
            "sample":str(time.monotonic_ns())}


class ReadoutMonitor:
    """在實際推論時旁聽顯示用的三層原始值，不重跑網路或修改權重。"""
    def __init__(self, *, ppo=None, commander=None, checkpoint=None):
        self.measurement = None
        if ppo is not None:
            # Observe the forward pass that supplies activity_ui, before its
            # minimum-brightness clamp. Training and lookahead batches are excluded.
            original = ppo.activity

            def observe_ppo(obs):
                raw = original(obs)
                if raw.ndim==2 and raw.size(0)==1:
                    layers = raw[0].split(ppo.widths)
                    self.measurement = measured_activity("PPO",raw.device,layers,checkpoint)
                return raw
            ppo.activity = observe_ppo
        elif commander is not None:
            pool = commander._readout_96

            def observe_commander(sens,kc,dec):
                self.measurement = measured_activity("CommanderFly","cpu",(sens,kc,dec),checkpoint)
                return pool(sens,kc,dec)
            commander._readout_96 = observe_commander

ACTIONS = [
    ("SHOP_1", "SHOP 1"), ("SHOP_2", "SHOP 2"), ("SHOP_3", "SHOP 3"),
    ("SHOP_4", "SHOP 4"), ("SHOP_5", "SHOP 5"),
    ("D_REROLL", "D REROLL"), ("F_LEVEL", "F LEVEL"), ("LOOT_ORB", "LOOT ORB"),
    ("AUGMENT", "AUGMENT"), ("CAROUSEL", "CAROUSEL"),
    ("POSITION", "POSITION"), ("SCOUT", "SCOUT"), ("BENCH", "BENCH"),
    ("SELL", "SELL"), ("WAIT", "IDLE"),
]

CLASS_COLORS = {
    "loot_orb": (0, 215, 255),
    "orb_candidate": (255, 216, 28),
    "my_unit": (120, 255, 120),
    "enemy_unit": (80, 90, 255),
    "carousel_unit": (255, 190, 60),
    "item_component": (255, 120, 220),
    "augment_card": (255, 230, 80),
}

state_lock = threading.Lock()
last_view = 0.
# OCR and board verification can take several seconds on a cold path.
# Keep the dashboard connected during that work instead of showing a false wait.
AGENT_STALE_SECONDS = 15.0


def panel_idle():
    # 捷徑啟動的本機面板會跨場保留。沒有瀏覽器或代理時，不持續擷取桌面與跑預覽。
    return (HOST == "127.0.0.1" and time.monotonic() - last_view > 15
            and time.time() - LIVE_STATE["last_agent_push"] >= AGENT_STALE_SECONDS)


start_time = time.time()
latest_jpeg = None
latest_frame_seq = 0

LIVE_STATE = {
    "t": 0.0,
    "mode": "DEMO",
    "action": "WAIT",
    "action_label": "IDLE",
    "hp": 100,
    "gold": 10,
    "gen": 1,
    "fly_id": 1,
    "controlling": False,
    "lobby_buttons": {},
    "yolo_loaded": False,
    "detections": {},
    "boxes": [],
    "capture_region": None,
    "neural": [0.15] * 96,
    "activity": None,
    "received_seq": 0,
    "last_agent_push": 0.0,
    "manual_until": 0.0,
    "frame_seq": 0,
    "last_frame_ts": 0.0,
    "burst_level": 0.0,
    "last_burst_ts": 0.0,
    "burst_seq": 0,
    "think": {
        "autonomous": False,
        "top_routes": [],
        "urgency": 0.08,
        "reserve_gold": 50,
        "pivots": 0,
        "reason": "待命推演中",
        "deliberating": False,
    },
}


def resolve_capture_region(agent_region, virtual_mon, fallback_mon):
    """將主程式回報或自動偵測到的 TFT 客戶區安全裁切至虛擬螢幕範圍內，無效時退回主螢幕。"""
    if not isinstance(agent_region, dict):
        return fallback_mon
    try:
        left = int(agent_region["left"])
        top = int(agent_region["top"])
        width = int(agent_region["width"])
        height = int(agent_region["height"])
    except (KeyError, TypeError, ValueError):
        return fallback_mon
    if width < 64 or height < 64:
        return fallback_mon
    v_left = int(virtual_mon["left"])
    v_top = int(virtual_mon["top"])
    v_right = v_left + int(virtual_mon["width"])
    v_bottom = v_top + int(virtual_mon["height"])
    x1 = max(v_left, left)
    y1 = max(v_top, top)
    x2 = min(v_right, left + width)
    y2 = min(v_bottom, top + height)
    if x2 - x1 < 64 or y2 - y1 < 64:
        return fallback_mon
    return {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}


def find_tft_window():
    """依遊戲程序確認目標，視窗標題可能有尾端空白。多個客戶端時不猜。"""
    user32 = ctypes.windll.user32
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(hwnd, title, len(title))
            if title.value.strip().casefold() == "tft":
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                try:
                    if psutil.Process(pid.value).name().casefold() == "tftclient-win64-shipping.exe":
                        windows.append(hwnd)
                except psutil.Error:
                    pass
        return True

    user32.EnumWindows(visit, 0)
    return windows[0] if len(windows) == 1 else None


def find_tft_client_region():
    """獨立預覽模式時嘗試自動對齊獨立版 TFT 視窗客戶區。"""
    try:
        user32 = ctypes.windll.user32
        hwnd = find_tft_window()
        if not hwnd or user32.IsIconic(hwnd):
            return None
        rect = wintypes.RECT()
        origin = wintypes.POINT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)) or not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        if rect.right < 64 or rect.bottom < 64:
            return None
        return {"left": int(origin.x), "top": int(origin.y), "width": int(rect.right), "height": int(rect.bottom)}
    except Exception:
        return None


class RankedSession:
    """控制本機自主積分程序。儀表板重開後仍能接回由桌面捷徑啟動的連戰。"""
    def __init__(self, device="cuda"):
        self.lock = threading.Lock()
        self.device = device
        self.child = self.hwnd = self.pending_stop = None
        self.started = 0
        self.error = ""
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenEventW.restype = self.kernel.CreateEventW.restype = wintypes.HANDLE
        self.kernel.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
        self.kernel.CreateEventW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)

    def _launch(self, hwnd):
        script = BASE_DIR / "pc_tft_fly_v3_yolo.py"
        cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(script),
               "--normal-session", str(hwnd), "--ranked", "--device", self.device,
               "--brain", "ppo", "--autonomous"]
        log = BASE_DIR / time.strftime("pc_tft_fly_v3_yolo.%Y%m%d-%H%M%S.log")
        with log.open("ab") as output:
            self.child = subprocess.Popen(cmd, cwd=BASE_DIR, stdin=subprocess.DEVNULL,
                                          stdout=output, stderr=subprocess.STDOUT,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
        self.hwnd, self.started, self.error = hwnd, time.time(), ""
        user32 = ctypes.windll.user32
        if user32.IsIconic(hwnd):
            user32.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)

    def update(self, action=None):
        with self.lock:
            if self.child is not None:
                code = self.child.poll()
                if code is not None:
                    if self.pending_stop:
                        self.kernel.CloseHandle(wintypes.HANDLE(self.pending_stop))
                        self.pending_stop = None
                    self.child = self.hwnd = None
                    if code:
                        self.error = f"連戰程序已退出（代碼 {code}），請檢查 TFT 視窗與啟動紀錄"
            hwnd = self.hwnd or find_tft_window()
            name = f"Local\\TFTFlyRankedStop_{hwnd}"
            # 一般查詢只短暫開啟事件，避免代理退出後被誤認為仍在執行。
            access = 0x00100000 | (0x0002 if action == "stop" else 0)
            event = self.kernel.OpenEventW(access, False, name) if hwnd else None
            if hwnd and not event and ctypes.get_last_error() != 2:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if self.child is None and not event:
                    if action != "start":
                        return ("error", self.error) if self.error else ("idle", "等待啟動")
                    if not hwnd:
                        self.error = "請先開啟一個 TFT 遊戲視窗，再按啟動"
                        return "error", self.error
                    try:
                        self._launch(hwnd)
                    except OSError as exc:
                        self.error = f"無法啟動連戰（系統錯誤 {exc.errno}），請確認程式及紀錄目錄權限"
                        return "error", self.error
                    return "starting", "正在載入自主積分模式"
                if action == "stop":
                    if not event:
                        # 程序尚在匯入模組，保留停止要求直到它結束。
                        self.pending_stop = self.kernel.CreateEventW(None, True, True, name)
                        if not self.pending_stop:
                            raise ctypes.WinError(ctypes.get_last_error())
                    if not self.kernel.SetEvent(wintypes.HANDLE(event or self.pending_stop)):
                        raise ctypes.WinError(ctypes.get_last_error())
                if self.pending_stop or (event and self.kernel.WaitForSingleObject(wintypes.HANDLE(event), 0) == 0):
                    return "stopping", "正在停止操作並儲存進度"
                with state_lock:
                    last = LIVE_STATE["last_agent_push"]
                    label = LIVE_STATE["action_label"]
                if not event or last < self.started:
                    return "starting", "等待連戰程序回報"
                if time.time() - last > AGENT_STALE_SECONDS:
                    return "waiting", "程序仍在，等待最新狀態"
                if ctypes.windll.user32.GetForegroundWindow() != hwnd:
                    return "paused", "請切回 TFT 視窗以繼續"
                return "running", str(label)[:60]
            finally:
                if event:
                    self.kernel.CloseHandle(wintypes.HANDLE(event))


class FullAutoSession:
    """控制本機全自動實戰循環 (auto_orchestrator.py --mode relay --live-ranked)。"""
    PHASE_LABELS = {
        "LIVE_RANKED": "實戰中",
        "RELAY_ORDER": "反重力分析中",
        "EDITING": "反重力分析中",
        "CODEX_EDITING": "Codex 改碼中",
        "OFFLINE_BASELINE": "離線驗收中",
        "OFFLINE_FAST_VERIFY": "離線驗收中",
        "OFFLINE_FULL_VERIFY": "離線驗收中",
        "OFFLINE_VERIFY": "離線驗收中",
        "IDLE": "待命",
    }

    def __init__(self, base_dir: Path | None = None):
        self.lock = threading.Lock()
        self.base_dir = Path(base_dir) if base_dir is not None else BASE_DIR
        self.phase_lock = self.base_dir / "reports" / "auto_exp" / "phase.lock"
        self.session_env = self.base_dir / "reports" / "auto_exp" / "session.env"
        self.child = None
        self.error = ""

    def _build_env(self):
        env = os.environ.copy()
        if (not env.get("ANTIGRAVITY_LS_ADDRESS") or not env.get("ANTIGRAVITY_CSRF_TOKEN")) and self.session_env.is_file():
            try:
                for raw in self.session_env.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k and k not in env:
                        env[k] = v
            except OSError:
                pass
        return env

    def _read_phase(self):
        if not self.phase_lock.is_file():
            return None, None
        try:
            text = self.phase_lock.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None, None
        m_pid = re.search(r"PID=(\d+)", text)
        m_phase = re.search(r"PHASE=([A-Z0-9_]+)", text)
        pid = int(m_pid.group(1)) if m_pid else None
        phase = m_phase.group(1) if m_phase else None
        return pid, phase

    def _pid_alive(self, pid):
        if not pid or pid <= 0:
            return False
        try:
            return psutil.pid_exists(int(pid))
        except Exception:
            return False

    def _external_orchestrator_pids(self):
        pids = []
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmd = " ".join(proc.info.get("cmdline") or [])
                if "python" in name and "auto_orchestrator.py" in cmd and proc.info["pid"] != os.getpid():
                    pids.append(proc.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.Error):
                continue
        return pids

    def _stop_live_agents(self):
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmd = " ".join(proc.info.get("cmdline") or [])
                if proc.info["pid"] == os.getpid():
                    continue
                if ("python" in name and ("auto_orchestrator.py" in cmd or "pc_tft_fly_v3_yolo.py" in cmd)) or (
                    "powershell" in name and "Start-Ranked.ps1" in cmd
                ):
                    proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.Error):
                continue

    def _launch_cmd(self):
        return [
            sys.executable, "-u", str(self.base_dir / "scripts" / "auto_orchestrator.py"),
            "--mode", "relay", "--live-ranked", "--live-games", "1",
            "--brain-batch", "5", "--max-rounds", "99", "--sleep-sec", "15",
        ]

    def is_running(self):
        with self.lock:
            if self.child is not None and self.child.poll() is None:
                return True
            pid, _ = self._read_phase()
            if pid and self._pid_alive(pid):
                return True
            return bool(self._external_orchestrator_pids())

    def update(self, action=None, *, ranked_active=False):
        with self.lock:
            if self.child is not None:
                code = self.child.poll()
                if code is not None:
                    self.child = None
                    if code not in (0, -15, 1):
                        self.error = f"全自動循環已退出（代碼 {code}）"

            lock_pid, lock_phase = self._read_phase()
            ext_pids = self._external_orchestrator_pids()
            active_pid = None
            if self.child is not None and self.child.poll() is None:
                active_pid = self.child.pid
            elif lock_pid and self._pid_alive(lock_pid):
                active_pid = lock_pid
            elif ext_pids:
                active_pid = ext_pids[0]

            if action == "start":
                if active_pid is not None:
                    stage = self.PHASE_LABELS.get(lock_phase or "", "執行中")
                    return {"phase": "running", "stage_label": stage, "detail": f"PID {active_pid} 運行中", "running": True, "pid": active_pid}
                if ranked_active:
                    return {"phase": "error", "stage_label": "已鎖定", "detail": "手動連戰進行中，請先停止連戰", "running": False, "pid": None}
                try:
                    self.child = subprocess.Popen(
                        self._launch_cmd(),
                        cwd=str(self.base_dir),
                        env=self._build_env(),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    self.error = ""
                    active_pid = self.child.pid
                    return {"phase": "starting", "stage_label": "離線驗收中", "detail": f"已啟動 PID {active_pid}", "running": True, "pid": active_pid}
                except OSError as exc:
                    self.error = f"無法啟動全自動循環（系統錯誤 {exc.errno}）"
                    return {"phase": "error", "stage_label": "異常", "detail": self.error, "running": False, "pid": None}

            if action == "stop":
                if self.child is not None and self.child.poll() is None:
                    try:
                        self.child.terminate()
                    except OSError:
                        pass
                self._stop_live_agents()
                self.child = None
                self.error = ""
                return {"phase": "idle", "stage_label": "待命", "detail": "已送出停止，總控與果蠅進程清理中", "running": False, "pid": None}

            if active_pid is not None:
                stage = self.PHASE_LABELS.get(lock_phase or "", "執行中")
                detail = f"PID {active_pid} · {lock_phase or 'RUNNING'}"
                return {"phase": "running", "stage_label": stage, "detail": detail, "running": True, "pid": active_pid}
            if self.error:
                return {"phase": "error", "stage_label": "異常", "detail": self.error, "running": False, "pid": None}
            return {"phase": "idle", "stage_label": "待命", "detail": "點擊啟動全自動實戰循環", "running": False, "pid": None}


def scale_norm_boxes(norm_boxes, out_w=1280, out_h=720):
    """將歸一化 [0..1] 偵測框轉換為目標顯示尺寸像素座標。"""
    scaled = []
    for box in norm_boxes or ():
        try:
            x1, y1, x2, y2, name, conf = box
            px1 = max(0, min(out_w - 1, int(float(x1) * out_w)))
            py1 = max(0, min(out_h - 1, int(float(y1) * out_h)))
            px2 = max(0, min(out_w - 1, int(float(x2) * out_w)))
            py2 = max(0, min(out_h - 1, int(float(y2) * out_h)))
            scaled.append((px1, py1, px2, py2, str(name), float(conf)))
        except (TypeError, ValueError):
            continue
    return scaled


def extra_orb_boxes(detector, frame, agent_boxes):
    """Passive UI scan only. Never sends movements or changes the agent's safety checks."""
    result = []
    for x, y, similarity in detector.find(frame):
        if similarity < .62:
            continue
        cx, cy = round(x * 1280), round(y * 720)
        if any(name == "loot_orb" and x1 - 6 <= cx <= x2 + 6 and y1 - 6 <= cy <= y2 + 6
               for x1, y1, x2, y2, name, _ in agent_boxes):
            continue
        result.append((cx-24, cy-24, cx+24, cy+24, "orb_candidate", similarity))
    return result


def capture_and_yolo_loop(image_path=None, device="cuda:0", load_yolo=True):
    global latest_jpeg, latest_frame_seq
    model = None
    yolo_loaded = False

    if not load_yolo:
        print("[FLYLOCK] 被動顯示模式（--no-yolo）：不載入本地 YOLO，直接採用主程式同步偵測框與視窗範圍（節省顯存）")
    elif BEST_PT.exists():
        try:
            from ultralytics import YOLO
            model = YOLO(str(BEST_PT))
            yolo_loaded = True
            print(f"[FLYLOCK] 已載入 YOLO 模型: {BEST_PT.name} (裝置: {device})")
        except Exception as e:
            print(f"[FLYLOCK] 載入 YOLO 失敗，改以純畫面模式執行: {e}")
    else:
        print(f"[FLYLOCK] 尚未找到 {BEST_PT}，先以即時畫面模式啟動（練完 best.pt 重開即可自動接上）")

    with state_lock:
        LIVE_STATE["yolo_loaded"] = yolo_loaded

    cached_boxes = []
    orb_detector = None
    if (BASE_DIR / "orb_model.npz").exists():
        from tft_orbs import OrbDetector
        orb_detector = OrbDetector()
    next_orbs, orb_boxes = 0., []
    last_infer = 0.0

    still_frame = cv2.imread(str(image_path)) if image_path else None
    if image_path and still_frame is None:
        print(f"[FLYLOCK] 無法開啟截圖：{image_path}")
        return
    sct = None
    mon = None
    virtual_mon = None
    preview_region = None
    next_window_check = 0.
    err_count = 0
    try:
        while True:
            t0 = time.time()
            try:
                if panel_idle():
                    with state_lock:
                        latest_jpeg = None
                    time.sleep(.3)
                    continue
                with state_lock:
                    live_active = (t0 - LIVE_STATE["last_agent_push"]) < AGENT_STALE_SECONDS
                    agent_region = LIVE_STATE["capture_region"] if live_active else None
                    agent_boxes = list(LIVE_STATE["boxes"]) if live_active else None
                    scan_orbs = (live_active and LIVE_STATE["controlling"]
                                 and LIVE_STATE.get("hp") is not None
                                 and "選秀" not in LIVE_STATE.get("action_label", ""))
                    if not live_active and model is None:
                        LIVE_STATE["yolo_loaded"] = False

                if still_frame is None:
                    if sct is None:
                        sct = mss.MSS()
                        mon = select_monitor(sct)
                        virtual_mon = sct.monitors[0]
                    if not agent_region and t0 >= next_window_check:
                        preview_region = find_tft_client_region()
                        next_window_check = t0 + .5
                    target_region = resolve_capture_region(
                        agent_region or preview_region,
                        virtual_mon,
                        mon,
                    )
                    try:
                        raw = np.array(sct.grab(target_region))
                    except Exception:
                        raw = np.array(sct.grab(mon))
                    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                else:
                    frame = still_frame

                if frame is None or frame.size == 0 or frame.shape[0] < 16 or frame.shape[1] < 16:
                    time.sleep(0.1)
                    continue
                disp = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

                if live_active:
                    cached_boxes = scale_norm_boxes(agent_boxes, 1280, 720)
                elif model is not None and (t0 - last_infer) >= 0.2:
                    last_infer = t0
                    try:
                        model_frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_AREA)
                        res = model.predict(model_frame, imgsz=640, conf=0.32, device=device, verbose=False)[0]
                        boxes_now = []
                        counts = {}
                        for b in res.boxes:
                            cls_id = int(b.cls[0])
                            name = res.names[cls_id]
                            conf = float(b.conf[0])
                            sx1, sy1, sx2, sy2 = b.xyxy[0].tolist()
                            x1, y1, x2, y2 = int(sx1 * 1280 / 512), int(sy1 * 720 / 512), int(sx2 * 1280 / 512), int(sy2 * 720 / 512)
                            boxes_now.append((x1, y1, x2, y2, name, conf))
                            counts[name] = counts.get(name, 0) + 1
                        cached_boxes = boxes_now
                        with state_lock:
                            LIVE_STATE["yolo_loaded"] = True
                            LIVE_STATE["detections"] = counts
                    except Exception:
                        pass
                elif model is None:
                    cached_boxes = []

                if not scan_orbs or orb_detector is None:
                    orb_boxes, next_orbs = [], 0.
                elif t0 >= next_orbs:
                    orb_boxes = extra_orb_boxes(orb_detector, disp, cached_boxes)
                    next_orbs = t0 + .25
                for (x1, y1, x2, y2, name, conf) in cached_boxes + orb_boxes:
                    color = CLASS_COLORS.get(name, (45, 212, 191))
                    cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                    tag = f"{name} {conf:.2f}"
                    cv2.rectangle(disp, (x1, max(0, y1 - 20)), (x1 + len(tag) * 9 + 8, y1), color, -1)
                    cv2.putText(disp, tag, (x1 + 4, max(14, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 12, 16), 1, cv2.LINE_AA)

                # During a live match the game process and the agent share the same
                # CPU.  The agent already supplies detection boxes, so the dashboard
                # only needs a light preview and must not compete with OCR/input.
                jpeg_quality = 60 if live_active else 72
                ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if ok:
                    with state_lock:
                        latest_jpeg = buf.tobytes()
                        latest_frame_seq += 1
                        LIVE_STATE["orb_candidates"] = len(orb_boxes)
                        LIVE_STATE["frame_seq"] = latest_frame_seq
                        LIVE_STATE["last_frame_ts"] = round(time.time(), 2)
                err_count = 0
            except Exception as e:
                err_count += 1
                if err_count in (1, 5, 20):
                    print(f"[FLYLOCK] 截圖異常（第 {err_count} 次），自動重建擷取器：{e}")
                if sct is not None:
                    try:
                        sct.close()
                    except Exception:
                        pass
                    sct = None
                time.sleep(0.25)
                continue

            dt = time.time() - t0
            # A five FPS preview is sufficient while the agent is controlling the
            # game and avoids capture/encode contention.  Keep the smoother preview
            # for observation mode where no live OCR is running.
            target_interval = 0.20 if live_active else 0.066
            time.sleep(max(0.01, target_interval - dt))
    finally:
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass


def _map_ppo_action_to_ui(a: int) -> tuple[str, str]:
    if a == 0:
        return "WAIT", "IDLE"
    if a == 1:
        return "D_REROLL", "D REROLL"
    if a == 2:
        return "F_LEVEL", "F LEVEL"
    if 3 <= a < 8:
        s = a - 3 + 1
        return f"SHOP_{s}", f"SHOP {s}"
    if 8 <= a < 27:
        return "SELL", "SELL"
    if 27 <= a < 36:
        return "BENCH", "BENCH"
    return "POSITION", "POSITION"


def demo_brain_loop(*, passive=False):
    demo_keys = [a for a in ACTIONS if a[0] != "WAIT"]
    next_switch = time.time() + 1.4
    burst_until = 0.0
    ppo_demo = None
    ppo_mtime = 0.0
    ppo_file = BASE_DIR / "ppo_best.pt"

    while True:
        if panel_idle():
            time.sleep(.3)
            continue
        now = time.time()
        # 若 ppo_best.pt 存在或更新，DEMO 模式直接由真實 PPOBrain.activity_ui() 驅動點雲
        if (not passive and now - LIVE_STATE.get("last_agent_push", 0.0) >= AGENT_STALE_SECONDS
                and ppo_file.exists()):
            try:
                mt = ppo_file.stat().st_mtime
                if ppo_demo is None or mt != ppo_mtime:
                    import torch
                    from tft_ppo_brain import load_brain
                    from tft_ppo_env import Shared, TFTEnv
                    from tft_think_engine import ThinkEngine

                    sh = Shared()
                    br = load_brain(ppo_file, device="cpu")
                    if br.obs_dim == sh.obs_dim:
                        preview_meter = ReadoutMonitor(ppo=br,checkpoint=ppo_file.name)
                        te = ThinkEngine(sh.catalog, ppo_brain=br, ppo_shared=sh, device="cpu")
                        ppo_demo = (br, sh, TFTEnv(sh, seed=random.randint(1, 99999)), te)
                        ppo_mtime = mt
            except Exception:
                ppo_demo = None

        with state_lock:
            LIVE_STATE["t"] = round(now - start_time, 2)
            live_active = (now - LIVE_STATE["last_agent_push"]) < AGENT_STALE_SECONDS
            manual_active = now < LIVE_STATE["manual_until"]

            if not live_active:
                LIVE_STATE["controlling"] = False
                if manual_active or ppo_demo is None or LIVE_STATE["mode"]!="PPO PREVIEW":
                    LIVE_STATE["activity"] = None
            if live_active:
                LIVE_STATE["mode"] = "LIVE AGENT"
                dt_b = max(0.0, now - float(LIVE_STATE.get("last_burst_ts", 0.0)))
                think_now = LIVE_STATE.get("think") or {}
                has_full_activity = len(LIVE_STATE.get("neural") or ()) >= 1024
                floor_b = 0.72 if (think_now.get("deliberating") or has_full_activity) else 0.18
                LIVE_STATE["burst_level"] = round(max(floor_b, math.exp(-dt_b * 1.35)), 3)
            elif manual_active:
                LIVE_STATE["mode"] = "MANUAL TEST"
                dt_b = max(0.0, now - float(LIVE_STATE.get("last_burst_ts", 0.0)))
                LIVE_STATE["burst_level"] = round(max(0.0, math.exp(-dt_b * 1.45)), 3)
            elif passive:
                # The persistent ranked dashboard must not simulate a second game between pushes.
                LIVE_STATE.update(mode="待命", action="WAIT", action_label="等待實戰資料",
                                  burst_level=0., neural=[0.] * 96, activity=None)
            else:
                LIVE_STATE["mode"] = "PPO PREVIEW" if ppo_demo is not None else "DEMO PREVIEW"
                if ppo_demo is not None:
                    import torch

                    br, sh, env_d, te_d = ppo_demo
                    if now >= next_switch:
                        if env_d.done:
                            env_d.reset(random.randint(1, 99999))
                            te_d.reset_match()
                        st_d = env_d.to_game_state()
                        te_d.update_comp_routes(st_d)
                        te_d.compute_budget_reserve(st_d)
                        o_t = torch.as_tensor(env_d.obs()[None])
                        m_t = torch.as_tensor(env_d.mask()[None])
                        with torch.no_grad():
                            logits, _ = br(o_t, m_t)
                            act_idx = int(logits[0].argmax(-1).item())
                            activity_vec = br.activity_ui(o_t)
                        act_code, act_lbl = _map_ppo_action_to_ui(act_idx)
                        env_d.step(act_idx)
                        LIVE_STATE["hp"] = env_d.hp
                        LIVE_STATE["gold"] = env_d.gold
                        LIVE_STATE["action"] = act_code
                        LIVE_STATE["action_label"] = act_lbl
                        if act_code != "WAIT":
                            LIVE_STATE["neural"] = activity_vec
                            te_d.memory.last_reason = f"推演決策執行 {act_lbl} (Lv{env_d.level}, 餘{env_d.gold}金)"
                            LIVE_STATE["think"] = te_d.build_ui_summary(deliberating=False)
                            LIVE_STATE["burst_level"] = 1.0
                            LIVE_STATE["last_burst_ts"] = now
                            LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                            burst_until = now + 0.95
                        else:
                            bg_vec, bg_sum = te_d.background_deliberate(st_d, force=True)
                            LIVE_STATE["neural"] = bg_vec
                            LIVE_STATE["think"] = bg_sum
                            LIVE_STATE["burst_level"] = 0.76
                            LIVE_STATE["last_burst_ts"] = now
                            LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                            burst_until = now + 0.75
                        LIVE_STATE["activity"] = preview_meter.measurement
                        next_switch = now + (0.45 if act_code != "WAIT" else 0.40)
                    firing = now < burst_until
                    dt_b = max(0.0, now - float(LIVE_STATE.get("last_burst_ts", 0.0)))
                    LIVE_STATE["burst_level"] = round(max(0.0, math.exp(-dt_b * 1.8)), 3) if firing else 0.0
                else:
                    if now >= next_switch:
                        if LIVE_STATE["action"] == "WAIT":
                            act, lbl = random.choice(demo_keys)
                            LIVE_STATE["action"] = act
                            LIVE_STATE["action_label"] = lbl
                            LIVE_STATE["burst_level"] = 1.0
                            LIVE_STATE["last_burst_ts"] = now
                            LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                            burst_until = now + 1.15
                            next_switch = now + random.uniform(1.6, 2.5)
                        else:
                            LIVE_STATE["action"] = "WAIT"
                            LIVE_STATE["action_label"] = "IDLE"
                            next_switch = now + random.uniform(1.3, 2.0)

                    firing = now < burst_until
                    dt_b = max(0.0, now - float(LIVE_STATE.get("last_burst_ts", 0.0)))
                    LIVE_STATE["burst_level"] = round(max(0.0, math.exp(-dt_b * 1.8)), 3) if firing else 0.0
                    if firing:
                        base = [
                            round(random.uniform(0.62, 1.0), 3) if random.random() < 0.52 else round(random.uniform(0.02, 0.14), 3)
                            for _ in range(96)
                        ]
                    else:
                        base = [
                            round(random.uniform(0.02, 0.12), 3) if random.random() < 0.90 else round(random.uniform(0.22, 0.36), 3)
                            for _ in range(96)
                        ]
                    LIVE_STATE["neural"] = base
        time.sleep(0.10)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TFT-FLYLOCK // Neural Connectome Visualizer</title>
<style>
  :root {
    --bg: #05070a;
    --panel: #0a0e13;
    --border: #18222e;
    --text: #dce6f2;
    --muted: #66788e;
    --cyan: #2dd4bf;
    --amber: #f59e0b;
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: "Consolas", "JetBrains Mono", "Microsoft JhengHei", monospace;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    height: 46px;
    padding: 0 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #080b10;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 { font-size: 16px; letter-spacing: 2px; color: var(--cyan); font-weight: 700; }
  .brand span { font-size: 11px; color: var(--muted); letter-spacing: 1px; }
  .header-right { display: flex; align-items: center; gap: 14px; font-size: 12px; }
  .pill {
    padding: 3px 8px;
    border: 1px solid var(--border);
    border-radius: 3px;
    font-size: 11px;
    color: var(--cyan);
    background: rgba(45, 212, 191, 0.08);
  }
  .pill.warn { color: var(--amber); border-color: rgba(245, 158, 11, 0.45); background: rgba(245, 158, 11, 0.1); }
  .ranked-controls {
    display: flex; align-items: center; gap: 10px; flex: none;
    background: #0b1119; padding: 9px 18px; border-bottom: 1px solid var(--border);
    font: 13px "Microsoft JhengHei", sans-serif;
  }
  .ranked-controls button {
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
    border: 1px solid currentColor; border-radius: 5px; padding: 7px 14px;
    font: inherit; font-weight: bold; cursor: pointer; white-space: nowrap;
    color: #fda4af; background: #29141c;
  }
  .ranked-controls button:first-child { background: var(--cyan); color: #062524; border-color: var(--cyan); }
  .ranked-controls button:hover:enabled { filter: brightness(1.15); }
  .ranked-controls button:focus-visible { outline: 2px solid white; outline-offset: 2px; }
  .ranked-controls button:disabled { opacity: .42; cursor: default; }
  .ranked-controls svg { width: 12px; height: 12px; fill: currentColor; }
  #ranked-state { display: flex; align-items: center; gap: 10px; min-width: 0; margin-left: 10px; }
  #ranked-state strong { color: #b5c6d9; display: flex; align-items: center; gap: 8px; white-space: nowrap; }
  #ranked-state strong::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
  #ranked-state[data-phase="running"] strong { color: var(--cyan); }
  #ranked-state:is([data-phase="starting"],[data-phase="stopping"],[data-phase="paused"],[data-phase="waiting"]) strong { color: #fbbf24; }
  #ranked-state:is([data-phase="error"],[data-phase="offline"]) strong { color: #fda4af; }
  #ranked-detail { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #a1b3ca; }
  @media (max-width: 1060px) { .brand span { display: none; } }
  @media (max-width: 720px) {
    .header-right > :not(#badge-mode) { display: none; }
    .ranked-controls { flex-wrap: wrap; padding: 8px 12px; gap: 8px; }
    #ranked-state { width: 100%; margin: 0; }
  }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.52fr 1fr;
    gap: 10px;
    padding: 10px 14px;
    min-height: 0;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    position: relative;
  }
  .panel-head {
    height: 30px;
    padding: 0 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    letter-spacing: 1px;
    color: var(--muted);
    flex-shrink: 0;
  }
  .panel-head strong { color: var(--cyan); font-weight: 600; }
  .feed-wrap {
    flex: 1;
    background: #030507;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .feed-wrap img { width: 100%; height: 100%; object-fit: contain; }
  .yolo-overlay {
    position: absolute;
    left: 12px;
    top: 10px;
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    pointer-events: none;
  }
  .det-tag {
    background: rgba(5, 8, 12, 0.84);
    border: 1px solid var(--border);
    padding: 3px 7px;
    font-size: 11px;
    color: var(--text);
  }
  .right-col {
    display: grid;
    grid-template-rows: 1.18fr auto 0.92fr;
    gap: 8px;
    min-height: 0;
  }
  .canvas-box { flex: 1; position: relative; min-height: 0; overflow: hidden; background: radial-gradient(circle at 46% 50%, #0b121c 0%, #05070b 75%); }
  .canvas-box canvas.webgl { display: block; width: 100%; height: 100%; }
  .cns-hud-top {
    position: absolute;
    left: 10px;
    right: 10px;
    top: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    z-index: 2;
  }
  .state-chip {
    padding: 2px 8px;
    font-size: 10px;
    letter-spacing: 1px;
    border-radius: 2px;
    border: 1px solid #263344;
    color: #7c8ea4;
    background: rgba(8, 12, 18, 0.8);
    transition: all 0.12s ease;
  }
  .state-chip.firing {
    color: #071017;
    background: #fbbf24;
    border-color: #fde68a;
    font-weight: 700;
    box-shadow: 0 0 14px rgba(251, 191, 36, 0.65);
  }
  .state-chip.thinking {
    color: #041318;
    background: #2dd4bf;
    border-color: #99f6e4;
    font-weight: 700;
    box-shadow: 0 0 12px rgba(45, 212, 191, 0.55);
  }
  .think-body {
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 11px;
  }
  .route-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .route-row {
    display: grid;
    grid-template-columns: 1fr 78px 40px;
    align-items: center;
    gap: 8px;
  }
  .route-name {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: var(--text);
  }
  .route-tier {
    display: inline-block;
    min-width: 16px;
    text-align: center;
    padding: 0 4px;
    margin-right: 5px;
    border-radius: 2px;
    font-weight: 700;
    font-size: 10px;
    background: rgba(45, 212, 191, 0.16);
    color: var(--cyan);
    border: 1px solid rgba(45, 212, 191, 0.4);
  }
  .route-bar-bg {
    height: 6px;
    background: #111923;
    border: 1px solid #1c2836;
    border-radius: 2px;
    overflow: hidden;
  }
  .route-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #2dd4bf, #38bdf8);
    transition: width 0.2s ease;
  }
  .route-pct {
    text-align: right;
    color: var(--cyan);
    font-size: 10px;
  }
  .urg-row {
    display: grid;
    grid-template-columns: 62px 1fr 42px;
    align-items: center;
    gap: 8px;
    margin-top: 2px;
  }
  .urg-label { color: var(--muted); font-size: 10px; letter-spacing: 1px; }
  .urg-bar-bg {
    height: 7px;
    background: #111923;
    border: 1px solid #1c2836;
    border-radius: 2px;
    overflow: hidden;
  }
  .urg-bar-fill {
    height: 100%;
    width: 8%;
    background: var(--cyan);
    transition: width 0.2s ease, background 0.2s ease;
  }
  .think-reason {
    padding: 4px 7px;
    background: #070a0f;
    border-left: 2px solid var(--cyan);
    color: #b8c9dc;
    font-size: 10.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .region-counts {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    padding: 8px 12px; gap: 14px; border-top: 1px solid var(--border);
    font-size: 12px; font-variant-numeric: tabular-nums;
  }
  .region-counts span { display: grid; gap: 3px; }
  .region-counts b { font-size: 13px; }
  .region-counts small { color: #adbed1; }
  .region-counts span::after {
    content: ""; height: 3px; background: linear-gradient(to right, currentColor var(--fill,0%), #243244 0);
  }
  #model-name { color: #d7eafa; font-size: 13px; letter-spacing: .1px; }
  #spike-rate { font-size: 13px; font-weight: bold; letter-spacing: 0; color: var(--cyan); }
  #model-file { color: #b3c6d8; font-size: 11px; }
  .rc-sens { color: #2dd4bf; }
  .rc-kc { color: #fbbf24; }
  .rc-dec { color: #60a5fa; }
  .cns-hud-bottom {
    position: absolute;
    left: 10px;
    right: 10px;
    bottom: 6px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 10px;
    pointer-events: none;
    z-index: 2;
  }
  .scope-box {
    width: 170px;
    height: 36px;
    border: 1px solid #182330;
    background: rgba(4, 7, 11, 0.82);
  }
  .cns-legend {
    font-size: 10px;
    color: var(--muted);
    text-align: right;
    line-height: 1.45;
  }
  .key-grid {
    padding: 8px 10px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
    background: #070a0e;
    flex-shrink: 0;
  }
  .key-btn {
    background: #0f151e;
    border: 1px solid #1e2a38;
    color: #8093aa;
    font-family: inherit;
    font-size: 10px;
    padding: 6px 4px;
    text-align: center;
    cursor: pointer;
    transition: all 0.08s ease;
    border-radius: 2px;
  }
  .key-btn:hover { border-color: var(--cyan); color: var(--text); }
  .key-btn.active {
    background: var(--blue);
    border-color: #7dd3fc;
    color: #061018;
    font-weight: 700;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.55);
  }
  footer {
    height: 36px;
    padding: 0 18px;
    border-top: 1px solid var(--border);
    background: #080b10;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  footer strong { color: var(--text); }
  .active-input { color: var(--amber); font-weight: 700; letter-spacing: 1px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>TFT-FLYLOCK</h1>
    <span>MODEL MONITOR &middot; 模型與神經元活動</span>
  </div>
  <div class="header-right">
    <span id="badge-mode" class="pill warn">DEMO PREVIEW</span>
    <span id="badge-yolo" class="pill">YOLO: CHECKING</span>
    <span id="badge-gen">等待模型</span>
    <span id="clock" style="color: var(--cyan);">t = 0.00 s</span>
  </div>
</header>

<section class="ranked-controls" aria-label="自主積分連戰控制">
  <button type="button" id="ranked-start" disabled>
    <svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 0L12 6 2 12Z"/></svg>啟動自主積分連戰
  </button>
  <button type="button" id="ranked-stop" disabled>
    <svg viewBox="0 0 12 12" aria-hidden="true"><rect x="1" y="1" width="10" height="10" rx="1"/></svg>停止連戰
  </button>
  <div id="ranked-state" role="status" aria-live="polite">
    <strong id="ranked-phase">連線中</strong><span id="ranked-detail"></span>
  </div>
  <button type="button" id="full-auto-toggle" disabled style="margin-left:auto;background:#1e293b;color:#fbbf24;border:1px solid #fbbf24;">
    啟動全自動實戰循環
  </button>
  <div id="full-auto-state" role="status" aria-live="polite" style="font-size:12px;color:#cbd5e1;display:flex;align-items:center;gap:6px;">
    <strong id="full-auto-stage" style="color:#fbbf24;">待命</strong><span id="full-auto-detail" style="color:#94a3b8;"></span>
  </div>
</section>
<script>
(() => {
  const start = document.getElementById('ranked-start'), stop = document.getElementById('ranked-stop');
  const state = document.getElementById('ranked-state'), phase = document.getElementById('ranked-phase');
  const detail = document.getElementById('ranked-detail');
  const autoBtn = document.getElementById('full-auto-toggle');
  const autoStage = document.getElementById('full-auto-stage');
  const autoDetail = document.getElementById('full-auto-detail');
  const labels = {idle:'待命', starting:'啟動中', running:'執行中', paused:'已暫停',
                  stopping:'停止中', error:'連戰異常', offline:'未連線', waiting:'等待回報'};
  let sequence = 0, sending = false, reading = false, fullAutoActive = false;
  function show(status, message, control, autoActive = false) {
    fullAutoActive = !!autoActive;
    state.dataset.phase = status;
    phase.textContent = labels[status] || '狀態未知';
    detail.textContent = detail.title = message;
    start.disabled = !control || fullAutoActive || !['idle','error'].includes(status);
    stop.disabled = !control || !['starting','running','paused','waiting'].includes(status);
  }
  function showAuto(res) {
    const running = !!res.running;
    fullAutoActive = running;
    autoStage.textContent = res.stage_label || (running ? '執行中' : '待命');
    autoStage.style.color = running ? '#34d399' : (res.phase === 'error' ? '#f87171' : '#fbbf24');
    autoDetail.textContent = autoDetail.title = res.detail || '';
    autoBtn.disabled = !res.control;
    autoBtn.textContent = running ? '停止全自動實戰循環' : '啟動全自動實戰循環';
    autoBtn.style.background = running ? '#7f1d1d' : '#1e293b';
    autoBtn.style.borderColor = running ? '#f87171' : '#fbbf24';
    autoBtn.style.color = running ? '#fecaca' : '#fbbf24';
    if (running) start.disabled = true;
  }
  async function refreshAuto(action = '') {
    try {
      const response = await fetch('/api/full_auto' + (action ? '/' + action : ''), {
        method: action ? 'POST' : 'GET', cache: 'no-store',
        headers: {'X-Flylock-Control': '1'}
      });
      if (!response.ok) return;
      const res = await response.json();
      showAuto(res);
      if (action) refresh();
    } catch {}
  }
  async function refresh(action = '') {
    // 讀取較慢時不可讓下一次輪詢把尚未回來的結果作廢。手動操作仍可優先。
    if (sending || (!action && reading)) return;
    if (!action) reading = true;
    const id = ++sequence;
    if (action) {
      sending = true;
      show(action === 'start' ? 'starting' : 'stopping', '正在送出要求', false, fullAutoActive);
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4000);
    try {
      const response = await fetch('/api/ranked' + (action ? '/' + action : ''), {
        method: action ? 'POST' : 'GET', cache: 'no-store', signal: controller.signal,
        headers: {'X-Flylock-Control': '1'}
      });
      if (!response.ok) throw new Error();
      const result = await response.json();
      if (id === sequence) show(result.phase, result.detail, result.control, result.full_auto_active);
    } catch {
      if (id === sequence) show('offline', '正在重新連線，恢復後會自動更新狀態', false, fullAutoActive);
    } finally {
      clearTimeout(timer);
      if (action) sending = false;
      else reading = false;
    }
  }
  start.onclick = () => refresh('start');
  stop.onclick = () => refresh('stop');
  autoBtn.onclick = () => refreshAuto(fullAutoActive ? 'stop' : 'start');
  refresh();
  refreshAuto();
  setInterval(() => refresh(), 1200);
  setInterval(() => refreshAuto(), 1500);
  window.addEventListener('online', () => { refresh(); refreshAuto(); });
  window.addEventListener('pageshow', event => { if (event.persisted) { refresh(); refreshAuto(); } });
})();
</script>

<main>
  <section class="panel">
    <div class="panel-head">
      <span><strong>TFT-FLYLOCK</strong> / LIVE MATCH FEED</span>
      <span id="stats-bar">HP 100 &middot; GOLD 10</span>
    </div>
    <div class="feed-wrap">
      <img id="live-feed" src="/stream" alt="Live TFT Feed" />
      <div id="yolo-tags" class="yolo-overlay"></div>
    </div>
  </section>

  <div class="right-col">
    <section class="panel">
      <div class="panel-head">
        <span id="model-name">等待推論</span>
        <span id="spike-rate" title="本次推論中三層神經元非零輸出的比例">使用率 —</span>
      </div>
      <div class="canvas-box" id="brain-wrap">
        <div class="cns-hud-top">
          <span id="brain-state-chip" class="state-chip">STANDBY</span>
          <span id="model-file"></span>
        </div>
        <div class="cns-hud-bottom">
          <canvas id="spike-scope" class="scope-box" width="170" height="36"></canvas>
          <div class="cns-legend">
            <div>每次推論的非零輸出比例</div>
            <div>3D 光點為活動示意</div>
          </div>
        </div>
      </div>
      <div class="region-counts">
        <span class="rc-sens" id="rc-sens"><b>感知 —</b><small>—</small></span>
        <span class="rc-kc" id="rc-kc"><b>隱藏 —</b><small>—</small></span>
        <span class="rc-dec" id="rc-dec"><b>決策 —</b><small>—</small></span>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <span><strong>THINK</strong> / DYNAMIC TOP-3 &amp; LOOKAHEAD</span>
        <span id="think-budget" style="color: var(--amber);">保50金息 &middot; 轉陣 0</span>
      </div>
      <div class="think-body">
        <div id="think-routes" class="route-list">
          <div class="route-name" style="color: var(--muted);">等待對局盤面輸入，多線動態觀察中...</div>
        </div>
        <div class="urg-row">
          <span class="urg-label">URGENCY</span>
          <div class="urg-bar-bg"><div id="urg-fill" class="urg-bar-fill"></div></div>
          <span id="urg-pct" class="route-pct">8%</span>
        </div>
        <div id="think-reason" class="think-reason">待命推演中</div>
        <div id="unlock-status" style="color: var(--amber)" hidden></div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <span><strong>FLY</strong> / KEYBOARD INPUT</span>
        <span>CLICK KEY TO FIRE BRAIN</span>
      </div>
      <div class="canvas-box" id="fly-wrap"></div>
      <div class="key-grid" id="key-grid"></div>
    </section>
  </div>
</main>

<footer>
  <div>STATUS: <strong id="footer-status">Synchronised TFT Vision &amp; Neural Connectome</strong></div>
  <div>INPUT: <span id="footer-input" class="active-input">IDLE</span></div>
</footer>

<script>
const ACTIONS = [
  ["SHOP_1", "SHOP 1"], ["SHOP_2", "SHOP 2"], ["SHOP_3", "SHOP 3"], ["SHOP_4", "SHOP 4"], ["SHOP_5", "SHOP 5"],
  ["D_REROLL", "D REROLL"], ["F_LEVEL", "F LEVEL"], ["LOOT_ORB", "LOOT ORB"], ["AUGMENT", "AUGMENT"], ["CAROUSEL", "CAROUSEL"],
  ["POSITION", "POSITION"], ["SCOUT", "SCOUT"], ["BENCH", "BENCH"], ["SELL", "SELL"], ["WAIT", "IDLE"]
];

let currentState = { action: "WAIT", action_label: "IDLE", neural: Array(96).fill(0.05), burst_level: 0.0, burst_seq: 0 };
let lastSeenBurstSeq = -1;
let localWaveAge = 9.9;

// 底部按鍵列（點任何鍵可直接測試高反差腦波傳導）
const keyGrid = document.getElementById("key-grid");
const keyBtnMap = {};
ACTIONS.forEach(([id, label]) => {
  const btn = document.createElement("button");
  btn.className = "key-btn";
  btn.textContent = label;
  btn.onclick = () => {
    fetch("/api/test_action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: id, action_label: label })
    });
  };
  keyGrid.appendChild(btn);
  keyBtnMap[id] = btn;
});

// 2D 放電波形示波器
const scopeCanvas = document.getElementById("spike-scope");
const scopeCtx = scopeCanvas.getContext("2d");
const scopeHistory = [];

function drawScope(pct01, isFiring) {
  scopeHistory.push(pct01);
  if (scopeHistory.length > 85) scopeHistory.shift();
  const w = scopeCanvas.width, h = scopeCanvas.height;
  scopeCtx.clearRect(0, 0, w, h);
  scopeCtx.strokeStyle = "rgba(38, 54, 74, 0.5)";
  scopeCtx.lineWidth = 1;
  scopeCtx.beginPath();
  scopeCtx.moveTo(0, h * 0.5);
  scopeCtx.lineTo(w, h * 0.5);
  scopeCtx.stroke();

  scopeCtx.strokeStyle = isFiring ? "#fbbf24" : "#2dd4bf";
  scopeCtx.lineWidth = 1.6;
  scopeCtx.beginPath();
  for (let i = 0; i < scopeHistory.length; i++) {
    const x = (85 - scopeHistory.length + i) * w / 84;
    const y = h - 3 - Math.min(1, Math.max(0, scopeHistory[i])) * (h - 6);
    if (i === 0) scopeCtx.moveTo(x, y);
    else scopeCtx.lineTo(x, y);
  }
  scopeCtx.stroke();
}

// 畫面串流自動重連
const liveFeedImg = document.getElementById("live-feed");
let lastReconnectAt = 0, streamErrorCount = 0, fallbackTimer = null, reconnectTimer = null;
function stopFallbackPolling() { if (fallbackTimer) { clearInterval(fallbackTimer); fallbackTimer = null; } }
function startFallbackPolling() {
  if (fallbackTimer) return;
  fallbackTimer = setInterval(() => { if (!document.hidden && liveFeedImg.complete) liveFeedImg.src = `/api/frame?t=${Date.now()}`; }, 500);
}
function reconnectStream(force = false) {
  if (!liveFeedImg) return;
  const now = Date.now();
  if (!force && now - lastReconnectAt < 1500) return;
  lastReconnectAt = now;
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  stopFallbackPolling();
  liveFeedImg.src = `/stream?t=${now}`;
}
if (liveFeedImg) {
  liveFeedImg.addEventListener("error", () => {
    if (reconnectTimer !== null || fallbackTimer !== null || document.hidden) return;
    streamErrorCount += 1;
    if (streamErrorCount >= 3) {
      startFallbackPolling();
      reconnectTimer = setTimeout(() => { streamErrorCount = 0; reconnectStream(true); }, 6000);
    } else reconnectTimer = setTimeout(() => reconnectStream(true), 800);
  });
  liveFeedImg.addEventListener("load", () => { streamErrorCount = 0; });
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) reconnectStream(true); });
window.addEventListener("focus", () => reconnectStream(false));
window.addEventListener("online", () => reconnectStream(true));
setInterval(() => { if (!document.hidden) reconnectStream(true); }, 180000);

let lastSample = null, scopeSource = null;
function renderMetrics(st) {
  const live = st.mode === "LIVE AGENT", preview = st.mode === "PPO PREVIEW";
  const a = (live || preview) && st.activity;
  const ready = a && a.total > 0 && a.regions?.length === 3;
  const label = (id,text) => document.getElementById(id).textContent = text;
  const percent = x => (100 * x.active / x.total).toFixed(2) + "%";
  const source = ready ? [st.mode,a.model,a.total,a.device,a.checkpoint].join("|") : null;
  if (source !== scopeSource) {
    scopeHistory.length = 0;
    scopeCtx.clearRect(0,0,scopeCanvas.width,scopeCanvas.height);
    scopeSource = source;
    lastSample = null;
  }
  const fallback = ready && a.requested === "ppo" && a.model === "CommanderFly";
  label("model-name", ready ? a.model + (a.model === "PPO" ? " " + a.total : "") + " · " + a.device + (fallback ? "（備援）" : "") : "尚無模型讀值");
  label("badge-gen", ready ? a.model + " · " + a.total : "等待推論");
  label("model-file", ready ? (a.checkpoint || "G" + st.gen + " · Fly #" + st.fly_id) : "");
  label("spike-rate", ready ? a.active + "/" + a.total + " · " + percent(a) : "使用率 —");
  const chip = document.getElementById("brain-state-chip");
  chip.textContent = ready ? (preview ? "離線預覽" : a.context || "代理推論") : "無推論資料";
  chip.className = "state-chip" + (ready ? (preview ? " firing" : " thinking") : "");
  ["rc-sens","rc-kc","rc-dec"].forEach((id,i) => {
    const node = document.getElementById(id), r = ready && a.regions[i];
    node.querySelector("b").textContent = ["感知","隱藏","決策"][i] + "  " + (r ? percent(r) : "—");
    node.querySelector("small").textContent = r ? r.active + " / " + r.total : "—";
    node.style.setProperty("--fill", r ? percent(r) : "0%");
  });
  if (ready && a.sample !== lastSample) {
    drawScope(a.active / a.total, preview);
    lastSample = a.sample;
  }
}
// 狀態輪詢
let stateFailures = 0;
async function pollState() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4000);
  try {
    const r = await fetch("/api/state", {cache:"no-store", signal:controller.signal});
    if (!r.ok) throw new Error("state unavailable");
    const st = await r.json();
    if (stateFailures && !document.hidden) reconnectStream(true);
    stateFailures = 0;
    currentState = st;
    if (typeof st.burst_seq === "number" && st.burst_seq !== lastSeenBurstSeq) {
      lastSeenBurstSeq = st.burst_seq;
      localWaveAge = 0.0;
    }

    document.getElementById("clock").textContent = `t = ${Number(st.t).toFixed(2)} s`;
    const modeEl = document.getElementById("badge-mode");
    modeEl.textContent = st.mode;
    modeEl.className = st.mode === "LIVE AGENT" ? "pill" : "pill warn";

    const yoloEl = document.getElementById("badge-yolo");
    yoloEl.textContent = st.yolo_loaded ? "YOLO: ACTIVE" : "YOLO: WAITING best.pt";
    yoloEl.className = st.yolo_loaded ? "pill" : "pill warn";

    renderMetrics(st);
    document.getElementById("stats-bar").textContent = `HP ${st.hp ?? "—"} · GOLD ${st.gold ?? "—"}`;
    document.getElementById("footer-status").textContent = st.mode === "LIVE AGENT" ? (st.controlling ? "AI CONTROL ENABLED" : "OBSERVATION ONLY") : st.mode;
    const buttons = Object.keys(st.lobby_buttons || {});
    if (st.mode === "LIVE AGENT" && buttons.length) {
      document.getElementById("footer-status").textContent += " · 大廳辨識 " + buttons.join("、");
    }
    document.getElementById("footer-input").textContent = st.action_label || "IDLE";

    Object.entries(keyBtnMap).forEach(([k, btn]) => {
      btn.classList.toggle("active", k === st.action);
    });

    const tags = document.getElementById("yolo-tags");
    tags.innerHTML = "";
    const tagsNow = {...(st.detections || {})};
    if (st.orb_candidates) tagsNow["晶球候選（僅偵測）"] = st.orb_candidates;
    Object.entries(tagsNow).forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = "det-tag";
      span.textContent = `${k}: ${v}`;
      tags.appendChild(span);
    });

    const th = st.think || {};
    const urgVal = Math.max(0, Math.min(1, Number(th.urgency ?? 0.08)));
    const urgPct = Math.round(urgVal * 100);
    const resGold = Number(th.reserve_gold ?? 50);
    const pivots = Number(th.pivots ?? 0);
    const budgetEl = document.getElementById("think-budget");
    budgetEl.textContent = `${resGold <= 10 && urgVal >= 0.65 ? "破息鎖血" : "保息底線"} ${resGold}G · 轉陣 ${pivots}`;
    budgetEl.style.color = urgVal >= 0.65 ? "#f87171" : (urgVal >= 0.45 ? "#fbbf24" : "#2dd4bf");

    const urgFill = document.getElementById("urg-fill");
    urgFill.style.width = `${urgPct}%`;
    urgFill.style.background = urgVal >= 0.68 ? "#ef4444" : (urgVal >= 0.45 ? "#f59e0b" : "#2dd4bf");
    const urgPctEl = document.getElementById("urg-pct");
    urgPctEl.textContent = `${urgPct}%`;
    urgPctEl.style.color = urgFill.style.background;

    const reasonEl = document.getElementById("think-reason");
    const unlockEl = document.getElementById("unlock-status");
    const u = th.unlocks;
    unlockEl.hidden = !u?.thresholds;
    if (u?.thresholds) {
      const stats = `解鎖推定 ${u.predicted.length}/${u.thresholds} · 商店複核 ${u.shop_seen_twice.length} · 單步 ${u.single} / 多回合 ${u.multi}`;
      unlockEl.textContent = [stats, ...u.hints, u.augment].filter(Boolean).join(" ｜ ");
    }
    reasonEl.textContent = th.reason || "待命推演中";
    reasonEl.style.borderLeftColor = th.deliberating ? "#2dd4bf" : "#fbbf24";

    const routesWrap = document.getElementById("think-routes");
    routesWrap.innerHTML = "";
    const topRoutes = Array.isArray(th.top_routes) ? th.top_routes : [];
    if (th.autonomous && topRoutes.length === 0) {
      const d = document.createElement("div");
      d.className = "route-name";
      d.style.color = "#38bdf8";
      d.textContent = "PURE AUTONOMOUS // 零攻略純自主即時羈絆組陣";
      routesWrap.appendChild(d);
    } else if (topRoutes.length === 0) {
      const d = document.createElement("div");
      d.className = "route-name";
      d.style.color = "var(--muted)";
      d.textContent = "多線動態觀察進牌與裝備中（不硬鎖單陣）...";
      routesWrap.appendChild(d);
    } else {
      topRoutes.slice(0, 3).forEach((rt) => {
        const row = document.createElement("div");
        row.className = "route-row";
        const nameCol = document.createElement("div");
        nameCol.className = "route-name";
        const tierBadge = document.createElement("span");
        tierBadge.className = "route-tier";
        tierBadge.textContent = rt.tier || "A";
        nameCol.appendChild(tierBadge);
        nameCol.appendChild(document.createTextNode(`${rt.name || ""}${rt.core_2star ? " ★" + rt.core_2star : ""}`));

        const barBg = document.createElement("div");
        barBg.className = "route-bar-bg";
        const barFill = document.createElement("div");
        barFill.className = "route-bar-fill";
        const pVal = Math.max(0, Math.min(100, Number(rt.pct || 0)));
        barFill.style.width = `${pVal}%`;
        barBg.appendChild(barFill);

        const pctCol = document.createElement("div");
        pctCol.className = "route-pct";
        pctCol.textContent = `${pVal.toFixed(0)}%`;

        row.appendChild(nameCol);
        row.appendChild(barBg);
        row.appendChild(pctCol);
        routesWrap.appendChild(row);
      });
    }
  } catch (e) {
    renderMetrics({});
    stateFailures++;
    document.getElementById("badge-mode").textContent = "重新連線中";
    document.getElementById("footer-status").textContent = "等待儀表板回應";
  } finally {
    clearTimeout(timeout);
    setTimeout(pollState, stateFailures ? Math.min(3000, 500 * stateFailures) : 180);
  }
}
pollState();

</script>
<script type="module">
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';

// ========================
// 1. 右上：依模型尺寸繪製神經元 + 320 條 3D 突觸光束
// ========================
const brainWrap = document.getElementById("brain-wrap");
const bScene = new THREE.Scene();
const bCam = new THREE.PerspectiveCamera(42, 2, 0.1, 100);
bCam.position.set(0.25, 0.25, 6.25);
const bRen = new THREE.WebGLRenderer({ antialias: true, alpha: true });
bRen.setPixelRatio(Math.min(window.devicePixelRatio, 2));
bRen.domElement.className = "webgl";
brainWrap.appendChild(bRen.domElement);

const cnsGroup = new THREE.Group();
bScene.add(cnsGroup);

let COUNT = 0, regionKey = "";
let positions, aRegion, aAct, thresh, jitter, pGeo;
const pMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
  vertexShader: `
    attribute float aRegion;
    attribute float aAct;
    varying float vRegion;
    varying float vAct;
    void main() {
      vRegion = aRegion;
      vAct = aAct;
      vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
      float sz = mix(1.3, 4.4, pow(aAct, 1.15));
      gl_PointSize = sz * (6.2 / max(1.6, -mvPosition.z));
      gl_Position = projectionMatrix * mvPosition;
    }
  `,
  fragmentShader: `
    varying float vRegion;
    varying float vAct;
    void main() {
      vec2 c = gl_PointCoord - vec2(0.5);
      float d = length(c);
      if (d > 0.5) discard;
      float core = smoothstep(0.5, 0.04, d);
      vec3 dormant = vec3(0.03, 0.07, 0.14);
      vec3 hot;
      if (vRegion < 0.5) {
        hot = mix(vec3(0.05, 0.90, 0.85), vec3(0.88, 1.0, 1.0), smoothstep(0.55, 1.0, vAct));
      } else if (vRegion < 1.5) {
        hot = mix(vec3(1.0, 0.58, 0.04), vec3(1.0, 0.96, 0.80), smoothstep(0.48, 1.0, vAct));
      } else {
        hot = mix(vec3(0.24, 0.66, 1.0), vec3(0.95, 0.92, 1.0), smoothstep(0.55, 1.0, vAct));
      }
      vec3 col = mix(dormant, hot, pow(vAct, 0.78));
      float alpha = mix(0.045, 0.68, pow(vAct, 1.35)) * core;
      gl_FragColor = vec4(col, alpha);
    }
  `
});
const points = new THREE.Points(new THREE.BufferGeometry(), pMat);
cnsGroup.add(points);

// 320 條 3D 突觸傳導纖維（平時幾乎隱藏，決策瞬間閃耀）
const FIBER_COUNT = 320;
const fiberPos = new Float32Array(FIBER_COUNT * 6);
const fiberCol = new Float32Array(FIBER_COUNT * 6);
const fiberSrc = new Int32Array(FIBER_COUNT);
const fiberDst = new Int32Array(FIBER_COUNT);
const fGeo = new THREE.BufferGeometry();
fGeo.setAttribute("position", new THREE.BufferAttribute(fiberPos, 3));
fGeo.setAttribute("color", new THREE.BufferAttribute(fiberCol, 3));
const fMat = new THREE.LineBasicMaterial({
  vertexColors: true,
  transparent: true,
  opacity: 0.44,
  blending: THREE.AdditiveBlending,
  depthWrite: false
});
cnsGroup.add(new THREE.LineSegments(fGeo, fMat));

function resizeBrain(widths) {
  if (widths.length !== 3 || !widths.every(n => Number.isInteger(n) && n > 0 && n <= 65536)) return;
  if (regionKey === widths.join("/")) return;
  regionKey = widths.join("/");
  const [N_SENS, N_KC, N_DEC] = widths;
  COUNT = N_SENS + N_KC + N_DEC;
  positions = new Float32Array(COUNT * 3);
  aRegion = new Float32Array(COUNT);
  aAct = new Float32Array(COUNT);
  thresh = new Float32Array(COUNT);
  jitter = new Float32Array(COUNT);

  for (let i = 0; i < COUNT; i++) {
    let x, y, z, reg;
    if (i < N_SENS) {
      // 視葉 Optic Lobes（左右翼蝴蝶狀，位於最左側）
      reg = 0;
      const lobe = i % 2 === 0 ? 1 : -1;
      const u = Math.random() * Math.PI * 2;
      const v = Math.acos(2 * Math.random() - 1);
      const r = Math.cbrt(Math.random());
      x = -2.25 + r * 0.78 * Math.sin(v) * Math.cos(u);
      y = lobe * 0.88 + r * 0.85 * Math.sin(v) * Math.sin(u);
      z = r * 0.62 * Math.cos(v);
    } else if (i < N_SENS + N_KC) {
      // 蕈狀體 Mushroom Body (雙瓣核心)
      reg = 1;
      const side = i % 2 === 0 ? 1 : -1;
      const u = Math.random() * Math.PI * 2;
      const v = Math.acos(2 * Math.random() - 1);
      const r = Math.pow(Math.random(), 0.42);
      x = -0.95 + r * 0.96 * Math.sin(v) * Math.cos(u);
      y = side * 0.22 + r * 0.92 * Math.sin(v) * Math.sin(u);
      z = r * 0.72 * Math.cos(v);
    } else {
      // 腹神經索 Ventral Nerve Cord (決策群，向右侧延伸收束)
      reg = 2;
      const t = Math.random();
      const spread = (1.0 - t * 0.76) * 0.64 + 0.06;
      const ang = Math.random() * Math.PI * 2;
      const rad = Math.sqrt(Math.random()) * spread;
      x = 0.22 + t * 2.95;
      y = Math.cos(ang) * rad;
      z = Math.sin(ang) * rad * 0.65;
    }
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
    aRegion[i] = reg;
    aAct[i] = 0.02;
    // 每顆神經元有自己的激發門檻，營造真實點狀放電群聚
    thresh[i] = 0.16 + Math.random() * 0.64;
    jitter[i] = Math.random() * 6.283;
  }

  pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  pGeo.setAttribute("aRegion", new THREE.BufferAttribute(aRegion, 1));
  pGeo.setAttribute("aAct", new THREE.BufferAttribute(aAct, 1));


  points.geometry.dispose();
  points.geometry = pGeo;
  brainWrap.dataset.neurons = COUNT;
  for (let f = 0; f < FIBER_COUNT; f++) {
    let s, d;
    if (f < 160) {
      s = Math.floor(Math.random() * N_SENS);
      d = N_SENS + Math.floor(Math.random() * N_KC);
    } else {
      s = N_SENS + Math.floor(Math.random() * N_KC);
      d = N_SENS + N_KC + Math.floor(Math.random() * N_DEC);
    }
    fiberSrc[f] = s;
    fiberDst[f] = d;
    fiberPos[f * 6] = positions[s * 3];
    fiberPos[f * 6 + 1] = positions[s * 3 + 1];
    fiberPos[f * 6 + 2] = positions[s * 3 + 2];
    fiberPos[f * 6 + 3] = positions[d * 3];
    fiberPos[f * 6 + 4] = positions[d * 3 + 1];
    fiberPos[f * 6 + 5] = positions[d * 3 + 2];
  }
  fGeo.attributes.position.needsUpdate = true;
  fGeo.computeBoundingSphere();
}
resizeBrain([24,48,24]);


// ========================
// 2. 右下：3D 果蠅踩戰棋鍵盤
// ========================
const flyWrap = document.getElementById("fly-wrap");
const fScene = new THREE.Scene();
const fCam = new THREE.PerspectiveCamera(36, 2, 0.1, 100);
fCam.position.set(2.4, 3.3, 4.9);
fCam.lookAt(0, 0.15, 0);
const fRen = new THREE.WebGLRenderer({ antialias: true, alpha: true });
fRen.setPixelRatio(Math.min(window.devicePixelRatio, 2));
fRen.domElement.className = "webgl";
flyWrap.appendChild(fRen.domElement);

fScene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
const keyLight = new THREE.DirectionalLight(0xfff3d6, 1.45);
keyLight.position.set(4, 7, 4);
fScene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.7);
rimLight.position.set(-4, 3, -3);
fScene.add(rimLight);

const boardGroup = new THREE.Group();
boardGroup.rotation.y = -0.22;
fScene.add(boardGroup);

const baseMesh = new THREE.Mesh(
  new THREE.BoxGeometry(5.2, 0.25, 3.1),
  new THREE.MeshStandardMaterial({ color: 0x0f141b, roughness: 0.75, metalness: 0.25 })
);
baseMesh.position.y = -0.25;
boardGroup.add(baseMesh);

const keyMeshes = {};
const keyTargets = {};
ACTIONS.forEach(([id], idx) => {
  const row = Math.floor(idx / 5);
  const col = idx % 5;
  const x = (col - 2) * 0.95;
  const z = (row - 1) * 0.92;
  const mat = new THREE.MeshStandardMaterial({
    color: 0x1d2530,
    emissive: 0x000000,
    emissiveIntensity: 0.0,
    roughness: 0.45,
    metalness: 0.15
  });
  const cap = new THREE.Mesh(new THREE.BoxGeometry(0.82, 0.24, 0.8), mat);
  cap.position.set(x, 0, z);
  boardGroup.add(cap);
  keyMeshes[id] = cap;
  keyTargets[id] = new THREE.Vector3(x, 0.12, z);
});

const fly = new THREE.Group();
fly.position.set(0, 1.05, -0.05);
boardGroup.add(fly);

const chitinMat = new THREE.MeshStandardMaterial({ color: 0x9c6b30, roughness: 0.48, metalness: 0.18 });
const darkStripeMat = new THREE.MeshStandardMaterial({ color: 0x261a10, roughness: 0.6 });
const eyeMat = new THREE.MeshStandardMaterial({ color: 0xc22b23, roughness: 0.25, metalness: 0.1 });
const wingMat = new THREE.MeshPhysicalMaterial({
  color: 0xdbeafe,
  transparent: true,
  opacity: 0.38,
  roughness: 0.15,
  side: THREE.DoubleSide
});

const thorax = new THREE.Mesh(new THREE.SphereGeometry(0.42, 20, 16), chitinMat);
thorax.scale.set(1.25, 0.92, 0.88);
fly.add(thorax);

const head = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 14), chitinMat);
head.position.set(0.62, 0.06, 0);
fly.add(head);

[-1, 1].forEach(side => {
  const eye = new THREE.Mesh(new THREE.SphereGeometry(0.17, 14, 12), eyeMat);
  eye.scale.set(0.85, 1.15, 0.78);
  eye.position.set(0.69, 0.1, side * 0.22);
  fly.add(eye);
});

for (let s = 0; s < 4; s++) {
  const seg = new THREE.Mesh(
    new THREE.SphereGeometry(0.36 - s * 0.055, 16, 12),
    s % 2 === 0 ? chitinMat : darkStripeMat
  );
  seg.scale.set(1.15, 0.88, 0.85);
  seg.position.set(-0.52 - s * 0.28, -0.06 - s * 0.04, 0);
  fly.add(seg);
}

const wings = [];
[-1, 1].forEach(side => {
  const pivot = new THREE.Group();
  pivot.position.set(-0.08, 0.34, side * 0.18);
  const wing = new THREE.Mesh(new THREE.SphereGeometry(0.62, 16, 10), wingMat);
  wing.scale.set(1.55, 0.04, 0.55);
  wing.position.set(-0.72, 0.08, side * 0.22);
  wing.rotation.y = side * 0.24;
  pivot.add(wing);
  fly.add(pivot);
  wings.push(pivot);
});

const legs = [];
[[0.25, 1], [0.25, -1], [-0.02, 1], [-0.02, -1], [-0.32, 1], [-0.32, -1]].forEach(([ax, side], idx) => {
  const hip = new THREE.Group();
  hip.position.set(ax, -0.22, side * 0.26);
  const femur = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.026, 0.62, 8), darkStripeMat);
  femur.position.set(0.08, -0.25, side * 0.22);
  femur.rotation.x = -side * 0.62;
  hip.add(femur);
  const tibia = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.016, 0.72, 8), chitinMat);
  tibia.position.set(0.14, -0.68, side * 0.42);
  tibia.rotation.x = -side * 0.22;
  hip.add(tibia);
  fly.add(hip);
  legs.push({ hip, side, idx });
});

function resizeAll() {
  const bw = brainWrap.clientWidth || 400, bh = brainWrap.clientHeight || 240;
  bCam.aspect = bw / bh;
  bCam.updateProjectionMatrix();
  bRen.setSize(bw, bh, false);

  const fw = flyWrap.clientWidth || 400, fh = flyWrap.clientHeight || 240;
  fCam.aspect = fw / fh;
  fCam.updateProjectionMatrix();
  fRen.setSize(fw, fh, false);
}
window.addEventListener("resize", resizeAll);
resizeAll();

// 主動畫迴圈
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  const t = clock.getElapsedTime();
  localWaveAge += dt;


  const neural = currentState.neural || Array(96).fill(0.05);
  const regions = currentState.activity?.regions;
  if (regions?.length === 3) resizeBrain(regions.map(r => r.total));
  const activeKey = currentState.action || "WAIT";
  const serverBurst = Number(currentState.burst_level || 0);
  const waveEnv = Math.max(0, Math.exp(-localWaveAge * 1.45));
  const burst = Math.max(serverBurst, waveEnv, activeKey !== "WAIT" ? 0.65 : 0.0);
  const isFiring = burst > 0.22;

  // 訊號傳導波前（0.65 秒內由左視葉 x=-2.7 掃向右腹神經索 x=+3.5）
  const waveX = -2.7 + Math.min(1.25, localWaveAge / 0.62) * 6.4;

  const actAttr = pGeo.attributes.aAct;
  const directPPO = currentState.activity?.model === "PPO" && neural.length === COUNT;


  for (let i = 0; i < COUNT; i++) {
    const reg = aRegion[i];
    let ch = 0.05;
    if (neural.length >= COUNT) {
      ch = neural[i] || 0.05;
    } else if (neural.length >= 96) {
      const baseCh = reg === 0 ? 0 : (reg === 1 ? 24 : 72);
      const span = reg === 1 ? 48 : 24;
      ch = neural[baseCh + (i % span)] || 0.05;
    } else {
      ch = neural[(i + reg * 7) % neural.length] || 0.05;
    }

    if (directPPO) {
      // One point per PPO neuron, with only per-layer brightness normalization.
      actAttr.array[i] = ch;
      continue;
    }
    const px = positions[i * 3];
    const waveBoost = localWaveAge < 1.05 ? Math.exp(-Math.pow((px - waveX) * 1.25, 2)) * 0.65 : 0.0;
    const microFlicker = 0.85 + 0.15 * Math.sin(t * 14.0 + jitter[i]);

    // 待機時只有極少數高通道感官微閃；思考爆發時超過各自門檻的神經元瞬間點亮
    let targetAct = 0.0;
    if (isFiring) {
      const drive = ch * (0.45 + 0.85 * burst) + waveBoost * (0.35 + ch * 0.65);
      if (drive > thresh[i]) {
        targetAct = Math.min(1.0, ((drive - thresh[i]) / (1.0 - thresh[i] + 0.08)) * 1.35 * microFlicker);
      }
    } else {
      // 待機底噪：僅保留 <6% 零星自發放電
      const idleDrive = ch * 0.35 * (0.5 + 0.5 * Math.sin(t * 2.2 + jitter[i]));
      if (idleDrive > thresh[i] + 0.18) {
        targetAct = Math.min(0.45, (idleDrive - thresh[i]) * 1.8);
      }
    }

    const prev = actAttr.array[i];
    const next = prev + (targetAct - prev) * (targetAct > prev ? 0.42 : 0.14);
    actAttr.array[i] = next;

  }
  actAttr.needsUpdate = true;

  // 更新 320 條突觸光束：僅在起終點活化或傳導波通過時亮起
  const fc = fGeo.attributes.color.array;
  for (let f = 0; f < FIBER_COUNT; f++) {
    const a1 = actAttr.array[fiberSrc[f]];
    const a2 = actAttr.array[fiberDst[f]];
    const power = Math.min(1.0, (a1 * a2 * 2.2 + Math.max(a1, a2) * burst * 0.55));
    const idx = f * 6;
    if (f < 160) {
      // Sensory -> KC：青金光束
      fc[idx] = power * 0.15; fc[idx + 1] = power * 0.85; fc[idx + 2] = power * 0.85;
      fc[idx + 3] = power * 0.98; fc[idx + 4] = power * 0.68; fc[idx + 5] = power * 0.12;
    } else {
      // KC -> Decision：金藍光束
      fc[idx] = power * 0.98; fc[idx + 1] = power * 0.68; fc[idx + 2] = power * 0.12;
      fc[idx + 3] = power * 0.35; fc[idx + 4] = power * 0.72; fc[idx + 5] = power * 1.0;
    }
  }
  fGeo.attributes.color.needsUpdate = true;



  cnsGroup.rotation.y = Math.sin(t * 0.28) * 0.26;
  cnsGroup.rotation.x = Math.cos(t * 0.22) * 0.07;
  bRen.render(bScene, bCam);

  // 2. 更新 3D 鍵帽與果蠅踩鍵動畫
  const targetPos = keyTargets[activeKey] || new THREE.Vector3(0, 0.12, 0);
  Object.entries(keyMeshes).forEach(([id, mesh]) => {
    const isHit = id === activeKey && id !== "WAIT";
    mesh.position.y += ((isHit ? -0.09 : 0.0) - mesh.position.y) * 0.28;
    mesh.material.color.setHex(isHit ? 0xfbbf24 : 0x1e2632);
    mesh.material.emissive.setHex(isHit ? 0xd97706 : 0x000000);
    mesh.material.emissiveIntensity = isHit ? 0.95 : 0.0;
  });

  fly.position.x += (targetPos.x * 0.42 - fly.position.x) * 0.12;
  fly.position.z += (targetPos.z * 0.42 - fly.position.z) * 0.12;
  fly.position.y = 1.04 + Math.sin(t * 6.5) * 0.025;
  const lookYaw = Math.atan2(-(targetPos.z - fly.position.z), targetPos.x - fly.position.x) * 0.35;
  fly.rotation.y += (lookYaw - fly.rotation.y) * 0.12;

  wings[0].rotation.z = 0.12 + Math.sin(t * 36) * 0.06;
  wings[1].rotation.z = 0.12 + Math.sin(t * 36) * 0.06;
  legs.forEach(({ hip, side, idx }) => {
    const step = activeKey !== "WAIT" ? Math.sin(t * 14 + idx * 1.4) * 0.22 : Math.sin(t * 2.5 + idx) * 0.04;
    hip.rotation.z = step;
    hip.rotation.x = side * Math.abs(step) * 0.2;
  });

  fRen.render(fScene, fCam);
}
animate();
</script>
</body>
</html>
"""


class FlylockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # 關閉冗長 HTTP log，保持 CMD 乾淨

    def ranked_control(self, action=None):
        port = self.server.server_port
        host = self.headers.get("Host", "").lower()
        local = self.client_address[0] == "127.0.0.1" and host in (f"127.0.0.1:{port}", f"localhost:{port}")
        if action and (not local or self.headers.get("Origin") != f"http://{host}"
                       or self.headers.get("X-Flylock-Control") != "1"):
            self.send_error(403)
            return
        full_auto = getattr(self.server, "full_auto", None)
        auto_active = bool(full_auto and full_auto.is_running())
        if action == "start" and auto_active:
            phase, detail = "error", "全自動實戰循環運行中，已鎖定手動開局"
        else:
            try:
                phase, detail = self.server.ranked.update(action)
                if not local:
                    detail = "請從本機 127.0.0.1 開啟儀表板以操作連戰"
            except OSError as exc:
                phase, detail = "offline", f"無法執行連戰控制（系統錯誤 {getattr(exc, 'winerror', exc.errno)}）"
        body = json.dumps(dict(phase=phase, detail=detail, control=local, full_auto_active=auto_active), ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def full_auto_control(self, action=None):
        port = self.server.server_port
        host = self.headers.get("Host", "").lower()
        local = self.client_address[0] == "127.0.0.1" and host in (f"127.0.0.1:{port}", f"localhost:{port}")
        if action and (not local or self.headers.get("Origin") != f"http://{host}"
                       or self.headers.get("X-Flylock-Control") != "1"):
            self.send_error(403)
            return
        ranked_active = False
        try:
            r_phase, _ = self.server.ranked.update(None)
            ranked_active = r_phase in ("starting", "running", "paused", "waiting", "stopping")
        except Exception:
            ranked_active = False
        res = self.server.full_auto.update(action, ranked_active=ranked_active)
        res["control"] = local
        res["ranked_active"] = ranked_active
        if not local:
            res["detail"] = "請從本機 127.0.0.1 開啟儀表板以操作全自動循環"
        body = json.dumps(res, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global last_view
        if self.path.split("?", 1)[0] in ("/", "/stream", "/api/frame", "/api/state"):
            last_view = time.monotonic()
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/ranked":
            self.ranked_control()
        elif self.path == "/api/full_auto":
            self.full_auto_control()
        elif self.path == "/api/state":
            with state_lock:
                payload = json.dumps(LIVE_STATE, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/api/frame" or self.path.startswith("/api/frame?"):
            with state_lock:
                jpg = latest_jpeg
            if jpg is None:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            try:
                self.wfile.write(jpg)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                pass
        elif self.path == "/stream" or self.path.startswith("/stream?"):
            self.connection.settimeout(5.0)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            last_sent_seq = -1
            last_sent_at = 0.0
            try:
                while True:
                    now_s = time.monotonic()
                    last_view = now_s
                    with state_lock:
                        jpg = latest_jpeg
                        seq = latest_frame_seq
                    if jpg is not None and (seq != last_sent_seq or now_s - last_sent_at >= 1.0):
                        header = (
                            f"--frame\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                        last_sent_seq = seq
                        last_sent_at = now_s
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path in ("/api/ranked/start", "/api/ranked/stop"):
            self.ranked_control(self.path.rsplit("/", 1)[1])
            return
        if self.path in ("/api/full_auto/start", "/api/full_auto/stop"):
            self.full_auto_control(self.path.rsplit("/", 1)[1])
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}

        now = time.time()
        if self.path == "/api/update":
            with state_lock:
                seq = data.get("sent_ns",0)
                if type(seq) is int and 0 < seq < LIVE_STATE["received_seq"] and now-LIVE_STATE["last_agent_push"] < AGENT_STALE_SECONDS:
                    self.send_response(204)
                    self.end_headers()
                    return
                LIVE_STATE["received_seq"] = seq if type(seq) is int else 0
                LIVE_STATE["activity"] = data.get("activity")
                LIVE_STATE["mode"] = "LIVE AGENT"
                for k in ("action", "action_label", "hp", "gold", "gen", "fly_id", "controlling", "lobby_buttons"):
                    if k in data:
                        LIVE_STATE[k] = data[k]
                if "yolo_loaded" in data:
                    LIVE_STATE["yolo_loaded"] = bool(data["yolo_loaded"])
                if "detections" in data and isinstance(data["detections"], dict):
                    LIVE_STATE["detections"] = {str(k): int(v) for k, v in data["detections"].items()}
                if "boxes" in data and isinstance(data["boxes"], list):
                    valid_boxes = []
                    for item in data["boxes"]:
                        if isinstance(item, (list, tuple)) and len(item) == 6:
                            try:
                                valid_boxes.append((
                                    float(item[0]), float(item[1]), float(item[2]), float(item[3]),
                                    str(item[4]), float(item[5]),
                                ))
                            except (TypeError, ValueError):
                                continue
                    LIVE_STATE["boxes"] = valid_boxes
                if "capture_region" in data:
                    reg = data["capture_region"]
                    if isinstance(reg, dict) and all(k in reg for k in ("left", "top", "width", "height")):
                        try:
                            w_r, h_r = int(reg["width"]), int(reg["height"])
                            if w_r >= 64 and h_r >= 64:
                                LIVE_STATE["capture_region"] = {
                                    "left": int(reg["left"]), "top": int(reg["top"]), "width": w_r, "height": h_r,
                                }
                        except (TypeError, ValueError):
                            pass
                    elif reg is None:
                        LIVE_STATE["capture_region"] = None
                if "think" in data and isinstance(data["think"], dict):
                    th = data["think"]
                    LIVE_STATE["think"] = {
                        "autonomous": bool(th.get("autonomous", False)),
                        "top_routes": list(th.get("top_routes", []))[:3],
                        "urgency": float(th.get("urgency", 0.08)),
                        "reserve_gold": int(th.get("reserve_gold", 50)),
                        "pivots": int(th.get("pivots", 0)),
                        "reason": str(th.get("reason", "")),
                        "deliberating": bool(th.get("deliberating", False)),
                        "unlocks": th.get("unlocks") if isinstance(th.get("unlocks"), dict) else None,
                    }
                prev_act = LIVE_STATE.get("action", "WAIT")
                prev_neural = LIVE_STATE.get("neural", [])
                new_act = data.get("action", prev_act)
                neural_delta = 0.0
                if "neural" in data and isinstance(data["neural"], list) and len(data["neural"]) > 0:
                    incoming = [float(x) for x in data["neural"][:65536]]
                    if len(prev_neural) == len(incoming):
                        step_s = max(1, len(incoming) // 96)
                        a_sub = prev_neural[::step_s]
                        b_sub = incoming[::step_s]
                        neural_delta = sum(abs(a - b) for a, b in zip(a_sub, b_sub)) / max(1, len(a_sub))
                    LIVE_STATE["neural"] = incoming
                is_delib = bool(LIVE_STATE.get("think", {}).get("deliberating", False))
                since_last_burst = now - float(LIVE_STATE.get("last_burst_ts", 0.0))
                if (new_act != "WAIT") or (neural_delta > 0.035):
                    LIVE_STATE["burst_level"] = 1.0
                    LIVE_STATE["last_burst_ts"] = now
                    LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                elif is_delib and (neural_delta > 0.008 or since_last_burst >= 0.34):
                    LIVE_STATE["burst_level"] = 0.76
                    LIVE_STATE["last_burst_ts"] = now
                    LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                LIVE_STATE["last_agent_push"] = now
                delib_pulse = bool((LIVE_STATE.get("think") or {}).get("deliberating")) or len(LIVE_STATE.get("neural") or ()) >= 1024
                if delib_pulse and (now - float(LIVE_STATE.get("last_burst_ts", 0.0))) >= 0.32:
                    LIVE_STATE["burst_level"] = max(float(LIVE_STATE.get("burst_level", 0.0)), 0.82)
                    LIVE_STATE["last_burst_ts"] = now
                    LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
        elif self.path == "/api/test_action":
            with state_lock:
                if now-LIVE_STATE["last_agent_push"] < AGENT_STALE_SECONDS:
                    self.send_response(204)
                    self.end_headers()
                    return
                LIVE_STATE.update(activity=None,mode="MANUAL TEST")
                act = data.get("action", "WAIT")
                LIVE_STATE["action"] = act
                LIVE_STATE["action_label"] = data.get("action_label", "IDLE")
                if act == "WAIT":
                    LIVE_STATE["neural"] = [round(random.uniform(0.02, 0.12), 3) for _ in range(96)]
                    LIVE_STATE["burst_level"] = 0.0
                else:
                    LIVE_STATE["neural"] = [
                        round(random.uniform(0.68, 1.0), 3) if random.random() < 0.55 else round(random.uniform(0.02, 0.14), 3)
                        for _ in range(96)
                    ]
                    LIVE_STATE["burst_level"] = 1.0
                    LIVE_STATE["last_burst_ts"] = now
                    LIVE_STATE["burst_seq"] = int(LIVE_STATE.get("burst_seq", 0)) + 1
                LIVE_STATE["manual_until"] = now + 4.0

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


def main():
    parser = argparse.ArgumentParser(description="TFT-FLYLOCK 儀表板")
    parser.add_argument("--image", type=Path, help="使用存檔截圖測試畫面串流")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-yolo", action="store_true", help="不載入本地 YOLO（由主程式透過 /api/update 同步偵測框與視窗範圍，節省顯存）")
    args = parser.parse_args()
    device = "none" if args.no_yolo else resolve_device(args.device)
    threading.Thread(target=capture_and_yolo_loop, args=(args.image, device, not args.no_yolo), daemon=True).start()
    threading.Thread(target=demo_brain_loop, kwargs={"passive": args.no_yolo and HOST == "127.0.0.1"},
                     daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), FlylockHandler)
    server.ranked = RankedSession(args.device)
    server.full_auto = FullAutoSession()
    print(f"=== TFT-FLYLOCK 儀表板已啟動 ===")
    print(f"請用 Chrome 打開：http://127.0.0.1:{PORT}")
    print("（按 Ctrl + C 可關閉）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已關閉儀表板。")


if __name__ == "__main__":
    main()
