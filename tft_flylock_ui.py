import argparse
import json
import math
import random
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tft_runtime import resolve_device
import cv2
import mss
import numpy as np
from tft_auto_queue import select_monitor

BASE_DIR = Path(__file__).resolve().parent
BEST_PT = BASE_DIR / "runs" / "tft_yolo" / "weights" / "best.pt"
if not BEST_PT.is_file():
    BEST_PT = BASE_DIR / "models" / "vision" / "best.pt"
HOST, PORT = "127.0.0.1", 8765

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
    "my_unit": (120, 255, 120),
    "enemy_unit": (80, 90, 255),
    "carousel_unit": (255, 190, 60),
    "item_component": (255, 120, 220),
    "augment_card": (255, 230, 80),
}

state_lock = threading.Lock()
start_time = time.time()
latest_jpeg = None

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
    "neural": [0.15] * 24,
    "last_agent_push": 0.0,
    "manual_until": 0.0,
}


def capture_and_yolo_loop(image_path=None, device="cuda:0"):
    global latest_jpeg
    model = None
    yolo_loaded = False

    if BEST_PT.exists():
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
    last_infer = 0.0

    still_frame = cv2.imread(str(image_path)) if image_path else None
    if image_path and still_frame is None:
        print(f"[FLYLOCK] 無法開啟截圖：{image_path}")
        return
    with (mss.MSS() if still_frame is None else nullcontext()) as sct:
        if sct is not None:
            mon = select_monitor(sct)
        while True:
            t0 = time.time()
            if still_frame is None:
                raw = np.array(sct.grab(mon))
                frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            else:
                frame = still_frame
            disp = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

            if model is not None and (t0 - last_infer) >= 0.2:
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
                        LIVE_STATE["detections"] = counts
                except Exception:
                    pass

            for (x1, y1, x2, y2, name, conf) in cached_boxes:
                color = CLASS_COLORS.get(name, (45, 212, 191))
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                tag = f"{name} {conf:.2f}"
                cv2.rectangle(disp, (x1, max(0, y1 - 20)), (x1 + len(tag) * 9 + 8, y1), color, -1)
                cv2.putText(disp, tag, (x1 + 4, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 12, 16), 1, cv2.LINE_AA)

            ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok:
                with state_lock:
                    latest_jpeg = buf.tobytes()

            dt = time.time() - t0
            time.sleep(max(0.01, 0.066 - dt))  # ~15 FPS


def demo_brain_loop():
    demo_keys = [a for a in ACTIONS if a[0] != "WAIT"]
    next_switch = time.time() + 1.5
    while True:
        now = time.time()
        with state_lock:
            LIVE_STATE["t"] = round(now - start_time, 2)
            live_active = (now - LIVE_STATE["last_agent_push"]) < 8.0
            manual_active = now < LIVE_STATE["manual_until"]

            if live_active:
                LIVE_STATE["mode"] = "LIVE AGENT"
            elif manual_active:
                LIVE_STATE["mode"] = "MANUAL TEST"
            else:
                LIVE_STATE["mode"] = "DEMO PREVIEW"
                if now >= next_switch:
                    act, lbl = random.choice(demo_keys)
                    LIVE_STATE["action"] = act
                    LIVE_STATE["action_label"] = lbl
                    next_switch = now + random.uniform(1.1, 2.3)
                # 模擬果蠅腦 KC + 視覺 + VNC 節律放電
                base = [
                    max(0.05, min(1.0, 0.25 + 0.35 * math.sin(now * 2.7 + i * 0.6) + random.uniform(-0.1, 0.35)))
                    for i in range(24)
                ]
                LIVE_STATE["neural"] = [round(v, 3) for v in base]
        time.sleep(0.12)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TFT-FLYLOCK // Connectome Live Visualizer</title>
<style>
  :root {
    --bg: #070a0d;
    --panel: #0c1015;
    --border: #1b2430;
    --text: #dce6f2;
    --muted: #6c7c91;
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
    background: #090d12;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 { font-size: 16px; letter-spacing: 2px; color: var(--cyan); font-weight: 700; }
  .brand span { font-size: 11px; color: var(--muted); letter-spacing: 1px; }
  .header-right { display: flex; align-items: center; gap: 16px; font-size: 12px; }
  .pill {
    padding: 3px 8px;
    border: 1px solid var(--border);
    border-radius: 3px;
    font-size: 11px;
    color: var(--cyan);
    background: rgba(45, 212, 191, 0.08);
  }
  .pill.warn { color: var(--amber); border-color: rgba(245, 158, 11, 0.4); background: rgba(245, 158, 11, 0.08); }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.55fr 1fr;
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
    background: #040608;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .feed-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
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
    background: rgba(7, 10, 13, 0.82);
    border: 1px solid var(--border);
    padding: 3px 7px;
    font-size: 11px;
    color: var(--text);
  }
  .right-col {
    display: grid;
    grid-template-rows: 1fr 1.18fr;
    gap: 10px;
    min-height: 0;
  }
  .canvas-box { flex: 1; position: relative; min-height: 0; overflow: hidden; }
  .canvas-box canvas { display: block; width: 100%; height: 100%; }
  .cns-meta {
    position: absolute;
    left: 12px;
    right: 12px;
    bottom: 8px;
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    pointer-events: none;
  }
  .key-grid {
    padding: 8px 10px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
    background: #080b0f;
    flex-shrink: 0;
  }
  .key-btn {
    background: #10161f;
    border: 1px solid #1f2b3a;
    color: #8294aa;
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
    background: #090d12;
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
    <span>CONNECTOME &middot; FLY &middot; KEYBOARD &middot; TEAMFIGHT TACTICS</span>
  </div>
  <div class="header-right">
    <span id="badge-mode" class="pill warn">DEMO PREVIEW</span>
    <span id="badge-yolo" class="pill">YOLO: CHECKING</span>
    <span id="badge-gen">GEN 1 &middot; FLY #1</span>
    <span id="clock" style="color: var(--cyan);">t = 0.00 s</span>
  </div>
</header>

<main>
  <section class="panel">
    <div class="panel-head">
      <span><strong>TFT-FLYLOCK</strong> / LIVE MATCH FEED</span>
      <span id="stats-bar">HP 100 &middot; GOLD 10</span>
    </div>
    <div class="feed-wrap">
      <img src="/stream" alt="Live TFT Feed" />
      <div id="yolo-tags" class="yolo-overlay"></div>
    </div>
  </section>

  <div class="right-col">
    <section class="panel">
      <div class="panel-head">
        <span><strong>CNS</strong> / LIVE NEURAL ACTIVITY</span>
        <span id="spike-rate" style="color: var(--cyan);">0.0 Hz</span>
      </div>
      <div class="canvas-box" id="brain-wrap">
        <div class="cns-meta">
          <span>Brain &middot; Optic Lobes + Mushroom Body (512 KC)</span>
          <span>Ventral Nerve Cord &middot; Motor Output</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <span><strong>FLY</strong> / KEYBOARD INPUT</span>
        <span>CLICK KEY TO TEST</span>
      </div>
      <div class="canvas-box" id="fly-wrap"></div>
      <div class="key-grid" id="key-grid"></div>
    </section>
  </div>
</main>

<footer>
  <div>STATUS: <strong id="footer-status">Synchronised TFT Vision &amp; Drosophila Neural Activity</strong></div>
  <div>INPUT: <span id="footer-input" class="active-input">IDLE</span></div>
</footer>

<script type="module">
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';

const ACTIONS = [
  ["SHOP_1", "SHOP 1"], ["SHOP_2", "SHOP 2"], ["SHOP_3", "SHOP 3"], ["SHOP_4", "SHOP 4"], ["SHOP_5", "SHOP 5"],
  ["D_REROLL", "D REROLL"], ["F_LEVEL", "F LEVEL"], ["LOOT_ORB", "LOOT ORB"], ["AUGMENT", "AUGMENT"], ["CAROUSEL", "CAROUSEL"],
  ["POSITION", "POSITION"], ["SCOUT", "SCOUT"], ["BENCH", "BENCH"], ["SELL", "SELL"], ["WAIT", "IDLE"]
];

let currentState = { action: "WAIT", action_label: "IDLE", neural: Array(24).fill(0.2) };

// 建立底部按鍵列（點擊可直接測試 3D 果蠅踩按鍵）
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

// ========================
// 1. 右上：3D 果蠅腦 + 腹神經索點雲
// ========================
const brainWrap = document.getElementById("brain-wrap");
const bScene = new THREE.Scene();
const bCam = new THREE.PerspectiveCamera(42, 2, 0.1, 100);
bCam.position.set(0.3, 0.3, 6.2);
const bRen = new THREE.WebGLRenderer({ antialias: true, alpha: true });
bRen.setPixelRatio(Math.min(window.devicePixelRatio, 2));
brainWrap.appendChild(bRen.domElement);

const cnsGroup = new THREE.Group();
bScene.add(cnsGroup);

const COUNT = 3800;
const positions = new Float32Array(COUNT * 3);
const colors = new Float32Array(COUNT * 3);
const regions = new Uint8Array(COUNT); // 0=optic, 1=KC, 2=VNC
const phase = new Float32Array(COUNT);

for (let i = 0; i < COUNT; i++) {
  let x, y, z, reg;
  if (i < 1600) {
    // 左側上下兩片視葉（Optic Lobes，仿 FLYLOCK 蝴蝶狀結構）
    reg = 0;
    const lobe = i % 2 === 0 ? 1 : -1;
    const u = Math.random() * Math.PI * 2;
    const v = Math.acos(2 * Math.random() - 1);
    const r = Math.cbrt(Math.random());
    x = -2.0 + r * 0.95 * Math.sin(v) * Math.cos(u) - Math.abs(lobe) * 0.12;
    y = lobe * 0.85 + r * 0.92 * Math.sin(v) * Math.sin(u);
    z = r * 0.65 * Math.cos(v);
  } else if (i < 2450) {
    // 中央蕈狀體（Mushroom Body / KC 核心）
    reg = 1;
    const u = Math.random() * Math.PI * 2;
    const v = Math.acos(2 * Math.random() - 1);
    const r = Math.cbrt(Math.random());
    x = -1.25 + r * 0.72 * Math.sin(v) * Math.cos(u);
    y = r * 0.68 * Math.sin(v) * Math.sin(u);
    z = r * 0.58 * Math.cos(v);
  } else {
    // 右側腹神經索（Ventral Nerve Cord，細長漸尖）
    reg = 2;
    const t = Math.random(); // 0 -> 1
    const spread = (1.0 - t * 0.78) * 0.62 + 0.06;
    const ang = Math.random() * Math.PI * 2;
    const rad = Math.sqrt(Math.random()) * spread;
    x = 0.05 + t * 3.15;
    y = Math.cos(ang) * rad;
    z = Math.sin(ang) * rad * 0.65;
  }
  positions[i * 3] = x;
  positions[i * 3 + 1] = y;
  positions[i * 3 + 2] = z;
  regions[i] = reg;
  phase[i] = Math.random() * 6.28;
}

const pGeo = new THREE.BufferGeometry();
pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
pGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
const pMat = new THREE.PointsMaterial({
  size: 0.052,
  vertexColors: true,
  transparent: true,
  opacity: 0.92,
  blending: THREE.AdditiveBlending,
  depthWrite: false
});
cnsGroup.add(new THREE.Points(pGeo, pMat));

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
flyWrap.appendChild(fRen.domElement);

fScene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
const keyLight = new THREE.DirectionalLight(0xfff3d6, 1.45);
keyLight.position.set(4, 7, 4);
fScene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.7);
rimLight.position.set(-4, 3, -3);
fScene.add(rimLight);

// 3D 鍵盤底座 + 15 顆立體鍵帽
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

// 3D 機械/生物感果蠅本體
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

// 胸部
const thorax = new THREE.Mesh(new THREE.SphereGeometry(0.42, 20, 16), chitinMat);
thorax.scale.set(1.25, 0.92, 0.88);
fly.add(thorax);

// 頭部 + 紅色複眼
const head = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 14), chitinMat);
head.position.set(0.62, 0.06, 0);
fly.add(head);

[-1, 1].forEach(side => {
  const eye = new THREE.Mesh(new THREE.SphereGeometry(0.17, 14, 12), eyeMat);
  eye.scale.set(0.85, 1.15, 0.78);
  eye.position.set(0.69, 0.1, side * 0.22);
  fly.add(eye);
});

// 分節條紋腹部
for (let s = 0; s < 4; s++) {
  const seg = new THREE.Mesh(
    new THREE.SphereGeometry(0.36 - s * 0.055, 16, 12),
    s % 2 === 0 ? chitinMat : darkStripeMat
  );
  seg.scale.set(1.15, 0.88, 0.85);
  seg.position.set(-0.52 - s * 0.28, -0.06 - s * 0.04, 0);
  fly.add(seg);
}

// 半透明雙翅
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

// 6 隻關節腳
const legs = [];
const legAnchors = [
  [0.25, 1], [0.25, -1],
  [-0.02, 1], [-0.02, -1],
  [-0.32, 1], [-0.32, -1]
];
legAnchors.forEach(([ax, side], idx) => {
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

// 輪詢後端狀態
async function pollState() {
  try {
    const r = await fetch("/api/state");
    const st = await r.json();
    currentState = st;

    document.getElementById("clock").textContent = `t = ${Number(st.t).toFixed(2)} s`;
    const modeEl = document.getElementById("badge-mode");
    modeEl.textContent = st.mode;
    modeEl.className = st.mode === "LIVE AGENT" ? "pill" : "pill warn";

    const yoloEl = document.getElementById("badge-yolo");
    yoloEl.textContent = st.yolo_loaded ? "YOLO: ACTIVE" : "YOLO: WAITING best.pt";
    yoloEl.className = st.yolo_loaded ? "pill" : "pill warn";

    document.getElementById("badge-gen").textContent = `GEN ${st.gen} · FLY #${st.fly_id}`;
    document.getElementById("stats-bar").textContent = `HP ${st.hp ?? "—"} · GOLD ${st.gold ?? "—"}`;
    document.getElementById("footer-status").textContent = st.mode === "LIVE AGENT" ? (st.controlling ? "AI CONTROL ENABLED" : "OBSERVATION ONLY") : st.mode;
    const buttons = Object.keys(st.lobby_buttons || {});
    if (st.mode === "LIVE AGENT" && buttons.length) {
      document.getElementById("footer-status").textContent += " · 大廳辨識 " + buttons.join("、");
    }
    document.getElementById("footer-input").textContent = st.action_label || "IDLE";

    const avg = (st.neural.reduce((a, b) => a + b, 0) / st.neural.length) * 18;
    document.getElementById("spike-rate").textContent = `${avg.toFixed(1)} Hz`;

    Object.entries(keyBtnMap).forEach(([k, btn]) => {
      btn.classList.toggle("active", k === st.action);
    });

    const tags = document.getElementById("yolo-tags");
    tags.innerHTML = "";
    Object.entries(st.detections || {}).forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = "det-tag";
      span.textContent = `${k}: ${v}`;
      tags.appendChild(span);
    });
  } catch (e) {}
}
setInterval(pollState, 160);
pollState();

// 主動畫迴圈
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();
  const neural = currentState.neural || Array(24).fill(0.2);

  // 1. 更新果蠅大腦點雲顏色與脈衝
  const colAttr = pGeo.attributes.color;
  for (let i = 0; i < COUNT; i++) {
    const reg = regions[i];
    const ch = neural[(i + reg * 7) % neural.length] || 0.2;
    const pulse = 0.5 + 0.5 * Math.sin(t * 5.2 + phase[i] - positions[i * 3] * 1.4);
    const active = pulse * ch;

    if (reg === 0) {
      // 視葉：青綠閃爍
      colAttr.setXYZ(i, 0.08 + active * 0.25, 0.35 + active * 0.65, 0.42 + active * 0.52);
    } else if (reg === 1) {
      // 蕈狀體 KC：高激發時轉暖金
      const spike = active > 0.58 ? 1.0 : 0.0;
      colAttr.setXYZ(i, 0.12 + active * 0.55 + spike * 0.35, 0.45 + active * 0.48, 0.48 + (1 - spike) * active * 0.45);
    } else {
      // 腹神經索 VNC：銀白至冰藍
      colAttr.setXYZ(i, 0.25 + active * 0.65, 0.32 + active * 0.62, 0.42 + active * 0.58);
    }
  }
  colAttr.needsUpdate = true;
  cnsGroup.rotation.y = Math.sin(t * 0.35) * 0.28;
  cnsGroup.rotation.x = Math.cos(t * 0.28) * 0.08;
  bRen.render(bScene, bCam);

  // 2. 更新 3D 鍵帽發光與果蠅踩鍵動畫
  const activeKey = currentState.action || "WAIT";
  const targetPos = keyTargets[activeKey] || new THREE.Vector3(0, 0.12, 0);

  Object.entries(keyMeshes).forEach(([id, mesh]) => {
    const isHit = id === activeKey && id !== "WAIT";
    const targetY = isHit ? -0.09 : 0.0;
    mesh.position.y += (targetY - mesh.position.y) * 0.28;
    mesh.material.color.setHex(isHit ? 0xfbbf24 : 0x1e2632);
    mesh.material.emissive.setHex(isHit ? 0xd97706 : 0x000000);
    mesh.material.emissiveIntensity = isHit ? 0.95 : 0.0;
  });

  // 果蠅緩慢移動重心朝向目標鍵
  fly.position.x += (targetPos.x * 0.42 - fly.position.x) * 0.12;
  fly.position.z += (targetPos.z * 0.42 - fly.position.z) * 0.12;
  fly.position.y = 1.04 + Math.sin(t * 6.5) * 0.025;
  const lookYaw = Math.atan2(-(targetPos.z - fly.position.z), targetPos.x - fly.position.x) * 0.35;
  fly.rotation.y += (lookYaw - fly.rotation.y) * 0.12;

  // 翅膀微幅震動 + 前足踩鍵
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

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            with state_lock:
                payload = json.dumps(LIVE_STATE, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with state_lock:
                        jpg = latest_jpeg
                    if jpg is not None:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.066)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}

        now = time.time()
        if self.path == "/api/update":
            with state_lock:
                for k in ("action", "action_label", "hp", "gold", "gen", "fly_id", "controlling", "lobby_buttons"):
                    if k in data:
                        LIVE_STATE[k] = data[k]
                if "neural" in data and isinstance(data["neural"], list) and len(data["neural"]) > 0:
                    LIVE_STATE["neural"] = [float(x) for x in data["neural"][:24]]
                LIVE_STATE["last_agent_push"] = now
        elif self.path == "/api/test_action":
            with state_lock:
                LIVE_STATE["action"] = data.get("action", "WAIT")
                LIVE_STATE["action_label"] = data.get("action_label", "IDLE")
                LIVE_STATE["neural"] = [round(random.uniform(0.35, 1.0), 3) for _ in range(24)]
                LIVE_STATE["manual_until"] = now + 4.0

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


def main():
    parser = argparse.ArgumentParser(description="TFT-FLYLOCK 儀表板")
    parser.add_argument("--image", type=Path, help="使用存檔截圖測試畫面串流")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = resolve_device(args.device)
    threading.Thread(target=capture_and_yolo_loop, args=(args.image, device), daemon=True).start()
    threading.Thread(target=demo_brain_loop, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), FlylockHandler)
    print(f"=== TFT-FLYLOCK 儀表板已啟動 ===")
    print(f"請用 Chrome 打開：http://{HOST}:{PORT}")
    print("（按 Ctrl + C 可關閉）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已關閉儀表板。")


if __name__ == "__main__":
    main()
