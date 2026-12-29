"""TFT 大廳與結算 OCR；單獨執行時僅辨識，不操作滑鼠。"""
import argparse
import ctypes
import re
import time
from pathlib import Path
from typing import Optional

import cv2
import mss
import numpy as np
from tft_runtime import resolve_device

BASE_DIR = Path(__file__).resolve().parent

BUTTONS = ("立刻離開", "立即離開", "再來一場", "再玩一場", "尋找對戰", "接受", "繼續")
OBSERVATION_BUTTONS = (*BUTTONS, "遊玩", "開始遊戲", "尋找對局", "開始配對", "開始對戰", "跳過等待統計", "略過等待統計", "跳過等待結果")
RANK_REWARDS = {1: 8.0, 2: 6.0, 3: 4.0, 4: 2.0, 5: 0.0, 6: -1.0, 7: -2.0, 8: -4.0}
RESULT_TEXT = ("對局結束", "遊戲結束", "最終排名", "最終名次", "結算", "立刻離開",
               "立即離開", "再來一場", "再玩一場")


def select_monitor(sct):
    monitors = sct.monitors[1:]
    return next((monitor for monitor in monitors if monitor.get("is_primary")),
                monitors[0] if monitors else sct.monitors[0])


def load_ocr_engine(device="cuda", *, cpu_threads=None):
    gpu = device != "cpu"
    if gpu:
        resolve_device(device)
        import torch
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            # 例如以 Python 3.14 執行時內嵌的 cp312 onnxruntime-gpu 無法掛載，系統只有 CPU 版。
            # OCR 只處理小裁切，退回 CPU 仍可運作；YOLO 依舊走 CUDA。
            print(f"[OCR] 警告：ONNX Runtime {ort.__version__} 無 CUDAExecutionProvider，OCR 改用 CPU。"
                  "安裝 Python 3.12（使用內嵌 onnxruntime-gpu）可恢復 GPU OCR。")
            gpu = False
        elif hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent / "lib"))
    for module_name in ("rapidocr_onnxruntime", "rapidocr"):
        try:
            module = __import__(module_name, fromlist=["RapidOCR"])
            if module_name == "rapidocr_onnxruntime" and not gpu:
                try:
                    limits = (dict(intra_op_num_threads=cpu_threads, inter_op_num_threads=1)
                              if cpu_threads else {})
                    engine = module.RapidOCR(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False,
                                             **limits)
                except (TypeError, KeyError):
                    engine = module.RapidOCR()  # 舊版 1.2.x 不接受 *_use_cuda 參數
                providers = ["CPUExecutionProvider"]
            elif module_name == "rapidocr_onnxruntime":
                engine = module.RapidOCR(det_use_cuda=gpu, cls_use_cuda=gpu, rec_use_cuda=gpu)
                sessions = (
                    engine.text_det.infer.session,
                    engine.text_cls.infer.session,
                    engine.text_rec.session.session,
                )
                if gpu:
                    # 許多尺寸不同的小裁切，不為每種大小做完整的卷積演算法搜尋。
                    for session in sessions:
                        session.set_providers([("CUDAExecutionProvider", {
                            "device_id": 0,
                            "arena_extend_strategy": "kSameAsRequested",
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "cudnn_conv_use_max_workspace": "0",
                        }), "CPUExecutionProvider"])
                providers = [session.get_providers()[0] for session in sessions]
                if gpu and any(provider != "CUDAExecutionProvider" for provider in providers):
                    raise RuntimeError(f"OCR 未全部載入 GPU：{providers}")
            elif gpu:
                continue
            else:
                engine = module.RapidOCR()
                providers = ["CPUExecutionProvider"]
        except Exception as exc:
            print(f"[OCR] {module_name} 無法載入：{exc}")
            continue
        print(f"[OCR] 已啟用 {module_name} | {providers}")
        return engine
    return None


def read_ocr(engine, image):
    """統一兩款 RapidOCR 的文字、框座標與信心值格式。"""
    if engine is None or image is None or image.size == 0:
        return []
    result = engine(image)
    if isinstance(result, tuple):
        rows = result[0]
        if rows is None:
            return []
        return [(str(text), np.asarray(box), float(score)) for box, text, score in rows]
    texts, boxes, scores = (getattr(result, key, None) for key in ("txts", "boxes", "scores"))
    if texts is None or boxes is None or scores is None:
        return []
    return [(str(text), np.asarray(box), float(score))
            for text, box, score in zip(texts, boxes, scores)]


def normalize(text):
    text = re.sub(r"\s+", "", str(text))
    if not text:
        return text
    # RapidOCR 有時輸出簡體，使用 Windows 內建字形轉換與繁體介面對齊。
    mapper = ctypes.windll.kernel32.LCMapStringEx
    size = mapper("zh-TW", 0x04000000, text, len(text), None, 0, None, None, 0)
    if not size:
        return text
    buffer = ctypes.create_unicode_buffer(size + 1)
    mapper("zh-TW", 0x04000000, text, len(text), buffer, size, None, None, 0)
    normalized = buffer.value or text
    return "遊玩" if normalized == "游玩" else normalized.rstrip("!！")


def parse_rank(texts):
    for text in texts:
        match = re.search(r"(?:第\s*([1-8一二三四五六七八])\s*名|(?:最終)?(?:名次|排名)\s*[:：]?\s*([1-8])(?:\D|$))", text)
        if match:
            rank = match.group(1) or match.group(2)
            return int(rank) if rank.isdigit() else "一二三四五六七八".index(rank) + 1
    return None


def scan_screen(frame, engine, *, button_labels=BUTTONS):
    h, w = frame.shape[:2]
    scale = min(1.0, 1600 / w)
    resized = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    items = [(normalize(text), box / scale, score) for text, box, score in read_ocr(engine, resized)]
    texts = [text for text, _, score in items if score >= 0.5 and text]
    buttons = {}
    for text, box, score in items:
        if text in button_labels and score >= 0.70:
            center = box.reshape(-1, 2).mean(axis=0)
            buttons[text] = (int(center[0]), int(center[1]))
    result = any(word in text for word in RESULT_TEXT for text in texts)
    # 排名必須具有結算畫面上下文；不能把一般遊戲 HUD 的數字當成排名。
    rank = parse_rank(texts) if result else None
    return texts, buttons, result, rank


def observe_mode_cards(frame, engine):
    """以卡片標籤辨識模式選單，排除遮罩後方的首頁按鈕。"""
    h, w = frame.shape[:2]
    rows = (("一般", "積分對戰"), ("雙人搭檔", "滴答克的試煉"))
    incomplete = {"積分對": "積分對戰", "分對": "積分對戰", "滴答克的試": "滴答克的試煉"}
    matches = {}
    partial = {}

    def read_region(x1, y1, x2, y2, scale=1):
        left, top = int(w * x1), int(h * y1)
        area = frame[top:int(h * y2), left:int(w * x2)]
        if not area.size:
            return
        if scale != 1:
            area = cv2.resize(area, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for raw, box, score in read_ocr(engine, area):
            if score < 0.70:
                continue
            x, y = box.reshape(-1, 2).mean(axis=0) / scale + (left, top)
            expected = rows[int(y > h * 0.6)][int(x > w / 2)]
            text = normalize(raw)
            point = (round(float(x)), round(float(y)))
            if text == expected:
                matches[text] = point
            elif incomplete.get(text) == expected:
                partial[expected] = point

    # 獨立版四張模式卡的文字靠左，左列首字位於畫面寬度約 35.5%。
    # 先讀兩列窄帶，避免首頁「遊玩」透過遮罩造成反覆開關。
    for top, bottom in ((.438, .483), (.771, .816)):
        read_region(.345, top, .612, bottom, scale=max(1, 2560 / w))
    if len(matches) < 2:
        read_region(0.36, 0.24, 0.64, 0.78, scale=2)
    # 有卡片文字但辨識不全時，按原始解析度重讀標籤列，再決定是否為首頁。
    if matches or partial:
        for names, (top, bottom) in zip(rows, ((0.445, 0.49), (0.715, 0.762))):
            if len(matches) < 2 or any(name not in matches and name not in partial for name in names):
                read_region(0.375, top, 0.626, bottom)
    if len(matches) < 2:
        return {}
    for name, point in partial.items():
        matches.setdefault(name, point)
    return {name: matches[name] for row in rows for name in row if name in matches}


def lobby_requires_restart(frame, engine):
    """灰色開始鍵左側的更新通知。只在紅字存在時局部補讀。"""
    h, w = frame.shape[:2]
    notice = frame[round(.885*h):round(.96*h), round(.685*w):round(.822*w)]
    if not notice.size:
        return False
    b, g, r = cv2.split(notice[:, :, :3].astype(np.int16))
    red = r - np.maximum(b, g)
    if np.mean(red > 55) < .008:
        return False
    ink = np.clip(red * 3, 0, 255).astype(np.uint8)
    crop = cv2.resize(cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR), None, fx=2, fy=2)
    msg = "".join(normalize(t) for t, _, p in read_ocr(engine, crop) if p >= .5)
    return ("更新" in msg or "新版本" in msg) and any(
        k in msg for k in ("重啟", "重新啟動", "重開", "重新開啟"))


def observe_normal_lobby(frame, engine, *, queue_mode="normal"):
    """只有模式標題及右下角開始按鈕相符時，才回報一般對戰。"""
    h, w = frame.shape[:2]

    def locate(bounds, labels):
        x1, y1, x2, y2 = bounds
        left, top = int(x1 * w), int(y1 * h)
        area = frame[top:int(y2 * h), left:int(x2 * w)]
        for raw, box, score in read_ocr(engine, area):
            if score >= 0.75 and normalize(raw) in labels:
                x, y = box.reshape(-1, 2).mean(axis=0)
                return left + round(float(x)), top + round(float(y))

    start = locate((.82, .86, 1, 1), {"開始"})
    if not start:
        return {}
    if queue_mode == "ranked":
        h_f, w_f = frame.shape[:2]
        hdr_c = frame[:int(.08 * h_f), :int(.22 * w_f)]
        ranked_ok = False
        for sc in (1, 2):
            img_h = cv2.resize(hdr_c, None, fx=sc, fy=sc) if sc > 1 else hdr_c
            words_h = [normalize(t).strip() for t, _, pr in read_ocr(engine, img_h) if pr >= 0.60]
            if any(b in w for w in words_h for b in ("一般", "雙人", "試煉")):
                return {}
            if any("積分" in w or w in ("<分", "《分", "〈分", "分") or (w.endswith("分") and len(w) <= 3) for w in words_h):
                ranked_ok = True
                break
        if not ranked_ok:
            return {}
    else:
        if not any(locate((left,0,.12,.055), {"一般對戰","一般對"}) for left in (.032,.037,.03)):
            return {}
    buttons = {"開始": start}
    # 此字型下 RapidOCR 可能將「隊」讀成「隧」。
    team = locate((.84, .08, .99, .19), {"建立隊伍", "建立隧伍"})
    if team:
        buttons["建立隊伍"] = team
    return buttons


def _is_replay_button_text(label: str) -> Optional[str]:
    if label in ("再來一場", "再玩一場"):
        return label
    if any(k in label for k in ("再來一", "再來場", "再來—場")):
        return "再來一場"
    if any(k in label for k in ("再玩一", "再玩場")):
        return "再玩一場"
    return None


def normal_results(frame,engine,*,queue_mode="normal"):
    """限定一般或積分對戰戰績頁，要求名次或模式標題與右下角再來一場同時成立。"""
    is_ranked = (queue_mode == "ranked")
    bad_modes = ("一般", "雙人", "試煉") if is_ranked else ("積分", "雙人", "試煉")
    mode_kw = "積分" if is_ranked else "一般對"
    page_name = "TFT 積分戰績" if is_ranked else "TFT 一般戰績"
    h,w = frame.shape[:2]
    x0,y0 = int(.84*w),int(.89*h)
    for raw,box,score in read_ocr(engine,frame[y0:,x0:]):
        label = normalize(raw)
        if label not in ("再來一場","再玩一場") or score<.72:
            continue
        header = frame[:int(.06*h),int(.04*w):int(.22*w)]
        for scale in (1,2):
            words = [normalize(t) for t,_,p in read_ocr(engine,cv2.resize(header,None,fx=scale,fy=scale)) if p>=.68]
            if any(bad in t for t in words for bad in bad_modes):
                return None
            rank = parse_rank(words)
            if rank and any(mode_kw in t for t in words):
                cx,cy = box.reshape(-1,2).mean(axis=0)
                return page_name,[],{label:(x0+int(cx),y0+int(cy))},rank
            print("[戰績] 標題",words)

    fx0, fy0 = int(.76 * w), int(.85 * h)
    br_crop = frame[fy0:, fx0:]
    if not br_crop.size:
        return None
    for variant in (br_crop, cv2.convertScaleAbs(br_crop, alpha=1.45, beta=12)):
        for raw, box, score in read_ocr(engine, variant):
            if score < 0.52:
                continue
            canon_lbl = _is_replay_button_text(normalize(raw))
            if not canon_lbl:
                continue
            wide_hdr = frame[:int(.10 * h), int(.01 * w):int(.35 * w)]
            if not wide_hdr.size:
                continue
            for scale in (1, 2):
                img_h = cv2.resize(wide_hdr, None, fx=scale, fy=scale) if scale > 1 else wide_hdr
                words = [normalize(t) for t, _, p in read_ocr(engine, img_h) if p >= 0.48]
                if any(bad in t for t in words for bad in bad_modes):
                    return None
                rank = parse_rank(words)
                ok_hdr = (any("積分" in t for t in words) or (rank is not None and any(k in t for t in words for k in ("聯盟戰棋", "對戰", "戰績")))) if is_ranked else (any("一般" in t for t in words) or (rank is not None and any(k in t for t in words for k in ("聯盟戰棋", "對戰"))))
                if ok_hdr:
                    cx, cy = box.reshape(-1, 2).mean(axis=0)
                    return page_name, [], {canon_lbl: (fx0 + int(cx), fy0 + int(cy))}, rank
    return None


def _queue_lines(frame, engine, bounds):
    """放大局部畫面，只合併同列相鄰的 OCR 框，座標換回用戶端原圖。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bounds
    left, top = int(w * x1), int(h * y1)
    crop = frame[top:int(h * y2), left:int(w * x2)]
    if not crop.size:
        return []
    enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    boxes = []
    for raw, box, score in read_ocr(engine, enlarged):
        text = normalize(raw)
        if not text or score < .60:
            continue
        points = box.reshape(-1, 2) / 2
        x, y = points.min(axis=0)
        r, b = points.max(axis=0)
        if 0 <= x < r <= crop.shape[1] and 0 <= y < b <= crop.shape[0]:
            boxes.append(((y+b)/2, x, r, b-y, text))
    lines = []
    for cy, x, r, height, text in sorted(boxes):
        if not lines or cy - lines[-1][0] > .5 * min(height, lines[-1][1]):
            lines.append((cy, height, []))
        lines[-1][2].append((x, r, text))
    labels = []
    for cy, height, parts in lines:
        start = end = None
        label = ""
        for x, r, text in sorted(parts):
            if end is not None and x - end > height:
                labels.append((label, (left + round((start+end)/2), top + round(cy))))
                label = ""
            if not label:
                start = x
            label += text
            end = r
        labels.append((label, (left + round((start+end)/2), top + round(cy))))
    return labels


def recover_post_match(frame, engine, *, queue_mode="normal", pending=False):
    """補讀唯一按鈕。名次尚未登記時只接受模式相符的右下角重排鍵。"""
    actions = {"再來一場": "再來一場", "再玩一場": "再玩一場", "再一場": "再來一場",
               "再柬一場": "再來一場", "繼續": "繼續",
               "開始": "開始", "開始配對": "開始", "尋找對戰": "開始", "開始對戰": "開始"}
    controls = _queue_lines(frame, engine, (.74, .82, 1., 1.))
    if any("配對中" in t or "取消" in t or re.fullmatch(r"\d{1,2}[:：][0-5]\d", t) for t, _ in controls):
        return None
    matches = [(actions[t], xy) for t, xy in controls if t in actions]
    if len(matches) != 1:
        return None
    label, xy = matches[0]
    h, w = frame.shape[:2]
    if pending and (label not in ("再來一場", "再玩一場")
                    or not (.76*w <= xy[0] < w and .85*h <= xy[1] < h)
                    or any(k in t for t, _ in controls for k in ("接受", "拒絕", "購買", "付款", "離開"))):
        return None
    header = []
    for text, (x, y) in _queue_lines(frame, engine, (0., 0., .36, .12)):
        # 小字「積分對戰」偶爾會缺首字。僅在模式標題位置採信這些完整讀值。
        if x < .22*w and y < .08*h and text in ("分對", "分對戰", "分對戟"):
            text = "積分對戰"
        header.append(text)
    ranked = queue_mode == "ranked"
    mode = "積分" if ranked else "一般對"
    excluded = ("一般", "雙人", "試煉") if ranked else ("積分", "雙人", "試煉")
    if not any(mode in t for t in header) or any(bad in t for t in header for bad in excluded):
        return None
    if pending:
        ranks = {r for t in header if (r := parse_rank([t])) is not None}
        if len(ranks) > 1 or any(k in t for t in header for k in ("排行榜", "配對中", "取消")):
            return None
        page = "TFT 積分戰績" if ranked else "TFT 一般戰績"
        # 不從按鈕位置推測名次。只有實際讀到的名次才交給既有雙讀流程。
        return page, [], {label: xy}, next(iter(ranks), None)
    result = parse_rank(header) or any(k in t for t in header for k in ("戰績", "結算", "完賽"))
    if label == "開始":
        if result:
            return None
        page = "TFT 積分對戰配對大廳" if ranked else "TFT 一般對戰配對大廳"
    elif label == "繼續":
        if not result:
            return None
        page = "TFT 戰績"
    else:
        page = "TFT 積分戰績" if ranked else "TFT 一般戰績"
    # 補讀僅恢復導覽，不用這份畫面再次回報名次。
    return page, [], {label: xy}, None


def _has_queue_timer(frame, engine):
    h, w = frame.shape[:2]
    pattern = r"\d{1,2}[:：][0-5]\d"
    tile = frame[int(.899*h):int(.962*h), int(.87*w):int(.967*w)]
    if any(p >= .8 and re.fullmatch(pattern, normalize(t))
           for t, _, p in read_ocr(engine, tile)):
        return True

    # 1440p 的主計時器中心約 (2294,1307)。舊框會切掉上緣並混入下方預計時間。
    top = int(.883*h)
    clock = frame[top:int(.922*h), int(.85*w):int(.942*w)]
    if not clock.size:
        return False
    gray = cv2.cvtColor(clock, cv2.COLOR_BGR2GRAY)
    bright = cv2.threshold(gray, 165, 255, cv2.THRESH_TOZERO)[1]
    x, y, width, height = cv2.boundingRect(bright)
    if not (.014*h <= height <= .039*h and .022*w <= width <= .073*w
            and .895*h <= top+y+height/2 <= .915*h
            and .38*clock.shape[1] <= x+width/2 <= .62*clock.shape[1]):
        return False
    # 已定位整行，略過偵測，避免數字與冒號被拆成多個框。
    pad = max(2, height//4)
    line = cv2.cvtColor(255-bright[:, max(0,x-pad):x+width+pad], cv2.COLOR_GRAY2BGR)
    try:
        result = engine(line, use_det=False, use_cls=False)
    except TypeError:  # 無整行模式的舊版引擎
        return False
    if isinstance(result, tuple):
        rows = result[0]
        if not rows or len(rows) != 1 or len(rows[0]) != 2:
            return False
        text, score = rows[0]
    else:
        texts, scores = getattr(result, "txts", None), getattr(result, "scores", None)
        if texts is None or scores is None or len(texts) != 1 or len(scores) != 1:
            return False
        text, score = texts[0], scores[0]
    return float(score) >= .85 and bool(re.fullmatch(pattern, normalize(text)))


def recheck_replay(frame, engine, queue_mode):
    """一般戰績頁已由全畫面 OCR 命中，下一張新畫面只重跑該辨識器。"""
    texts, buttons, result, rank = scan_screen(frame, engine, button_labels=OBSERVATION_BUTTONS)
    ranked = queue_mode == "ranked"
    bad_modes = ("一般", "雙人", "試煉") if ranked else ("積分", "雙人", "試煉")
    conflicts = bad_modes + ("接受", "拒絕", "取消", "配對中", "開始配對", "購買", "付款", "離開")
    mode = "積分" if ranked else "一般對"
    h, w = frame.shape[:2]
    labels = [t for t in texts if t in ("再來一場", "再玩一場")]
    if (result and len(labels) == 1 and set(buttons) == set(labels)
            and (rank or any(mode in t for t in texts))
            and not any(word in t for t in texts for word in conflicts)):
        x, y = buttons[labels[0]]
        if .76*w <= x < w and .85*h <= y < h:
            return None, "TFT 戰績", buttons, rank
    # 換頁或結果有歧義時清掉第一幀，下一輪恢復完整流程。
    return None, "重排未確認", {}, None


def observe_lobby(frame, engine, *, queue_mode="normal", after_result=False):
    """獨立版首頁、模式卡片與配對大廳只供畫面辨識。"""
    h,w = frame.shape[:2]
    is_ranked = (queue_mode == "ranked")
    result_page = normal_results(frame,engine,queue_mode=queue_mode)
    if result_page:
        return result_page
    dialog = frame[int(.445*h):int(.495*h),int(.402*w):int(.598*w)]
    if dialog.size and dialog.mean()<85:
        enlarged = cv2.resize(dialog,None,fx=2,fy=2)
        msg = "".join(normalize(t) for t,_,p in read_ocr(engine,enlarged) if p>.55)
        if not msg:
            msg = "".join(normalize(t) for t,_,p in read_ocr(engine,cv2.convertScaleAbs(dialog,alpha=1.7)) if p>.55)
        if msg and any(k in msg for k in ("否","準","組","房","回到")):
            print("[配對視窗]",msg)
        if sum(k in msg for k in ("準備","確認","房間","否決","回到","組隊"))>=3:
            return "TFT 配對逾時",[],{"返回組隊房間":(w//2,round(.516*h))},None
        # 深色通知框、金框按鈕和中央打勾圖示必須同時成立。
        button = cv2.resize(frame[int(.5*h):int(.534*h),int(.472*w):int(.528*w)],(144,48))
        b,g,r = cv2.split(button)
        light = (r>159)&(g>135)&(b>78)&(r>b)
        if (any(k in msg for k in ("準備","房間","否決","回到","組隊")) and
                light[14:34,60:84].sum()>30 and light[:6,:].sum()>120):
            return "TFT 配對逾時",[],{"返回組隊房間":(w//2,round(.516*h))},None
    modes = observe_mode_cards(frame, engine)
    if modes:
        return "TFT 模式選擇", [], modes, None
    texts, buttons, result, rank = scan_screen(frame, engine, button_labels=OBSERVATION_BUTTONS)
    if any("接受" in t or "配對" in t or "找到" in t or "再玩" in t or "完賽" in t for t in texts):
        print("[大廳辨識]",[t for t in texts if any(k in t for k in ("接受","配對","找到","對戰","對局","再玩","完賽","離開","繼續","拒絕","準備"))])
    menu = sorted(set(texts).intersection({"巡演收藏", "商店", "配置", "排行榜", "傳送意見回饋"}))
    if "接受" in buttons and any(any(k in t for k in ("對戰已找到","找到對戰","找到對局","配對成功","找到比賽","找到遊戲","對戰準備","找到一場","找到配對","已找到","找到對手","拒絕")) for t in texts):
        return "TFT 配對確認", menu, buttons, None
    bad_modes = ("一般", "雙人", "試煉") if is_ranked else ("積分", "雙人", "試煉")
    mode_kw = "積分" if is_ranked else "一般對"
    if result and ("再來一場" in buttons or "再玩一場" in buttons or "繼續" in buttons) and (
        rank or any(mode_kw in t for t in texts)
    ) and not any(bad in t for t in texts for bad in bad_modes):
        return "TFT 戰績",menu,buttons,rank
    for skip_lbl in ("跳過等待統計", "略過等待統計", "跳過等待結果"):
        if skip_lbl in buttons:
            return "TFT 戰績", menu, {"繼續": buttons[skip_lbl]}, rank
    # 升階遮罩沒有戰績頁標題，唯一的「繼續」在下方中央，而非右下角。
    if (is_ranked and after_result and not result and rank is None
            and not menu and set(buttons) == {"繼續"}):
        x, y = buttons["繼續"]
        conflicts = (*bad_modes, "配對", "拒絕", "取消", "購買", "付款", "連線失敗")
        if (.45*w <= x <= .55*w and .90*h <= y <= .99*h
                and not any(word in t for t in texts for word in conflicts)):
            return "TFT 積分升階", [], buttons, None
    if len(menu) >= 2 and "遊玩" not in buttons:
        h, w = frame.shape[:2]
        left, top = int(w * 0.8), int(h * 0.8)
        for text, box, score in read_ocr(engine, frame[top:, left:]):
            if normalize(text) == "遊玩" and score >= 0.70:
                x, y = box.reshape(-1, 2).mean(axis=0)
                buttons["遊玩"] = (left + int(x), top + int(y))
                break
    if result:
        page = "結算"
    elif "遊玩" in buttons and len(menu) >= 2:
        page = "TFT 首頁"
    elif buttons:
        page = "TFT 大廳"
    else:
        buttons = observe_normal_lobby(frame, engine, queue_mode=queue_mode)
        lobby_name = "TFT 積分對戰配對大廳" if is_ranked else "TFT 一般對戰配對大廳"
        page = lobby_name if buttons else "未辨識"
        if not buttons:
            h,w = frame.shape[:2]
            if _has_queue_timer(frame, engine):
                header = frame[:int(.08*h),:int(.22*w)] if is_ranked else frame[:int(.055*h),int(.03*w):int(.12*w)]
                timer_words = [
                    normalize(t).strip()
                    for scale in (1,2)
                    for t,_,p in read_ocr(engine,cv2.resize(header,None,fx=scale,fy=scale) if scale>1 else header)
                    if p >= (0.60 if is_ranked else 0.75)
                ]
                if is_ranked:
                    is_target_timer = (not any(b in w for w in timer_words for b in ("一般", "雙人", "試煉"))) and any(
                        "積分" in w or w in ("<分", "《分", "〈分", "分") or (w.endswith("分") and len(w) <= 3)
                        for w in timer_words
                    )
                else:
                    is_target_timer = any(w in ("一般對戰","一般對") for w in timer_words)
                q_page = "TFT 積分對戰配對中" if is_ranked else "TFT 一般對戰配對中"
                page = q_page if is_target_timer else "TFT 配對中"
    return page, menu, buttons, rank


def read_end_dialog(frame, engine):
    """出局灰幕：回傳 ({"現在離開": (x, y)} 或 {}, 名次或 None)。"""
    h,w = frame.shape[:2]
    x0,y0 = int(.33*w), int(.18*h)
    rows = [(normalize(t), box.reshape(-1,2).mean(0)+(x0,y0))
            for t,box,p in read_ocr(engine,frame[y0:int(.65*h),x0:int(.67*w)]) if p>=.70]
    texts = [t for t,_ in rows]
    rank = parse_rank(texts)
    if rank or any("完賽成績" in t or "繼續觀看" in t for t in texts):
        for t,(x,y) in rows:
            if t in ("現在離開","立即離開","立刻離開") and .43<x/w<.57 and .35<y/h<.60:
                return {"現在離開":(round(float(x)),round(float(y)))}, rank
    return {}, None


def end_dialog(frame, engine):
    return read_end_dialog(frame, engine)[0]


class NormalSession:
    """只接受出自已辨識頁面的操作，連戰途中仍需符合指定的配對模式。"""
    def __init__(self, queue_mode: str = "normal"):
        self.queue_mode = "ranked" if str(queue_mode).lower() == "ranked" else "normal"
        self.state = 'init'
        self.last = None
        self.until = 0.
        self.games = 0
        self.prev_label = None
        self.attempts = 0
        self.after_result = False
        self.missed_frames = 0
        self.awaiting_match = False
        self.recovery_at = 0.
        self.unknown_since = None
        self.unknown_count = 0
        self.last_probe_log = None
        self.next_refresh = None
        self.last_result_at = None

    def observe_progress(self, page, now):
        """只追蹤已開局後的漏讀，排隊、接受、切出與新回合不能累積。"""
        if self.probe_result() and page in ("TFT 戰績", "TFT 積分戰績", "TFT 一般戰績"):
            # 第一幀補讀成功後，等名次和第二幀的期間也要走相同辨識路徑。
            return
        if (self.state != "match" or self.after_result
                or page not in ("未辨識", "結算", "TFT 大廳", "結算或等待載入", "讀取中止")):
            self.unknown_since = self.last_probe_log = self.next_refresh = None
            self.unknown_count = 0
            return
        if self.unknown_since is None:
            self.unknown_since = now
            self.next_refresh = now + 60.
        self.unknown_count += 1
        self.last = None
        if self.unknown_count == 2 or (self.last_probe_log is not None and now-self.last_probe_log >= 30):
            self.last_probe_log = now
            print(f"[續排補讀] 第{self.games}場 {page} 連續={self.unknown_count} "
                  f"已等={now-self.unknown_since:.1f}s，重新確認戰績與重排鍵", flush=True)
        if self.probe_result() and now >= self.next_refresh:
            self.next_refresh = now + 120.
            print(f"[續排恢復] 第{self.games}場 持續未辨識 {now-self.unknown_since:.1f}s，重建辨識程序", flush=True)
            return True

    def probe_result(self):
        return self.state == "match" and not self.after_result and self.unknown_count >= 2

    def pending_replay(self, bounds, now):
        """只有已通過名次等待、同視窗的一般戰績第一幀才可走快速複讀。"""
        return bool(self.last and bounds and self.last_result_at is not None
                    and 0 <= now - self.last_result_at < 5 and now >= self.until
                    and self.last[0] in (("TFT 戰績", "再來一場"), ("TFT 戰績", "再玩一場"))
                    and self.last[3] == bounds)

    def _recovering(self):
        # 「開始」和「再來一場」也會進入 queued，只有已送出「接受」才可補接。
        return self.state == "queued" and self.awaiting_match and not self.after_result

    @staticmethod
    def _end_button(page, buttons, bounds):
        if not bounds or len(buttons) != 1:
            return None
        label, (x, y) = next(iter(buttons.items()))
        w, h = bounds.get("width", 0), bounds.get("height", 0)
        if page.endswith("戰績") and label in ("再來一場", "再玩一場"):
            if .76*w <= x < w and .85*h <= y < h:
                return label
        if page == "TFT 完賽" and label == "現在離開":
            if .43*w < x < .57*w and .35*h < y < .60*h:
                return label

    def arm(self, page, buttons, bounds, now):
        # 回合與按鈕共用主迴圈切出、停止、等待名次時清除的前幀，不能跨頁互證。
        if self.last and self.last[0] == "回合":
            self.last = None
        if page == "未辨識" and not buttons:
            # 容許單幀漏讀，不能拿卡住前的舊按鈕確認新的畫面。
            self.missed_frames += 1
            if self._recovering() or self.missed_frames > 1 or (self.last and self.last[0] == "TFT 積分升階"):
                self.last = None
            return
        self.missed_frames = 0
        is_ranked = (self.queue_mode == "ranked")
        target_q_page = "TFT 積分對戰配對中" if is_ranked else "TFT 一般對戰配對中"
        target_lobby = "TFT 積分對戰配對大廳" if is_ranked else "TFT 一般對戰配對大廳"
        target_mode_btn = "積分" if is_ranked else "一般"
        if is_ranked and "積分對戰" in buttons:
            target_mode_btn = "積分對戰"
        target_result = "TFT 積分戰績" if is_ranked else "TFT 一般戰績"
        if (page.endswith(("配對中", "配對大廳"))
                or (page.endswith("戰績") and page not in ("TFT 戰績", target_result))
                or page in ("TFT 首頁", "TFT 模式選擇", "TFT 配對逾時")):
            self.awaiting_match = False
        if page == target_q_page:
            self.state = "queued"
            self.after_result = False
            self.last = None
            return
        if page == "TFT 配對中" or (page.endswith("配對中") and page != target_q_page):
            if self.state == "init":
                self.state = "menu"
            self.last = None
            return
        if page == "TFT 模式選擇" and target_mode_btn not in buttons:
            if self.state == "init":
                self.state = "menu"
        if page.endswith("配對大廳") and page != target_lobby:
            if self.state == "init":
                self.state = "menu"
        label = {"TFT 首頁":"遊玩", "TFT 模式選擇":target_mode_btn, target_lobby:"開始",
                 "TFT 配對逾時":"返回組隊房間"}.get(page)
        if page=="TFT 配對確認" and self.state in ("queued","init"):
            label = "接受"
        if page == target_result:
            label = "再來一場" if "再來一場" in buttons else "再玩一場"
        if page=="TFT 完賽" and self.state in ("init","match","end"):
            label = "現在離開"
        if (page == "TFT 積分升階" and is_ranked and self.after_result
                and self.state in ("match", "end") and set(buttons) == {"繼續"}):
            label = "繼續"
        if page=="TFT 戰績" and (self.state in ("init","match","end") or self.after_result):
            label = "繼續" if "繼續" in buttons else ("再來一場" if "再來一場" in buttons else "再玩一場")
        recovery = self._recovering() and page in ("TFT 戰績", target_result, "TFT 完賽")
        if recovery:
            label = self._end_button(page, buttons, bounds)
            if now - self.recovery_at > 5:
                self.last = None
            self.recovery_at = now
        if not label or label not in buttons or not bounds:
            self.last = None
            return
        x,y = buttons[label]
        if label in ("再來一場", "再玩一場"):
            # 不能讓前一頁或卡住前的舊讀值當成第二次確認。
            if self.last_result_at is None or now-self.last_result_at > 5:
                self.last = None
            self.last_result_at = now
        # 升階和戰績都可能有「繼續」，兩頁不能互相確認。
        key = page if label == "繼續" else label
        if recovery or label in ("再來一場", "再玩一場"):
            key = (page, label)
        previous,self.last = self.last,(key,x,y,bounds)
        if not previous or now<self.until:
            return
        old,u,v,b = previous
        if key==old and bounds==b and abs(x-u)<12 and abs(y-v)<12:
            if recovery:
                print(f"[續排] 接受後未記錄開局，兩幀確認 {page} {label}")
            return label,x,y

    def sent(self,label,now):
        self.last = None
        self.awaiting_match = label == "接受"
        if label in ("現在離開", "繼續", "再來一場", "再玩一場"):
            self.after_result = True
        elif label == "接受":
            self.after_result = False
        self.attempts = self.attempts+1 if label==self.prev_label else 1
        self.prev_label = label
        self.until = now + (30 if self.attempts>=3 else 4 if label=="開始" else 1.2)
        if label in ("開始","再來一場","再玩一場","接受"):
            self.state = "queued"
        elif label in ("遊玩","一般","積分","積分對戰"):
            self.state = "menu"
        elif label in ("現在離開","繼續"):
            self.state = "end"

    def stage(self,stage):
        previous, self.last = self.last, None
        if not re.fullmatch(r"[1-9]-[1-7]", str(stage)):
            return None
        if self.state == "queued" and not stage.startswith("1-"):
            if not self._recovering():
                return None
            now = time.monotonic()
            if not previous or previous[:2] != ("回合", stage) or now - previous[2] > 5:
                self.last = ("回合", stage, now)
                return None
            print(f"[續排] 接受後兩幀確認 {stage}，中途接管")
        if self.state in ("queued", "init"):
            self.state = "match"
            self.awaiting_match = False
            self.after_result = False
            self.games += 1
            return "new"
        return "active" if self.state=="match" else None


class AutoQueueManager:
    def __init__(self):
        self.match_seen = False
        self.result_reported = False
        self.last_click = 0.0
        self.in_lobby = False
        self.buttons = {}

    def mark_match_started(self):
        if not self.in_lobby and not self.match_seen:
            self.match_seen = True
            self.result_reported = False

    def update(self, frame, engine, has_game_objs, click, mon_left, mon_top,
               scr_w, scr_h, allow_click=False):
        texts, buttons, result, rank = scan_screen(frame, engine)
        self.buttons = buttons
        lobby_buttons = ("立刻離開", "立即離開", "再來一場", "再玩一場", "尋找對戰", "接受", "繼續")
        recognized_lobby = result or any(label in buttons for label in lobby_buttons)
        if recognized_lobby:
            self.in_lobby = True
        elif has_game_objs:
            self.in_lobby = False

        ended = bool(self.match_seen and result and rank is not None and not self.result_reported)
        if ended:
            self.result_reported = True
            self.match_seen = False
        bonus = RANK_REWARDS[rank] if ended else 0.0
        message = f"辨識結算名次：第 {rank} 名" if ended else ""

        # 若已進入一局，先取得可信名次，才允許離開結果頁。
        waiting_for_rank = self.match_seen and result and rank is None
        if waiting_for_rank:
            message = "結算畫面尚未辨識出名次，等待再次辨識"
        if allow_click and not waiting_for_rank and time.monotonic() - self.last_click >= 2.5:
            for label in lobby_buttons:
                if label in buttons:
                    x, y = buttons[label]
                    click(mon_left + x, mon_top + y)
                    self.last_click = time.monotonic()
                    message = f"{message}｜點擊 {label}" if message else f"點擊 {label}"
                    break
        return self.in_lobby, ended, bonus, message


def print_scan(frame, engine):
    texts, buttons, result, rank = scan_screen(frame, engine, button_labels=OBSERVATION_BUTTONS)
    print(f"文字：{texts}\n按鈕：{buttons}\n結算：{result}｜名次：{rank}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="TFT 大廳、結算 OCR 掃描測試")
    parser.add_argument("--image", type=Path, help="辨識既有截圖")
    parser.add_argument("--once", action="store_true", help="僅掃描一次")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    engine = load_ocr_engine(args.device)
    if engine is None:
        parser.exit(1, "RapidOCR 未安裝或無法載入。\n")
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"無法讀取截圖 {args.image}")
        print_scan(frame, engine)
        return
    print("只讀取畫面，Ctrl+C 結束")
    try:
        with mss.MSS() as sct:
            monitor = select_monitor(sct)
            while True:
                frame = cv2.cvtColor(np.array(sct.grab(monitor)), cv2.COLOR_BGRA2BGR)
                print_scan(frame, engine)
                if args.once:
                    break
                time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
