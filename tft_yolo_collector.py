import ctypes
import time
from pathlib import Path

import cv2
import mss
import numpy as np
import yaml
from tft_auto_queue import select_monitor

try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

SAVE_DIR = Path("tft_yolo_dataset/raw_images")
CLASSES_FILE = Path("tft_yolo_dataset/classes.txt")
CLASSES = [
    "loot_orb",
    "my_unit",
    "enemy_unit",
    "carousel_unit",
    "item_component",
    "augment_card",
]

VK_F8 = 0x77  # 手動立刻截圖（看到法球、海克斯、選秀、偵察對手時多按）
VK_F9 = 0x78  # 停止收集

AUTO_INTERVAL = 5.0  # 每 5 秒自動截一張（畫面有明顯變化才存）
OUT_SIZE = (1280, 720)


def key_pressed(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    classes = CLASSES
    data_file = CLASSES_FILE.parent / "data.yaml"
    if data_file.exists():
        names = yaml.safe_load(data_file.read_text(encoding="utf-8"))["names"]
        classes = [names[index] for index in sorted(names)] if isinstance(names, dict) else names
    CLASSES_FILE.write_text("\n".join(classes) + "\n", encoding="utf-8")

    existing = list(SAVE_DIR.glob("tft_*.jpg"))
    count = len(existing)
    last_auto_time = 0.0
    last_f8_time = 0.0
    last_small = None

    print("=== TFT YOLO 資料收集器已啟動 ===")
    print(f"圖片存檔位置：{SAVE_DIR.resolve()}")
    print("操作說明：")
    print("  - 背景每 5 秒自動截圖（畫面沒動會自動跳過）")
    print("  - 按 [F8] 立刻手動抓拍（遇到掉球、海克斯三選一、選秀、切對手棋盤時多按幾下）")
    print("  - 按 [F9] 或 Ctrl+C 結束收集")
    print("建議目標：累積 100 ~ 150 張即可開始標註訓練。")

    try:
        with mss.MSS() as sct:
            monitor = select_monitor(sct)
            while True:
                if key_pressed(VK_F9):
                    print("\n偵測到 F9，結束收集。")
                    break

                now = time.time()
                manual = key_pressed(VK_F8) and (now - last_f8_time > 0.6)
                auto_due = (now - last_auto_time) >= AUTO_INTERVAL

                if manual or auto_due:
                    raw = np.array(sct.grab(monitor))
                    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                    resized = cv2.resize(frame, OUT_SIZE, interpolation=cv2.INTER_AREA)
                    small = cv2.resize(resized, (160, 90))

                    changed = True
                    if not manual and last_small is not None:
                        diff = float(np.mean(np.abs(small.astype(np.float32) - last_small.astype(np.float32))))
                        changed = diff > 6.0

                    if manual or changed:
                        count += 1
                        tag = "manual" if manual else "auto"
                        out_path = SAVE_DIR / f"tft_{count:04d}_{tag}.jpg"
                        cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        last_small = small
                        print(f"[已存第 {count:03d} 張] {out_path.name}")

                    if manual:
                        last_f8_time = now
                    else:
                        last_auto_time = now

                time.sleep(0.08)
    except KeyboardInterrupt:
        print("\n使用者中斷收集。")
    finally:
        print(f"本次收集完成，資料夾內目前共有 {count} 張圖片。")


if __name__ == "__main__":
    main()
