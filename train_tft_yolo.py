import argparse
from pathlib import Path
from tft_runtime import resolve_device
import torch
import yaml
from ultralytics import YOLO

def prepare_data_yaml(dataset_dir: Path) -> Path:
    raw_yaml = dataset_dir / "data.yaml"
    if not raw_yaml.exists():
        raise FileNotFoundError(f"找不到 {raw_yaml}，請確認壓縮檔已解壓到此資料夾")

    with open(raw_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 自動修正 Roboflow 匯出時常見的 ../ 路徑問題
    cfg["path"] = str(dataset_dir.resolve())
    for split, folder in [
        ("train", "train/images"),
        ("val", "valid/images"),
        ("test", "test/images"),
    ]:
        if (dataset_dir / folder).exists():
            cfg[split] = folder

    fixed_yaml = dataset_dir / "data_fixed.yaml"
    with open(fixed_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print("偵測類別：", cfg.get("names"))
    return fixed_yaml

def main():
    parser = argparse.ArgumentParser(description="TFT YOLO 訓練")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir / "tft_yolo_dataset"
    data_yaml = prepare_data_yaml(dataset_dir)

    device = resolve_device(args.device)
    use_gpu = device != "cpu"
    print(f"使用裝置：{'GPU (' + torch.cuda.get_device_name(0) + ')' if use_gpu else 'CPU'}")

    model = YOLO(str(base_dir / "yolov8n.pt"))
    model.train(
        data=str(data_yaml),
        epochs=60,
        imgsz=640,
        batch=8,
        device=device,
        workers=0,
        project=str(base_dir / "runs"),
        name="tft_yolo",
        exist_ok=True,
    )

    best_pt = base_dir / "runs" / "tft_yolo" / "weights" / "best.pt"
    print("\n=== 訓練完成 ===")
    print("模型位置：", best_pt)
    print("檔案存在：", best_pt.exists())

if __name__ == "__main__":
    main()
