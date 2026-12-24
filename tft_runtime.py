"""專案內獨立 CUDA / OCR 套件的載入與運算裝置選擇。"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

for folder in (BASE_DIR / ".cuda", BASE_DIR / ".onnx_gpu"):
    if folder.is_dir():
        sys.path.insert(0, str(folder))
if (BASE_DIR / ".deps").is_dir():
    sys.path.append(str(BASE_DIR / ".deps"))


def resolve_device(requested="cuda"):
    import torch

    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 無法使用，請確認專案 CUDA PyTorch 與 NVIDIA 驅動。可用 --device cpu 診斷。")
    return "cuda:0"
