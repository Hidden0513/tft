"""專案內獨立 CUDA / OCR 套件的載入與運算裝置選擇。

內嵌的 .cuda / .onnx_gpu / .deps 是針對特定 CPython 版本編譯的（目前為 cp312）。
若直譯器版本不符就硬塞進 sys.path，會遮蔽系統已安裝的相容套件並在載入 DLL 時崩潰，
因此先讀各資料夾內 *.dist-info/WHEEL 的 Tag，只掛載與目前直譯器 ABI 相容的資料夾。
"""
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EMBEDDED = (".cuda", ".onnx_gpu", ".deps")
MOUNTED = []   # 已掛載的內嵌資料夾名稱
SKIPPED = {}   # 因 ABI 不符而略過的資料夾 -> 原因

_TAG = re.compile(r"^Tag:\s*(\S+)", re.M)


def wheel_tags(folder):
    tags = set()
    for wheel in Path(folder).glob("*.dist-info/WHEEL"):
        try:
            tags.update(_TAG.findall(wheel.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            pass
    return tags


def tag_compatible(tag, version=None):
    """判斷單一 wheel tag（python-abi-platform）能否在指定 CPython 版本載入。"""
    major, minor = version or sys.version_info[:2]
    parts = tag.split("-")
    if len(parts) != 3:
        return True
    python, abi, _ = parts
    match = re.fullmatch(r"cp(\d)(\d+)", python)
    if not match:
        return True  # py3-none-any 之類純 Python 套件
    want = (int(match.group(1)), int(match.group(2)))
    if abi == "abi3":
        return want[0] == major and want[1] <= minor
    return want == (major, minor)


def folder_compatible(folder, version=None):
    """回傳 (是否相容, 不相容的 tag 清單)；只要有一個二進位套件不相容就整包略過。"""
    bad = sorted(tag for tag in wheel_tags(folder) if not tag_compatible(tag, version))
    return not bad, bad


def mount(base_dir=BASE_DIR, version=None, path=None):
    path = sys.path if path is None else path
    mounted, skipped = [], {}
    for name in EMBEDDED:
        folder = Path(base_dir) / name
        if not folder.is_dir():
            continue
        ok, bad = folder_compatible(folder, version)
        if not ok:
            skipped[name] = ", ".join(bad[:3])
            continue
        if str(folder) in path:
            mounted.append(name)
            continue
        # CUDA 版 torch / onnxruntime-gpu 必須優先；其他相依套件放最後當備援。
        if name == ".deps":
            path.append(str(folder))
        else:
            path.insert(0, str(folder))
        mounted.append(name)
    return mounted, skipped


MOUNTED[:], _skipped = mount()
SKIPPED.update(_skipped)


def describe():
    version = ".".join(map(str, sys.version_info[:3]))
    text = f"Python {version} | 內嵌套件 {', '.join(MOUNTED) or '無'}"
    if SKIPPED:
        text += " | 版本不符略過 " + "; ".join(f"{k}({v})" for k, v in SKIPPED.items())
    return text


def resolve_device(requested="cuda"):
    import torch

    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 無法使用，請確認專案 CUDA PyTorch 與 NVIDIA 驅動。可用 --device cpu 診斷。"
                           f"（{describe()}）")
    return "cuda:0"


def probe(device="cuda"):
    """供 Start-Normal.ps1 驗證直譯器：能載入全部必要套件才回傳 0。"""
    import importlib

    missing = []
    for module in ("numpy", "cv2", "mss", "psutil", "requests", "torch", "ultralytics"):
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - 回報任何載入失敗
            missing.append(f"{module}: {type(exc).__name__}: {str(exc)[:80]}")
    ocr = "缺少"
    try:
        import onnxruntime as ort
        importlib.import_module("rapidocr_onnxruntime")
        ocr = "GPU" if "CUDAExecutionProvider" in ort.get_available_providers() else "CPU"
    except Exception as exc:  # noqa: BLE001
        missing.append(f"rapidocr_onnxruntime: {type(exc).__name__}: {str(exc)[:80]}")
    gpu = "?"
    if not any(item.startswith("torch") for item in missing):
        try:
            gpu = resolve_device(device)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"cuda: {str(exc)[:80]}")
    print(f"{describe()} | torch裝置 {gpu} | OCR {ocr}")
    for item in missing:
        print("  缺少/失敗 " + item)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(probe(sys.argv[1] if len(sys.argv) > 1 else "cuda"))
