"""驗證專案，按需提交程式與權重。驗收失敗保留現場。"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
PY = sys.executable


def is_weight(path: str) -> bool:
    file = Path(path)
    return file.name.lower() == "commander_best.json" or file.suffix.lower() in {
        ".npz", ".npy", ".pt", ".pth", ".onnx", ".safetensors", ".ckpt",
    }


def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=BASE_DIR, text=True, encoding="utf-8", errors="replace", capture_output=True, check=check)


def is_git_repo() -> bool:
    return (BASE_DIR / ".git").exists()


def changed_files() -> list[str]:
    if not is_git_repo():
        return []
    r = run(["git", "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"], check=True)
    return [entry[3:] for entry in r.stdout.split("\0") if entry]


def run_checks() -> tuple[bool, str]:
    # 1. 檢查所有 .py 語法（防額度斷線造成半截語法錯誤）
    py_files = [str(p.relative_to(BASE_DIR)) for p in BASE_DIR.glob("*.py") if not p.name.startswith("_")]
    r_comp = run([PY, "-X", "utf8", "-m", "py_compile", *py_files])
    if r_comp.returncode != 0:
        return False, f"Python 語法檢查失敗：\n{r_comp.stderr or r_comp.stdout}"

    # 2. 執行全部單元測試
    r_test = run([PY, "-X", "utf8", "-m", "unittest", "discover"])
    if r_test.returncode != 0:
        tail = "\n".join((r_test.stderr or r_test.stdout).splitlines()[-20:])
        return False, f"單元測試失敗：\n{tail}"

    counts = [line for line in r_test.stderr.splitlines() if line.startswith("Ran ")]
    return True, "語法與單元測試通過 " + " ".join(counts)


def has_remote_origin() -> bool:
    r = run(["git", "remote"])
    return "origin" in [x.strip() for x in r.stdout.splitlines()]


def do_commit_and_push(msg: str, *, include_weights: bool, do_push: bool) -> int:
    if not is_git_repo():
        print("[GIT] 找不到 Git 倉庫。")
        return 1
    files = [f for f in changed_files() if include_weights or not is_weight(f)]
    if not files:
        print("[GIT] 本次選取範圍沒有新改動。")
        return 0

    # 加入現存檔案。commit --only 會讀取指定路徑的工作樹並處理刪除，
    # 不會把先前已暫存的其他權重一起帶入提交。
    git = ["git", "--literal-pathspecs"]
    new_files = [f for f in files if (BASE_DIR / f).exists()]
    if new_files:
        added = run([*git, "add", "--", *new_files])
        if added.returncode:
            print(f"[GIT] add 失敗：{added.stderr.strip()}")
            return 1
    committed = run([*git, "commit", "--only", "-m", msg, "--", *files])
    if committed.returncode:
        print(f"[GIT] commit 失敗：{committed.stdout.strip()} {committed.stderr.strip()}")
        return 1
    print(f"[GIT] 已建立提交：{msg}（共 {len(files)} 檔）")

    if do_push:
        if not has_remote_origin():
            print("[GIT] 尚未設定 origin 遠端倉庫，已留在本地提交。")
            return 1
        r_p = run(["git", "push"])
        if r_p.returncode != 0:
            # 若首次尚未設定 upstream，嘗試自動推目前分支
            br = run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() or "main"
            r_p = run(["git", "push", "-u", "origin", br])
        if r_p.returncode == 0:
            print("[GIT] 已安全 push 至遠端 GitHub！")
        else:
            print(f"[GIT] push 失敗（本地提交已保留）：{r_p.stderr.strip()}")
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TFT-FLYLOCK 專案驗收與推送")
    sub = ap.add_subparsers(dest="cmd", required=True)
    verify = sub.add_parser("verify", help="檢查語法與測試，失敗時保留修改")
    verify.add_argument("--push", action="store_true", help="通過後提交並推送")
    verify.add_argument("--include-weights", action="store_true", help="推送時包含 Git 可見的權重")
    verify.add_argument("--msg", default="chore: verified project update", help="提交訊息")
    verify.add_argument("--allow-brain", action="store_true", help=argparse.SUPPRESS)  # 舊指令相容
    push = sub.add_parser("push-all", help="驗收並推送程式與 Git 可見的權重")
    push.add_argument("--msg", default="chore: sync code and trained weights", help="提交訊息")
    args = ap.parse_args()
    ok, detail = run_checks()
    if not ok:
        print(f"[FAIL] {detail}")
        return 1
    print(f"[PASS] {detail}")
    if args.cmd == "push-all" or args.push:
        return do_commit_and_push(args.msg, include_weights=args.cmd == "push-all" or args.include_weights, do_push=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
