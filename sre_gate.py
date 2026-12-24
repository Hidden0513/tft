"""Git 原子回滾與安全 Push 閘門：保護果蠅大腦不被 SRE 改動，並確保壞程式絕不進版控。"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
PY = sys.executable

# 嚴格紅線：Antigravity SRE 絕不可觸碰的大腦與策略檔案
RED_LINE_FILES = {
    "tft_commander.py",
    "tft_evaluator.py",
    "tft_sim_trainer.py",
    "choko_s19_source.json",
    "choko_meta.json",
}
# 權重檔由果蠅實戰/重訓更新，SRE 回滾時不覆蓋它們
WEIGHT_FILES = {"commander_best.npz", "commander_best.json", "runs/tft_yolo/weights/best.pt"}
MAX_FILE_MB = 50.0


def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=BASE_DIR, text=True, encoding="utf-8", errors="replace", capture_output=True, check=check)


def is_git_repo() -> bool:
    return (BASE_DIR / ".git").exists()


def changed_files() -> list[str]:
    if not is_git_repo():
        return []
    r = run(["git", "status", "--porcelain"])
    out = []
    for line in r.stdout.splitlines():
        if len(line) >= 4:
            fn = line[3:].strip().strip('"')
            if " -> " in fn:
                fn = fn.split(" -> ")[-1].strip('"')
            out.append(fn.replace("\\", "/"))
    return out


def rollback_code_changes() -> None:
    if not is_git_repo():
        return
    tracked = run(["git", "diff", "--name-only"]).stdout.splitlines()
    to_revert = [f.strip() for f in tracked if f.strip() and f.strip().replace("\\", "/") not in WEIGHT_FILES]
    if to_revert:
        run(["git", "checkout", "--", *to_revert])
        print(f"[ROLLBACK] 已自動還原未通過驗收的程式碼：{to_revert}")


def run_checks(*, allow_brain: bool = False) -> tuple[bool, str]:
    files = changed_files()
    if not allow_brain:
        violated = [f for f in files if f in RED_LINE_FILES]
        if violated:
            return False, f"違反紅線規範：SRE 禁止修改大腦/策略檔 {violated}"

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

    # 3. 檢查檔案大小（避免誤推超大型檔導致 GitHub 拒絕）
    for f in files:
        fp = BASE_DIR / f
        if fp.exists() and fp.is_file():
            mb = fp.stat().st_size / (1024 * 1024)
            if mb > MAX_FILE_MB:
                return False, f"檔案 {f} 過大 ({mb:.1f} MB > {MAX_FILE_MB} MB)，請加入 .gitignore"

    return True, "語法、紅線與單元測試全部通過"


def has_remote_origin() -> bool:
    r = run(["git", "remote"])
    return "origin" in [x.strip() for x in r.stdout.splitlines()]


def do_commit_and_push(msg: str, *, include_weights: bool, do_push: bool) -> int:
    if not is_git_repo():
        print("[WARN] 尚未初始化 Git 倉庫，跳過 commit/push（請先執行 git init 與 git remote add origin）。")
        return 0
    files = changed_files()
    to_stage = [f for f in files if include_weights or f not in WEIGHT_FILES]
    if not to_stage:
        print("[GIT] 工作區乾淨，沒有需要提交的新改動。")
        return 0

    run(["git", "add", "--", *to_stage])
    r_c = run(["git", "commit", "-m", msg])
    if r_c.returncode != 0:
        print(f"[GIT] commit 結果：{r_c.stdout.strip()} {r_c.stderr.strip()}")
        return 0
    print(f"[GIT] 已建立提交：{msg}（共 {len(to_stage)} 檔）")

    if do_push:
        if not has_remote_origin():
            print("[GIT] 尚未設定 origin 遠端倉庫，已留在本地提交。")
            return 0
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
    ap = argparse.ArgumentParser(description="TFT-FLYLOCK Git 原子驗收與安全 Push 閘門")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Antigravity SRE 專用：驗收+失敗回滾+可選安全 push")
    p_ver.add_argument("--push", action="store_true", help="驗收通過後自動 commit 並 push")
    p_ver.add_argument("--msg", default="sre: auto-fix verified by sre_gate", help="提交訊息")
    p_ver.add_argument("--allow-brain", action="store_true", help="允許包含大腦檔改動（僅限人工使用）")

    p_all = sub.add_parser("push-all", help="使用者專用：驗收並推送程式碼+最新訓練權重給朋友")
    p_all.add_argument("--msg", default="chore: sync latest code and trained brain weights", help="提交訊息")

    args = ap.parse_args()
    if args.cmd == "verify":
        ok, detail = run_checks(allow_brain=args.allow_brain)
        if not ok:
            print(f"[FAIL] {detail}")
            if not args.allow_brain:
                rollback_code_changes()
            return 1
        print(f"[PASS] {detail}")
        if args.push:
            return do_commit_and_push(args.msg, include_weights=False, do_push=True)
        return 0

    if args.cmd == "push-all":
        ok, detail = run_checks(allow_brain=True)
        if not ok:
            print(f"[FAIL] {detail}")
            return 1
        print(f"[PASS] {detail}")
        return do_commit_and_push(args.msg, include_weights=True, do_push=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())