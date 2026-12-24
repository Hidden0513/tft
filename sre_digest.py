"""零額度本地日誌巡檢器：將實戰長日誌壓縮成 <25 行異常工單，供 Antigravity 低耗額度檢修。"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
TICKET_PATH = REPORT_DIR / "sre_ticket.md"


def latest_log(pattern: str) -> Path | None:
    files = sorted(BASE_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def analyze_agent_log(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    matches: list[str] = []
    tracebacks: list[str] = []
    board_fails = Counter()
    verify_fails = Counter()
    sell_miss = 0
    skip_reasons = Counter()
    aug_miss = 0
    unrec_after_end = 0
    after_end = False
    requeued = 0

    for i, line in enumerate(lines):
        if "Traceback (most recent call last):" in line:
            snippet = " | ".join(l.strip() for l in lines[i : min(len(lines), i + 6)])
            tracebacks.append(snippet[:220])
        elif line.startswith("[學習]") and "結算" in line:
            matches.append(line)
            after_end = True
            unrec_after_end = 0
        elif after_end and "[觀察] 未辨識" in line:
            unrec_after_end += 1
        elif "已送出 再來一場" in line or "已送出 開始" in line:
            if after_end:
                requeued += 1
                after_end = False
        elif "變化符合=False" in line:
            m = re.search(r"\('([A-Z_]+)'", line)
            board_fails[m.group(1) if m else "OTHER"] += 1
        elif "畫面符合=False" in line:
            m = re.search(r"\[驗證\]\s+([A-Z0-9_]+)", line)
            verify_fails[m.group(1) if m else "OTHER"] += 1
        elif "本格身分無法重認" in line:
            sell_miss += 1
        elif line.startswith("[略過]"):
            m = re.search(r"\[略過\]\s+\S+\s+([A-Z0-9_]+)", line)
            skip_reasons[m.group(1) if m else "OTHER"] += 1
        elif "[海克斯] 未命中攻略表" in line:
            aug_miss += 1

    issues: list[tuple[int, str, str]] = []
    if tracebacks:
        issues.append((100, "程式崩潰 Traceback", f"pc_tft_fly_v3_yolo.py（{len(tracebacks)} 次）：{tracebacks[0]}"))
    if after_end and unrec_after_end >= 12:
        issues.append((90, "完賽後未自動續排", f"tft_auto_queue.py / pc_tft_fly_v3_yolo.py（完賽後連續未辨識 {unrec_after_end} 次）"))
    for k, v in skip_reasons.items():
        if v >= 2:
            issues.append((80, f"送出檢查攔截 {k} ({v} 次)", "pc_tft_fly_v3_yolo.py（檢查 stable/dt/fg 條件）"))
    for k, v in board_fails.items():
        if v >= 3:
            issues.append((70, f"棋盤執行失敗 {k} ({v} 次)", "tft_board.py / pc_tft_fly_v3_yolo.py"))
    for k, v in verify_fails.items():
        if v >= 3:
            issues.append((65, f"經濟動作驗證失敗 {k} ({v} 次)", "pc_tft_fly_v3_yolo.py"))
    if sell_miss >= 3:
        issues.append((60, f"備戰賣出無法重認 ({sell_miss} 次)", "tft_board.py / pc_tft_fly_v3_yolo.py"))
    if aug_miss >= 2:
        issues.append((50, f"海克斯 OCR 漏讀未命中 ({aug_miss} 次)", "pc_tft_fly_v3_yolo.py / tft_strategy.py"))

    issues.sort(key=lambda x: x[0], reverse=True)
    return {
        "file": path.name,
        "total_lines": len(lines),
        "matches": matches,
        "requeued": requeued,
        "issues": issues,
        "board_fails": dict(board_fails),
        "verify_fails": dict(verify_fails),
        "sell_miss": sell_miss,
        "aug_miss": aug_miss,
    }


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = latest_log("pc_tft_fly_v3_yolo.*.log")
    if log_path is None:
        print("NEED_SRE=NO (尚無實戰日誌)")
        return 0

    res = analyze_agent_log(log_path)
    need_sre = bool(res["issues"])
    lines = [
        f"# SRE 異常摘要工單（來源：{res['file']}，原始 {res['total_lines']} 行）",
        f"- **NEED_SRE**: {'YES' if need_sre else 'NO'}",
        f"- **對局結算**: {len(res['matches'])} 場（自動續排成功 {res['requeued']} 次）",
    ]
    for m in res["matches"][-3:]:
        lines.append(f"  - {m}")
    lines.append(
        f"- **技術統計**: 棋盤失敗={res['board_fails']} | 經濟驗證失敗={res['verify_fails']} | 賣出重認失敗={res['sell_miss']} | 海克斯漏讀={res['aug_miss']}"
    )
    if res["issues"]:
        lines.append("\n## 優先處理清單（每次僅修第 1 項）")
        for idx, (_, title, hint) in enumerate(res["issues"][:5], 1):
            lines.append(f"{idx}. **{title}** → 相關檔案：`{hint}`")
    else:
        lines.append("\n## 結論\n本場無顯著技術故障（若名次不佳屬果蠅策略學習階段，請勿介入修改大腦或規則）。")

    TICKET_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"NEED_SRE={'YES' if need_sre else 'NO'} | 已產生 {TICKET_PATH.name}（異常數={len(res['issues'])}）")
    if res["issues"]:
        print(f"TOP_ISSUE: {res['issues'][0][1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())