#!/usr/bin/env python3
"""Unattended local auto-improvement orchestrator for TFT auto-exp.

Supports two modes:
1. Pure offline loop (default): eval_gate -> primary/Codex edit -> eval_gate -> commit/push or rollback.
2. Full-auto serial live-ranked loop (`--live-ranked`):
   a) Stage 1 (offline baseline): eval_gate.py verifies tests + anti-cheat.
   b) Stage 2 (live ranked sampling): launches Start-Ranked.cmd, monitors log until
      `--live-games` completed matches or `--live-timeout-min`, cleanly stops live python
      processes and verifies log file unlock.
   c) Stage 3 (evidence-driven fix): feeds fresh live log summary + debug_snapshots/
      to primary CLI (or Codex after 2 consecutive failures) for ONE targeted edit.
   d) Stage 4 (offline verify & commit): re-runs eval_gate.py; accepts iff tests pass +
      anti-cheat passes + free_mode avg_rank did not regress. Commits + pushes or rolls back.

Mutual exclusion guarantees:
- NEVER edits code or runs git rollback while a live ranked agent is running.
- NEVER starts Start-Ranked.cmd while working tree is dirty or another agent is running.
- Refuses to run on `main`/`master`; requires branch `auto-exp`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import glob
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports" / "auto_exp"
HISTORY_FILE = REPORTS_DIR / "history.jsonl"
PHASE_LOCK_FILE = REPORTS_DIR / "phase.lock"
HANDOFF_FILE = REPO_ROOT / "HANDOFF.md"
EVAL_GATE_SCRIPT = REPO_ROOT / "scripts" / "eval_gate.py"
START_RANKED_CMD = REPO_ROOT / "Start-Ranked.cmd"
START_RANKED_PS1 = REPO_ROOT / "Start-Ranked.ps1"
AGENTAPI_DEFAULT_BAT = Path(r"C:\Users\Admin\.gemini\antigravity\bin\agentapi.bat")
TZ_TW = timezone(timedelta(hours=8))

MATCH_SETTLED_RE = re.compile(r"\[學習\]\s*第\s*\d+\s*場結算\s*第\s*(\d+)\s*名")


def _now_str() -> str:
    return datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M:%S UTC+8")


def _set_phase(phase: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE_LOCK_FILE.write_text(f"{phase} {_now_str()}\n", encoding="utf-8")


def _run_git(args: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def ensure_auto_exp_branch(*, require_clean: bool = True) -> str:
    """Abort unless checked out on `auto-exp` (never touch `main`)."""
    branch = _run_git(["branch", "--show-current"]).stdout.strip()
    if branch in ("main", "master", ""):
        raise RuntimeError(f"Refusing to run on protected/invalid branch '{branch}'. Switch to 'auto-exp' first.")
    if branch != "auto-exp":
        raise RuntimeError(f"Expected branch 'auto-exp', found '{branch}'.")

    if require_clean:
        dirty = [ln.strip() for ln in _run_git(["diff", "--name-only"]).stdout.splitlines() if ln.strip()]
        staged = [ln.strip() for ln in _run_git(["diff", "--cached", "--name-only"]).stdout.splitlines() if ln.strip()]
        if dirty or staged:
            raise RuntimeError(
                f"Working tree has uncommitted tracked changes ({len(dirty)} unstaged, {len(staged)} staged). "
                "Commit or stash them on 'auto-exp' before running orchestrator."
            )
    return branch


def list_live_agent_pids(*, include_ui: bool = False) -> list[int]:
    """Return PIDs of running live ranked python/launcher processes (never TFT client)."""
    pattern = r"pc_tft_fly_v3_yolo\.py|Start-Ranked\.ps1"
    if include_ui:
        pattern += r"|tft_flylock_ui\.py"
    ps = (
        f"Get-CimInstance Win32_Process | "
        f"Where-Object {{ ($_.Name -match '^(pythonw?|powershell)\\.exe$') -and ($_.CommandLine -match '{pattern}') }} | "
        f"Select-Object -ExpandProperty ProcessId"
    )
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    pids: list[int] = []
    for ln in (proc.stdout or "").splitlines():
        s = ln.strip()
        if s.isdigit():
            pid = int(s)
            if pid != os.getpid():
                pids.append(pid)
    return pids


def _is_file_unlocked(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        with path.open("r+b"):
            return True
    except (PermissionError, OSError):
        return False


def ensure_no_live_agents(*, timeout_sec: float = 15.0, include_ui: bool = True, log_path: Path | None = None) -> bool:
    """Cleanly stop live ranked python processes and confirm log file unlock."""
    pids = list_live_agent_pids(include_ui=include_ui)
    if pids:
        pid_list = ",".join(str(p) for p in pids)
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", f"Stop-Process -Id {pid_list} -ErrorAction SilentlyContinue"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        remaining = list_live_agent_pids(include_ui=include_ui)
        if not remaining and (log_path is None or _is_file_unlocked(log_path)):
            return True
        time.sleep(0.5)

    # Force kill only if still lingering after graceful timeout
    remaining = list_live_agent_pids(include_ui=include_ui)
    if remaining:
        pid_list = ",".join(str(p) for p in remaining)
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", f"Stop-Process -Id {pid_list} -Force -ErrorAction SilentlyContinue"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        time.sleep(1.0)
    return not list_live_agent_pids(include_ui=include_ui) and (log_path is None or _is_file_unlocked(log_path))


def _find_codex_exe() -> str | None:
    which = shutil.which("codex")
    if which:
        return which

    local_appdata = os.environ.get("LOCALAPPDATA", "")
    if local_appdata:
        candidates = glob.glob(str(Path(local_appdata) / "OpenAI" / "Codex" / "bin" / "*" / "codex.exe"))
        if candidates:
            candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return candidates[0]

    winapps = glob.glob(r"C:\Program Files\WindowsApps\OpenAI.Codex_*\app\resources\codex.exe")
    if winapps:
        winapps.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return winapps[0]
    return None


def detect_clis(preferred_primary: str = "auto", custom_cmd: str | None = None) -> dict[str, Any]:
    """Detect available primary CLI (`agy`/`gemini`/`agentapi`/`custom`) and Codex fallback."""
    agy = shutil.which("agy")
    gemini = shutil.which("gemini")
    agentapi = shutil.which("agentapi") or (str(AGENTAPI_DEFAULT_BAT) if AGENTAPI_DEFAULT_BAT.is_file() else None)
    agentapi_env_ready = bool(os.environ.get("ANTIGRAVITY_LS_ADDRESS") and os.environ.get("ANTIGRAVITY_CSRF_TOKEN"))
    codex = _find_codex_exe()

    primary_kind: str | None = None
    primary_path: str | None = None

    if preferred_primary == "custom":
        if not custom_cmd:
            raise RuntimeError("--primary-cli custom requires --primary-cli-cmd")
        primary_kind = "custom"
        primary_path = custom_cmd
    elif preferred_primary == "agy":
        primary_kind = "agy" if agy else None
        primary_path = agy
    elif preferred_primary == "gemini":
        primary_kind = "gemini" if gemini else None
        primary_path = gemini
    elif preferred_primary == "agentapi":
        primary_kind = "agentapi" if (agentapi and agentapi_env_ready) else None
        primary_path = agentapi
    else:  # auto
        if agy:
            primary_kind, primary_path = "agy", agy
        elif gemini:
            primary_kind, primary_path = "gemini", gemini
        elif agentapi and agentapi_env_ready:
            primary_kind, primary_path = "agentapi", agentapi
        elif agentapi:
            primary_kind, primary_path = "agentapi_unconfigured", agentapi

    return {
        "primary_kind": primary_kind,
        "primary_path": primary_path,
        "agy": agy,
        "gemini": gemini,
        "agentapi": agentapi,
        "agentapi_env_ready": agentapi_env_ready,
        "codex": codex,
    }


def probe_clis(clis: dict[str, Any]) -> dict[str, Any]:
    """Run lightweight non-interactive `--version`/`--help` probes on detected CLIs."""
    probes: dict[str, Any] = {}
    pk = clis.get("primary_kind")
    pp = clis.get("primary_path")
    if pk in ("agy", "gemini") and pp:
        proc = subprocess.run([pp, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        probes["primary"] = {"kind": pk, "ok": proc.returncode == 0, "output": (proc.stdout or proc.stderr).strip()[:200]}
    elif pk == "agentapi" and pp:
        proc = subprocess.run([pp, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        probes["primary"] = {"kind": pk, "ok": proc.returncode == 0, "output": (proc.stdout or proc.stderr).strip().splitlines()[0][:200]}
    elif pk == "agentapi_unconfigured" and pp:
        probes["primary"] = {
            "kind": pk,
            "ok": False,
            "output": "agentapi.bat found, but ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN not set in this shell.",
        }
    elif pk == "custom":
        probes["primary"] = {"kind": pk, "ok": True, "output": f"custom template: {pp}"}
    else:
        probes["primary"] = {"kind": None, "ok": False, "output": "No primary CLI (agy/gemini/agentapi) found."}

    codex = clis.get("codex")
    if codex:
        vproc = subprocess.run([codex, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        hproc = subprocess.run([codex, "exec", "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        probes["codex"] = {
            "ok": vproc.returncode == 0 and hproc.returncode == 0,
            "path": codex,
            "version": (vproc.stdout or vproc.stderr).strip()[:120],
            "exec_ready": hproc.returncode == 0,
        }
    else:
        probes["codex"] = {"ok": False, "path": None, "version": None, "exec_ready": False}
    return probes


def _summarize_log_file(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    ranks = [int(m.group(1)) for m in MATCH_SETTLED_RE.finditer(text)]
    skip_hits = len(re.findall(r"\[略過\]", text))
    input_fail_hits = len(re.findall(r"\[輸入\].*未完成", text))
    unconfirmed_hits = len(re.findall(r"未確認|UNCONFIRMED", text))
    err_hits = len(re.findall(r"ERROR|Exception|Traceback|失敗|錯誤", text))
    warn_hits = len(re.findall(r"WARN|WARNING|逾時|超時|timeout", text, re.IGNORECASE))
    tail = [ln for ln in text.splitlines() if ln.strip()][-15:]
    return {
        "file": log_path.name,
        "size_bytes": log_path.stat().st_size,
        "completed_games": len(ranks),
        "ranks": ranks,
        "skip_hits": skip_hits,
        "input_fail_hits": input_fail_hits,
        "unconfirmed_hits": unconfirmed_hits,
        "error_hits": err_hits,
        "warn_or_timeout_hits": warn_hits,
        "tail": tail,
    }


def _collect_snapshots(session_dirs: list[Path], *, limit: int = 10) -> list[dict[str, Any]]:
    json_files: list[Path] = []
    for d in session_dirs:
        if d.is_dir():
            json_files.extend(d.glob("*.json"))
    json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for jf in json_files[:limit]:
        try:
            data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
            img = jf.parent / str(data.get("image_file", ""))
            out.append({
                "json_path": str(jf.relative_to(REPO_ROOT)),
                "image_path": str(img.relative_to(REPO_ROOT)) if img.is_file() else None,
                "stage": data.get("stage"),
                "hp": data.get("hp"),
                "gold": data.get("gold"),
                "act_code": data.get("act_code"),
                "idle_items_count": data.get("idle_items_count"),
                "triggers": data.get("triggers", []),
                "decision_summary": data.get("decision_summary", ""),
            })
        except Exception:
            continue
    return out


def scan_live_diagnostics() -> dict[str, Any]:
    """Scan nested debug_snapshots/<session>/*.json, newest validation/*, and newest log."""
    diag: dict[str, Any] = {
        "debug_snapshots": {"exists": False, "recent_sessions": [], "recent_items": []},
        "latest_validation": None,
        "latest_log": None,
    }

    snap_dir = REPO_ROOT / "debug_snapshots"
    if snap_dir.is_dir():
        dirs = sorted((p for p in snap_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        diag["debug_snapshots"] = {
            "exists": True,
            "recent_sessions": [d.name for d in dirs[:5]],
            "recent_items": _collect_snapshots(dirs[:3], limit=8),
        }

    val_dir = REPO_ROOT / "validation"
    if val_dir.is_dir():
        dirs = sorted((p for p in val_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        if dirs:
            newest = dirs[0]
            info: dict[str, Any] = {"dir": newest.name, "todo_excerpt": "", "readme_excerpt": ""}
            for fname, key in (("TODO.md", "todo_excerpt"), ("README.md", "readme_excerpt")):
                fpath = newest / fname
                if fpath.is_file():
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()[:15]
                    info[key] = "\n".join(lines)[:800]
            diag["latest_validation"] = info

    logs = sorted(REPO_ROOT.glob("pc_tft_fly_v3_yolo.*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if logs:
        summary = _summarize_log_file(logs[0])
        summary.pop("tail", None)
        diag["latest_log"] = summary
    return diag


def run_live_ranked_session(*, games: int = 1, timeout_min: float = 50.0) -> dict[str, Any]:
    """Launch Start-Ranked.cmd, monitor log until N games or timeout, cleanly stop & verify unlock."""
    ensure_auto_exp_branch(require_clean=True)
    if list_live_agent_pids():
        raise RuntimeError("Refusing to start live ranked: another live agent process is already running.")

    _set_phase("LIVE_RANKED")
    start = time.monotonic()
    deadline = start + max(1.0, float(timeout_min)) * 60.0
    before_logs = {p.resolve() for p in REPO_ROOT.glob("pc_tft_fly_v3_yolo.*.log")}
    snap_root = REPO_ROOT / "debug_snapshots"
    before_snaps = {p.resolve() for p in snap_root.iterdir() if p.is_dir()} if snap_root.is_dir() else set()

    log_path: Path | None = None
    timed_out = False
    launch_error = ""
    launcher_proc: subprocess.Popen[str] | None = None

    try:
        launcher_proc = subprocess.Popen(
            ["cmd.exe", "/c", str(START_RANKED_CMD)],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        # Wait up to 45s for the newly created log file
        wait_deadline = time.monotonic() + 45.0
        while time.monotonic() < wait_deadline:
            new_logs = sorted(
                (p for p in REPO_ROOT.glob("pc_tft_fly_v3_yolo.*.log") if p.resolve() not in before_logs),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if new_logs:
                log_path = new_logs[0]
                break
            if launcher_proc.poll() is not None and launcher_proc.returncode not in (0, None):
                out, err = launcher_proc.communicate(timeout=5)
                launch_error = ((err or "") + "\n" + (out or "")).strip()[:500]
                break
            time.sleep(1.0)

        if log_path is None:
            return {
                "ok": False,
                "reason": launch_error or "Start-Ranked.cmd did not produce a live agent log within 45s.",
                "completed_games": 0,
                "ranks": [],
                "timed_out": False,
                "elapsed_sec": round(time.monotonic() - start, 2),
                "log_file": None,
                "log_summary": None,
                "snapshots": [],
            }

        print(f"[LIVE-RANKED] Monitoring {log_path.name} (target={games} game(s), timeout={timeout_min}m)...")
        # Monitor until target completed games, timeout, or agent exit
        while True:
            summary = _summarize_log_file(log_path)
            if summary["completed_games"] >= games:
                print(f"[LIVE-RANKED] Completed {summary['completed_games']} game(s), ranks={summary['ranks']}.")
                break
            if time.monotonic() >= deadline:
                timed_out = True
                print(f"[LIVE-RANKED] Timeout reached ({timeout_min}m).")
                break
            if not list_live_agent_pids():
                print("[LIVE-RANKED] Live agent exited before reaching target game count.")
                break
            time.sleep(5.0)
    finally:
        unlocked = ensure_no_live_agents(timeout_sec=15.0, include_ui=True, log_path=log_path)
        _set_phase("IDLE")
        print(f"[LIVE-RANKED] Clean shutdown complete (agents_stopped_and_unlocked={unlocked}).")

    log_summary = _summarize_log_file(log_path) if log_path and log_path.is_file() else None
    after_snaps = sorted(
        (p for p in snap_root.iterdir() if p.is_dir() and p.resolve() not in before_snaps),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if snap_root.is_dir() else []
    snapshots = _collect_snapshots(after_snaps, limit=10)

    return {
        "ok": bool(log_summary and log_summary["completed_games"] >= games),
        "completed_games": log_summary["completed_games"] if log_summary else 0,
        "ranks": log_summary["ranks"] if log_summary else [],
        "timed_out": timed_out,
        "elapsed_sec": round(time.monotonic() - start, 2),
        "log_file": log_path.name if log_path else None,
        "log_summary": log_summary,
        "snapshots": snapshots,
    }


def select_bottleneck(
    baseline: dict[str, Any],
    diagnostics: dict[str, Any],
    live_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select the single biggest bottleneck from live evidence (if available) or offline metrics."""
    if live_report and live_report.get("log_summary"):
        ls = live_report["log_summary"]
        snaps = live_report.get("snapshots") or []
        trigger_counts: dict[str, int] = {}
        for s in snaps:
            for t in s.get("triggers", []):
                trigger_counts[t] = trigger_counts.get(t, 0) + 1

        if ls.get("skip_hits", 0) + ls.get("input_fail_hits", 0) + ls.get("unconfirmed_hits", 0) >= 3:
            return {
                "metric": "live_action_execution_reliability",
                "severity": round(float(ls["skip_hits"] + ls["input_fail_hits"] + ls["unconfirmed_hits"]), 2),
                "value": {
                    "skip": ls.get("skip_hits", 0),
                    "input_fail": ls.get("input_fail_hits", 0),
                    "unconfirmed": ls.get("unconfirmed_hits", 0),
                },
                "target_files": ["pc_tft_fly_v3_yolo.py", "tft_board.py"],
                "goal": "Fix the root cause of skipped/unconfirmed/incomplete live actions observed in the log and blackbox snapshots.",
                "source": "live_ranked",
            }
        if trigger_counts.get("ocr_anomaly", 0) > 0:
            return {
                "metric": "live_ocr_anomaly",
                "severity": float(trigger_counts["ocr_anomaly"]),
                "value": trigger_counts["ocr_anomaly"],
                "target_files": ["pc_tft_fly_v3_yolo.py"],
                "goal": "Fix missing or out-of-range OCR gold/hp readings captured in debug_snapshots.",
                "source": "live_ranked",
            }
        if trigger_counts.get("idle_items_over_2_rounds", 0) > 0:
            return {
                "metric": "live_idle_items_over_2_rounds",
                "severity": float(trigger_counts["idle_items_over_2_rounds"]),
                "value": trigger_counts["idle_items_over_2_rounds"],
                "target_files": ["pc_tft_fly_v3_yolo.py", "tft_think_engine.py"],
                "goal": "Ensure unequipped items are assigned promptly instead of idling across >2 stages.",
                "source": "live_ranked",
            }

    summary = baseline["summary"]
    free = baseline["tracks"]["free_mode"]
    candidates = [
        (
            "invalid_action_ratio",
            summary["invalid_action_ratio"] * 2.5,
            summary["invalid_action_ratio"],
            ["tft_think_engine.py", "tft_ppo_env.py"],
            "Reduce illegal proposals, empty rerolls (reroll with 0 buys), and wasted waits when bench units can deploy.",
        ),
        (
            "gold_waste_rate",
            summary["gold_waste_rate"] * 2.0,
            summary["gold_waste_rate"],
            ["tft_think_engine.py"],
            "Reduce excess unspent gold (>50g from stage 4-1+ and unspent death gold) via cleaner tempo/level/roll scoring.",
        ),
        (
            "idle_item_rate",
            summary["idle_item_rate"] * 2.0,
            summary["idle_item_rate"],
            ["tft_think_engine.py", "tft_live_bridge.py"],
            "Reduce idle items sitting on bench/inventory during combat snapshots without changing game rules.",
        ),
        (
            "free_mode_avg_rank",
            max(0.0, (free["avg_rank"] - 1.0) / 7.0),
            free["avg_rank"],
            ["tft_think_engine.py", "tft_strategy.py"],
            "Improve zero-guide flex average placement using generalizable board strength, economy, and pair-value heuristics.",
        ),
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)
    name, severity, value, files, goal = candidates[0]
    return {
        "metric": name,
        "severity": round(severity, 4),
        "value": value,
        "target_files": files,
        "goal": goal,
        "source": "offline",
        "has_live_warnings": bool(
            (diagnostics.get("latest_log") or {}).get("warn_or_timeout_hits", 0) > 0
            or diagnostics.get("latest_validation")
        ),
    }


def _format_live_evidence(live_report: dict[str, Any] | None) -> str:
    if not live_report:
        return ""
    compact = {
        "log_file": live_report.get("log_file"),
        "completed_games": live_report.get("completed_games"),
        "ranks": live_report.get("ranks"),
        "timed_out": live_report.get("timed_out"),
        "log_summary": live_report.get("log_summary"),
        "snapshots": (live_report.get("snapshots") or [])[:6],
    }
    return "\nFresh live ranked evidence:\n" + json.dumps(compact, ensure_ascii=False, indent=2)[:2000] + "\n"


def build_primary_prompt(
    round_idx: int,
    baseline: dict[str, Any],
    bottleneck: dict[str, Any],
    diagnostics: dict[str, Any],
    live_report: dict[str, Any] | None = None,
) -> str:
    free = baseline["tracks"]["free_mode"]
    five = baseline["tracks"]["five_routes"]
    summ = baseline["summary"]
    target_str = ", ".join(bottleneck["target_files"])
    return (
        f"[AUTO-EXP Round {round_idx} - PRIMARY]\n"
        f"Repository: {REPO_ROOT} (branch: auto-exp)\n\n"
        "Current offline baseline metrics:\n"
        f"- free_mode avg_rank={free['avg_rank']}, gold_waste={free['gold_waste_rate']}, "
        f"idle_item={free['idle_item_rate']}, invalid_action={free['invalid_action_ratio']}\n"
        f"- five_routes avg_rank={five['avg_rank']}, gold_waste={five['gold_waste_rate']}, "
        f"idle_item={five['idle_item_rate']}, invalid_action={five['invalid_action_ratio']}\n"
        f"- composite_score={summ['composite_score']}\n\n"
        f"Single biggest bottleneck ({bottleneck.get('source', 'offline')}): {bottleneck['metric']} (value={bottleneck['value']})\n"
        f"Goal: {bottleneck['goal']}\n"
        f"Preferred target files: {target_str}\n"
        f"{_format_live_evidence(live_report)}"
        f"\nLive diagnostics summary:\n{json.dumps(diagnostics, ensure_ascii=False, indent=2)[:1200]}\n\n"
        "Strict rules:\n"
        "1. Make ONE focused, generalizable improvement targeting ONLY the bottleneck above.\n"
        "2. ANTI-CHEAT: Do NOT hardcode champion names, fixed comp lists, or fixed-stage buy/roll logic.\n"
        "3. Do NOT modify scripts/eval_gate.py, scripts/auto_orchestrator.py, or git branch/history.\n"
        "4. Do NOT start live games or commit/push; the orchestrator handles evaluation, commit, push, and rollback.\n"
    )


def build_codex_prompt(
    round_idx: int,
    baseline: dict[str, Any],
    bottleneck: dict[str, Any],
    failure_reasons: list[str],
    live_report: dict[str, Any] | None = None,
) -> str:
    locked_files = bottleneck["target_files"][:2]
    file_list = "\n".join(f"- {f}" for f in locked_files)
    reasons_text = "\n".join(f"- {r}" for r in failure_reasons[-2:]) or "- Two consecutive failures."
    free = baseline["tracks"]["free_mode"]
    summ = baseline["summary"]
    return (
        f"[AUTO-EXP Round {round_idx} - CODEX FALLBACK]\n"
        "STRICT SCOPE LOCK:\n"
        "Read ONLY the following 1-2 files. DO NOT scan the entire repository. "
        "Make ONE minimal, non-cheating edit and STOP IMMEDIATELY after editing.\n"
        f"{file_list}\n\n"
        f"Bottleneck: {bottleneck['metric']} (value={bottleneck['value']})\n"
        f"Goal: {bottleneck['goal']}\n"
        f"Baseline: free_mode avg_rank={free['avg_rank']}, composite_score={summ['composite_score']}\n"
        f"{_format_live_evidence(live_report)[:800]}"
        "\nPrior 2 consecutive failure reasons:\n"
        f"{reasons_text}\n\n"
        "Anti-cheat rules:\n"
        "- No hardcoded champion names, fixed comp lists, or fixed-stage buy/roll logic.\n"
        "- Do NOT edit scripts/eval_gate.py or scripts/auto_orchestrator.py.\n"
        "- Stop immediately after saving the edit; do not run git commit/push.\n"
    )


def run_eval_gate(*, games: int, device: str, base_ref: str = "HEAD", out_path: Path | None = None) -> dict[str, Any]:
    """Invoke `scripts/eval_gate.py` as a subprocess and parse its JSON report."""
    cmd = [
        sys.executable,
        str(EVAL_GATE_SCRIPT),
        "--games",
        str(games),
        "--device",
        device,
        "--base-ref",
        base_ref,
    ]
    if out_path is not None:
        cmd.extend(["--output", str(out_path)])
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    raw = (proc.stdout or "").strip()
    if out_path is not None and out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    if not raw:
        raise RuntimeError(f"eval_gate.py produced no JSON (rc={proc.returncode}): {proc.stderr[-500:]}")
    start = raw.find("{")
    if start < 0:
        raise RuntimeError(f"eval_gate.py output is not JSON: {raw[-500:]}")
    return json.loads(raw[start:])


def _untracked_snapshot() -> set[str]:
    proc = _run_git(["ls-files", "--others", "--exclude-standard"])
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}


def rollback_changes(pre_untracked: set[str]) -> None:
    """Revert tracked changes and remove newly created untracked files (preserving reports/auto_exp/ & debug_snapshots/)."""
    if list_live_agent_pids():
        raise RuntimeError("Mutual-exclusion violation: refusing to rollback while live ranked agent is running!")
    _run_git(["checkout", "--", "."])
    current = _untracked_snapshot()
    for rel in sorted(current - pre_untracked):
        if rel.startswith(("reports/auto_exp/", "reports\\auto_exp\\", "debug_snapshots/", "debug_snapshots\\")):
            continue
        p = REPO_ROOT / rel
        if p.is_file() or p.is_symlink():
            try:
                p.unlink()
            except OSError:
                pass


def prepend_handoff(
    round_idx: int,
    agent_label: str,
    bottleneck: dict[str, Any],
    base: dict[str, Any],
    cand: dict[str, Any],
    live_report: dict[str, Any] | None = None,
    handoff_path: Path = HANDOFF_FILE,
) -> list[str]:
    """Prepend a concise 3-line summary at the very top of HANDOFF.md."""
    b_free = base["tracks"]["free_mode"]
    c_free = cand["tracks"]["free_mode"]
    b_five = base["tracks"]["five_routes"]
    c_five = cand["tracks"]["five_routes"]
    b_s = base["summary"]
    c_s = cand["summary"]
    live_tag = ""
    if live_report and live_report.get("ranks"):
        live_tag = f" | live_ranks={live_report['ranks']}"

    lines = [
        f"### [{_now_str()}] auto-exp Round {round_idx} ({agent_label}) — PASS",
        f"- 瓶頸：{bottleneck['metric']} ({bottleneck.get('source', 'offline')}) | 目標檔：{', '.join(bottleneck['target_files'])}{live_tag}",
        (
            f"- 指標：free {b_free['avg_rank']:.2f}→{c_free['avg_rank']:.2f} | "
            f"five {b_five['avg_rank']:.2f}→{c_five['avg_rank']:.2f} | "
            f"gold {b_s['gold_waste_rate']:.3f}→{c_s['gold_waste_rate']:.3f} | "
            f"idle {b_s['idle_item_rate']:.3f}→{c_s['idle_item_rate']:.3f} | "
            f"inv {b_s['invalid_action_ratio']:.3f}→{c_s['invalid_action_ratio']:.3f} | "
            f"score {b_s['composite_score']:.4f}→{c_s['composite_score']:.4f}"
        ),
    ]
    block = "\n".join(lines) + "\n\n"
    existing = handoff_path.read_text(encoding="utf-8", errors="replace") if handoff_path.is_file() else ""
    handoff_path.write_text(block + existing, encoding="utf-8")
    return lines


def _append_history(record: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def _invoke_agentapi(agentapi_path: str, prompt: str, round_idx: int, timeout_sec: int = 600) -> tuple[bool, str]:
    proc = subprocess.run(
        [agentapi_path, "new-conversation", "--model=flash", f"--title=auto-exp-r{round_idx}", prompt],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0:
        return False, f"agentapi new-conversation failed: {(proc.stderr or proc.stdout).strip()[:300]}"
    try:
        data = json.loads(proc.stdout)
        conv_id = data.get("conversationId") or (data.get("conversation") or {}).get("id")
    except json.JSONDecodeError:
        m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", proc.stdout)
        conv_id = m.group(0) if m else None
    if not conv_id:
        return False, f"agentapi did not return conversationId: {proc.stdout[:200]}"

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        time.sleep(5)
        meta = subprocess.run(
            [agentapi_path, "get-conversation-metadata", conv_id],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if meta.returncode != 0:
            continue
        txt = meta.stdout.lower()
        if any(tok in txt for tok in ('"idle"', '"completed"', '"done"', '"finished"', '"stopped"')):
            return True, f"agentapi conversation {conv_id} finished"
    return False, f"agentapi conversation {conv_id} timed out after {timeout_sec}s"


def invoke_primary(clis: dict[str, Any], prompt: str, round_idx: int, prompt_file: Path) -> tuple[bool, str, str]:
    if list_live_agent_pids():
        raise RuntimeError("Mutual-exclusion violation: cannot invoke code-editing agent while live ranked agent is running!")
    kind = clis.get("primary_kind")
    path = clis.get("primary_path")
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(prompt, encoding="utf-8")

    if kind == "agy" and path:
        proc = subprocess.run(
            [path, "--print", prompt],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        return proc.returncode == 0, "agy", (proc.stdout or proc.stderr).strip()[:300]
    if kind == "gemini" and path:
        proc = subprocess.run(
            [path, "-p", prompt],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        return proc.returncode == 0, "gemini", (proc.stdout or proc.stderr).strip()[:300]
    if kind == "agentapi" and path:
        ok, msg = _invoke_agentapi(path, prompt, round_idx)
        return ok, "agentapi", msg
    if kind == "custom" and path:
        if "{prompt_file}" in path:
            cmd = shlex.split(path.replace("{prompt_file}", str(prompt_file)))
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        else:
            cmd = shlex.split(path)
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        return proc.returncode == 0, "custom", (proc.stdout or proc.stderr).strip()[:300]

    return False, str(kind or "none"), "No usable primary CLI available in this environment."


def invoke_codex(codex_exe: str, prompt: str, round_idx: int) -> tuple[bool, str]:
    if list_live_agent_pids():
        raise RuntimeError("Mutual-exclusion violation: cannot invoke Codex while live ranked agent is running!")
    out_file = REPORTS_DIR / f"codex_round_{round_idx}_last.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        codex_exe,
        "exec",
        "-C",
        str(REPO_ROOT),
        "-s",
        "workspace-write",
        "--ephemeral",
        "-o",
        str(out_file),
        "-",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    msg = (proc.stdout or proc.stderr).strip()[:300]
    return proc.returncode == 0, msg


def run_dry_run(args: argparse.Namespace, clis: dict[str, Any]) -> int:
    """Verify branch guard, CLI probes, live-ranked hook, blackbox snapshot read, eval_gate, rollback, HANDOFF."""
    print(f"[DRY-RUN] Started at {_now_str()} on branch 'auto-exp' (live_ranked={args.live_ranked})")
    live_pids = list_live_agent_pids()
    if live_pids:
        print(f"[DRY-RUN] ERROR: residual live agent PIDs detected: {live_pids}")
        return 1
    print("[DRY-RUN] Residual live agent check: clean (0 PIDs).")

    print("[DRY-RUN] CLI detection:", json.dumps(clis, ensure_ascii=False))
    probes = probe_clis(clis)
    print("[DRY-RUN] CLI probes:", json.dumps(probes, ensure_ascii=False, indent=2))

    # Optional live-ranked launcher & blackbox probe
    fake_live_report: dict[str, Any] | None = None
    if args.live_ranked:
        print("[DRY-RUN] Probing Start-Ranked.ps1 -CheckOnly...")
        chk = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(START_RANKED_PS1), "-CheckOnly"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        print(f"[DRY-RUN] Start-Ranked.ps1 -CheckOnly rc={chk.returncode}")
        for ln in (chk.stdout or "").splitlines()[-6:]:
            print("  " + ln)

        print("[DRY-RUN] Verifying BlackboxRecorder snapshot write + nested scan...")
        probe_dir = REPO_ROOT / "debug_snapshots" / "_dry_run_probe"
        try:
            sys.path.insert(0, str(REPO_ROOT))
            import numpy as np
            from live_blackbox import BlackboxRecorder

            rec = BlackboxRecorder(REPO_ROOT / "debug_snapshots", session_id="_dry_run_probe", max_snapshots=20)
            rec.observe(
                frame=np.zeros((16, 16, 3), dtype=np.uint8),
                stage="2-1",
                hp=None,
                gold=10,
                shop_names=["probe"],
                dets={"my_unit": [1]},
                act_code="WAIT",
                act_label="probe",
                idle_items_count=1,
            )
            snaps = _collect_snapshots([probe_dir], limit=5)
            assert len(snaps) == 1 and snaps[0]["image_path"], f"Snapshot readback failed: {snaps}"
            fake_live_report = {
                "ok": True,
                "completed_games": 1,
                "ranks": [4],
                "timed_out": False,
                "elapsed_sec": 0.1,
                "log_file": "dry_run_probe.log",
                "log_summary": {
                    "completed_games": 1,
                    "ranks": [4],
                    "skip_hits": 0,
                    "input_fail_hits": 0,
                    "unconfirmed_hits": 0,
                    "error_hits": 0,
                    "warn_or_timeout_hits": 0,
                },
                "snapshots": snaps,
            }
            print("[DRY-RUN] Blackbox snapshot readback OK:", json.dumps(snaps[0], ensure_ascii=False))
        finally:
            if probe_dir.exists():
                shutil.rmtree(probe_dir, ignore_errors=True)

    # Real eval_gate.py run
    dry_games = args.games
    print(f"[DRY-RUN] Running real eval_gate.py (games={dry_games}, device={args.device})...")
    eval_out = REPORTS_DIR / "dry_run_eval.json"
    baseline = run_eval_gate(games=dry_games, device=args.device, base_ref="HEAD", out_path=eval_out)
    print(
        f"[DRY-RUN] eval_gate passed={baseline['passed']} "
        f"tests={baseline['tests']['tests_run']} (rc={baseline['tests']['returncode']}) "
        f"anti_cheat={baseline['anti_cheat']['passed']} "
        f"free_rank={baseline['tracks']['free_mode']['avg_rank']} "
        f"five_rank={baseline['tracks']['five_routes']['avg_rank']} "
        f"composite={baseline['summary']['composite_score']}"
    )
    if not baseline["passed"]:
        print("[DRY-RUN] ERROR: baseline eval_gate failed!", json.dumps(baseline, ensure_ascii=False, indent=2))
        return 1

    # Diagnostics & prompt generation
    diagnostics = scan_live_diagnostics()
    bottleneck = select_bottleneck(baseline, diagnostics, fake_live_report)
    print("[DRY-RUN] Diagnostics scanned; selected bottleneck:", json.dumps(bottleneck, ensure_ascii=False))
    p_primary = build_primary_prompt(1, baseline, bottleneck, diagnostics, fake_live_report)
    p_codex = build_codex_prompt(1, baseline, bottleneck, ["dry-run reason 1", "dry-run reason 2"], fake_live_report)
    print("[DRY-RUN] Primary prompt preview:\n" + "\n".join(p_primary.splitlines()[:12]))
    print("[DRY-RUN] Codex fallback prompt preview (1-2 file lock):\n" + "\n".join(p_codex.splitlines()[:10]))

    # Rollback self-test
    print("[DRY-RUN] Testing rollback (`git checkout -- .`)...")
    pre_untracked = _untracked_snapshot()
    marker = "\n# auto-exp dry-run rollback probe\n"
    original_probe = EVAL_GATE_SCRIPT.read_text(encoding="utf-8")
    EVAL_GATE_SCRIPT.write_text(original_probe + marker, encoding="utf-8")
    diff_before = _run_git(["diff", "--name-only"]).stdout.strip()
    if not diff_before:
        EVAL_GATE_SCRIPT.write_text(original_probe, encoding="utf-8")
        print("[DRY-RUN] ERROR: git diff did not detect rollback probe edit!")
        return 1
    rollback_changes(pre_untracked)
    diff_after = _run_git(["diff", "--name-only"]).stdout.strip()
    if diff_after:
        print(f"[DRY-RUN] ERROR: rollback left dirty files: {diff_after}")
        return 1
    print(f"[DRY-RUN] Rollback verified clean (detected={diff_before}, after=<clean>).")

    # HANDOFF.md 3-line prepend test (restored immediately)
    print("[DRY-RUN] Testing HANDOFF.md 3-line prepend...")
    orig_handoff = HANDOFF_FILE.read_text(encoding="utf-8") if HANDOFF_FILE.is_file() else None
    try:
        fake_cand = json.loads(json.dumps(baseline))
        fake_cand["summary"]["composite_score"] = round(baseline["summary"]["composite_score"] + 0.1234, 4)
        written = prepend_handoff(1, "dry-run", bottleneck, baseline, fake_cand, fake_live_report, HANDOFF_FILE)
        read_back = HANDOFF_FILE.read_text(encoding="utf-8").splitlines()[:3]
        assert len(written) == 3 and read_back == written, "HANDOFF prepend mismatch"
        print("[DRY-RUN] HANDOFF.md top 3 lines verified:\n  " + "\n  ".join(read_back))
    finally:
        if orig_handoff is not None:
            HANDOFF_FILE.write_text(orig_handoff, encoding="utf-8")
        elif HANDOFF_FILE.is_file():
            HANDOFF_FILE.unlink()
    final_diff = _run_git(["diff", "--name-only"]).stdout.strip()
    if final_diff:
        print(f"[DRY-RUN] ERROR: repo left dirty after dry-run: {final_diff}")
        return 1
    print("[DRY-RUN] HANDOFF.md restored cleanly. All dry-run checks PASSED!")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unattended TFT auto-exp orchestrator")
    parser.add_argument("--max-rounds", type=int, default=6, help="Max auto-exp rounds (default: 6)")
    parser.add_argument("--sleep-sec", type=int, default=60, help="Seconds to sleep between rounds (default: 60)")
    parser.add_argument("--max-codex-calls", type=int, default=2, help="Max codex exec fallback calls (default: 2)")
    parser.add_argument("--games", type=int, default=None, help="Games per track for eval_gate (default: 4, or 2 in --dry-run)")
    parser.add_argument("--device", default="auto", help="Device for eval_gate: auto, cuda, or cpu")
    parser.add_argument("--live-ranked", action="store_true", help="Enable 4-stage offline + live ranked serial loop")
    parser.add_argument("--live-games", type=int, default=1, help="Completed ranked games per round (default: 1)")
    parser.add_argument("--live-timeout-min", type=float, default=50.0, help="Timeout minutes per live ranked session (default: 50)")
    parser.add_argument(
        "--primary-cli",
        default="auto",
        choices=("auto", "agy", "gemini", "agentapi", "custom"),
        help="Primary CLI agent to invoke",
    )
    parser.add_argument("--primary-cli-cmd", default=None, help="Custom CLI template (optional {prompt_file})")
    parser.add_argument("--skip-push", action="store_true", help="Commit accepted rounds locally without git push")
    parser.add_argument("--dry-run", action="store_true", help="Verify CLI, hooks, eval_gate, rollback, and HANDOFF without editing")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.games is None:
        args.games = 2 if args.dry_run else 4

    ensure_auto_exp_branch(require_clean=True)
    clis = detect_clis(args.primary_cli, args.primary_cli_cmd)

    if args.dry_run:
        return run_dry_run(args, clis)

    print(
        f"[AUTO-EXP] Starting loop: live_ranked={args.live_ranked}, max_rounds={args.max_rounds}, "
        f"live_games={args.live_games}, live_timeout_min={args.live_timeout_min}, "
        f"sleep={args.sleep_sec}s, max_codex={args.max_codex_calls}"
    )
    print("[AUTO-EXP] Detected CLIs:", json.dumps(clis, ensure_ascii=False))

    baseline: dict[str, Any] | None = None
    consecutive_failures = 0
    codex_calls_used = 0
    failure_reasons: list[str] = []

    for r in range(1, args.max_rounds + 1):
        print(f"\n=== [AUTO-EXP] Round {r}/{args.max_rounds} ({_now_str()}) ===")
        ensure_auto_exp_branch(require_clean=True)
        if list_live_agent_pids():
            print("[AUTO-EXP] Stopping lingering live agent before starting round...")
            ensure_no_live_agents(timeout_sec=15.0, include_ui=True)
        pre_untracked = _untracked_snapshot()

        # Stage 1: Offline baseline
        _set_phase("OFFLINE_BASELINE")
        if baseline is None:
            print("[AUTO-EXP] Stage 1: Running baseline eval_gate.py...")
            baseline = run_eval_gate(
                games=args.games,
                device=args.device,
                base_ref="HEAD",
                out_path=REPORTS_DIR / f"round_{r}_baseline.json",
            )
            if not baseline["passed"]:
                print("[AUTO-EXP] Baseline eval_gate FAILED. Aborting loop.")
                return 1

        # Stage 2: Optional live ranked sampling
        live_report: dict[str, Any] | None = None
        if args.live_ranked:
            print(f"[AUTO-EXP] Stage 2: Running live ranked session (games={args.live_games}, timeout={args.live_timeout_min}m)...")
            live_report = run_live_ranked_session(games=args.live_games, timeout_min=args.live_timeout_min)
            (REPORTS_DIR / f"round_{r}_live.json").write_text(
                json.dumps(live_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"[AUTO-EXP] Stage 2 done: ok={live_report['ok']} "
                f"games={live_report['completed_games']} ranks={live_report['ranks']} "
                f"snapshots={len(live_report['snapshots'])}"
            )
            if live_report.get("log_file") is None and not live_report.get("ok"):
                reason = f"live ranked failed to launch: {live_report.get('reason')}"
                _append_history({"time": _now_str(), "round": r, "agent": "live_ranked", "status": "live_launch_failed", "reason": reason})
                print(f"[AUTO-EXP] {reason}")
                if r < args.max_rounds and args.sleep_sec > 0:
                    time.sleep(args.sleep_sec)
                continue

        # Stage 3: Evidence-driven single targeted fix (strictly after live agents are stopped)
        _set_phase("EDITING")
        diagnostics = scan_live_diagnostics()
        bottleneck = select_bottleneck(baseline, diagnostics, live_report)
        print(f"[AUTO-EXP] Stage 3: Bottleneck ({bottleneck.get('source', 'offline')}): {bottleneck['metric']}={bottleneck['value']} -> {bottleneck['target_files']}")

        use_codex = consecutive_failures >= 2 and codex_calls_used < args.max_codex_calls and bool(clis.get("codex"))
        if use_codex:
            codex_calls_used += 1
            agent_label = f"codex#{codex_calls_used}"
            prompt = build_codex_prompt(r, baseline, bottleneck, failure_reasons, live_report)
            ok_call, call_msg = invoke_codex(clis["codex"], prompt, r)
        else:
            prompt = build_primary_prompt(r, baseline, bottleneck, diagnostics, live_report)
            prompt_file = REPORTS_DIR / f"round_{r}_prompt.txt"
            ok_call, agent_label, call_msg = invoke_primary(clis, prompt, r, prompt_file)

        print(f"[AUTO-EXP] Agent={agent_label} ok={ok_call} msg={call_msg}")
        if not ok_call:
            reason = f"{agent_label} invocation failed: {call_msg}"
            rollback_changes(pre_untracked)
            failure_reasons.append(reason)
            consecutive_failures += 1
            _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "failed", "reason": reason})
        else:
            changed = [ln.strip() for ln in _run_git(["diff", "--name-only"]).stdout.splitlines() if ln.strip()]
            if not changed:
                reason = f"{agent_label} made no tracked file edits"
                rollback_changes(pre_untracked)
                failure_reasons.append(reason)
                consecutive_failures += 1
                _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "noop", "reason": reason})
            else:
                # Stage 4: Offline verify & commit/rollback
                _set_phase("OFFLINE_VERIFY")
                cand = run_eval_gate(
                    games=args.games,
                    device=args.device,
                    base_ref="HEAD",
                    out_path=REPORTS_DIR / f"round_{r}_candidate.json",
                )
                free_ok = cand["tracks"]["free_mode"]["avg_rank"] <= baseline["tracks"]["free_mode"]["avg_rank"]
                score_ok = cand["summary"]["composite_score"] > baseline["summary"]["composite_score"]
                accepted = bool(cand["passed"]) and free_ok and (True if args.live_ranked else score_ok)

                if accepted:
                    prepend_handoff(r, agent_label, bottleneck, baseline, cand, live_report)
                    _run_git(["add", "-u"])
                    _run_git(["add", "HANDOFF.md"])
                    _run_git(["commit", "-m", f"auto-exp(r{r}): improve {bottleneck['metric']} via {agent_label}"], check=True)
                    if not args.skip_push:
                        push_proc = _run_git(["push", "origin", "auto-exp"])
                        if push_proc.returncode != 0:
                            print(f"[AUTO-EXP] WARNING: git push failed: {push_proc.stderr.strip()[:200]}")
                    _append_history({
                        "time": _now_str(),
                        "round": r,
                        "agent": agent_label,
                        "status": "accepted",
                        "bottleneck": bottleneck["metric"],
                        "live_ranks": (live_report or {}).get("ranks"),
                        "base_score": baseline["summary"]["composite_score"],
                        "cand_score": cand["summary"]["composite_score"],
                    })
                    print(
                        f"[AUTO-EXP] ACCEPTED! free {baseline['tracks']['free_mode']['avg_rank']:.2f}->"
                        f"{cand['tracks']['free_mode']['avg_rank']:.2f}, score "
                        f"{baseline['summary']['composite_score']:.4f}->{cand['summary']['composite_score']:.4f}"
                    )
                    baseline = cand
                    consecutive_failures = 0
                    failure_reasons.clear()
                else:
                    reasons: list[str] = []
                    if not cand["tests"]["passed"]:
                        reasons.append(f"unittest failed (rc={cand['tests']['returncode']})")
                    if not cand["anti_cheat"]["passed"]:
                        reasons.append(f"anti_cheat failed ({len(cand['anti_cheat']['violations'])} violations)")
                    if not free_ok:
                        reasons.append(
                            f"free_mode rank regressed ({baseline['tracks']['free_mode']['avg_rank']} -> "
                            f"{cand['tracks']['free_mode']['avg_rank']})"
                        )
                    if not args.live_ranked and not score_ok:
                        reasons.append(
                            f"composite_score did not improve ({baseline['summary']['composite_score']} -> "
                            f"{cand['summary']['composite_score']})"
                        )
                    reason = "; ".join(reasons)
                    rollback_changes(pre_untracked)
                    failure_reasons.append(reason)
                    consecutive_failures += 1
                    _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "rejected", "reason": reason})
                    print(f"[AUTO-EXP] REJECTED & ROLLED BACK: {reason}")

        _set_phase("IDLE")
        if r < args.max_rounds and args.sleep_sec > 0:
            print(f"[AUTO-EXP] Sleeping {args.sleep_sec}s before next round...")
            time.sleep(args.sleep_sec)

    print("\n[AUTO-EXP] Loop finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
