#!/usr/bin/env python3
"""Unattended local auto-improvement orchestrator for TFT auto-exp.

Supports two modes:
1. Pure offline loop (default): eval_gate -> primary/Codex edit -> eval_gate -> commit/push or rollback.
2. Full-auto dual-track + watchdog live-ranked loop (`--live-ranked`):
   - Mutual exclusion: NEVER edits code or rolls back while live ranked agent is running;
     NEVER starts Start-Ranked.cmd while working tree is dirty or another agent is running.
   - Watchdog heartbeat: checks log progress every `--heartbeat-sec` (default 30s). If no progress
     for `--stuck-sec` (default 300s), captures `debug_snapshots/watchdog_stuck.png` and marks
     the match `aborted_infra` (strictly excluded from strategy/brain buffer).
   - Tiered recovery:
     (a) Riot Client updating -> poll every `--update-poll-sec` (default 180s) up to `--update-max-min` (30m).
     (b) General stall -> cleanly terminate live Python processes and retry once per round.
     (c) Still blocked / UI confirmation needed -> invoke `codex exec` with `watchdog_stuck.png`
         (respecting `--max-codex-calls`).
   - Fast/Slow dual-track repair (`reports/auto_exp/live_buffer.json`):
     * Fast track (1 match): ONLY on clear perception/execution hard faults (OCR anomaly,
       consecutive invalid actions, drag fail). Strictly forbidden from editing Reward/brain files.
     * Slow track (`--brain-batch` valid matches, default 5): aggregates process metrics & ranks
       to tune feature encoding, legal action mask, or generalizable Reward/heuristics.
     * Sampling only: clean match while buffer < `--brain-batch`.
   - All edits pass `scripts/eval_gate.py` (tests + anti-cheat + free_mode rank non-regression)
     before writing HANDOFF.md, committing, and pushing to `auto-exp`; else immediate rollback.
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
import struct
import subprocess
import sys
import time
import traceback
from typing import Any
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports" / "auto_exp"
HISTORY_FILE = REPORTS_DIR / "history.jsonl"
ORCHESTRATOR_LOG = REPORTS_DIR / "orchestrator.log"
LIVE_BUFFER_FILE = REPORTS_DIR / "live_buffer.json"
PHASE_LOCK_FILE = REPORTS_DIR / "phase.lock"
WATCHDOG_SHOT_PATH = REPO_ROOT / "debug_snapshots" / "watchdog_stuck.png"
WATCHDOG_SHOT_COPY = REPORTS_DIR / "watchdog_stuck.png"
HANDOFF_FILE = REPO_ROOT / "HANDOFF.md"
EVAL_GATE_SCRIPT = REPO_ROOT / "scripts" / "eval_gate.py"
START_RANKED_CMD = REPO_ROOT / "Start-Ranked.cmd"
START_RANKED_PS1 = REPO_ROOT / "Start-Ranked.ps1"
AGENTAPI_DEFAULT_BAT = Path(r"C:\Users\Admin\.gemini\antigravity\bin\agentapi.bat")
TZ_TW = timezone(timedelta(hours=8))

MATCH_SETTLED_RE = re.compile(r"\[學習\]\s*第\s*\d+\s*場結算\s*第\s*(\d+)\s*名")
STAGE_GOLD_RE = re.compile(r"(\d+-\d+).*?金幣\s*[=:]\s*(\d+)")
PREP_IDLE_ITEMS_RE = re.compile(r"\[備戰\].*?裝備=\[([^\]]+)\]")
PREP_STAGE_FALLBACK_RE = re.compile(r"\[(?:對局|經濟診斷|LIVE)\].*?(\d+-\d+)")
OCR_BAD_LINE_RE = re.compile(r"金幣\s*[:=]\s*(?:\?|None)|HP\s*=\s*None|回合未讀到|金幣未讀到")
DRAG_FAIL_RE = re.compile(r"拖曳.*失敗|換人.*未確認|穿裝.*未確認|未定位")
RIOT_UPDATE_TITLE_RE = re.compile(r"Updating|更新|Patching|Installing|下載|Riot Client", re.IGNORECASE)
RATE_LIMIT_RE = re.compile(
    r"429|rate[_\s-]?limit|quota|too many requests|usage limit|limit exceeded|try again later|insufficient_quota|capacity",
    re.IGNORECASE,
)
LOCK_PID_RE = re.compile(r"PID=(\d+)")

PERCEPTION_EXEC_FILES = (
    "pc_tft_fly_v3_yolo.py",
    "tft_board.py",
    "tft_orbs.py",
    "tft_carousel.py",
    "tft_recycle.py",
)

BRAIN_REWARD_FILES = (
    "tft_ppo_brain.py",
    "tft_ppo_env.py",
    "tft_think_engine.py",
    "tft_strategy.py",
    "tft_tactical_env.py",
)


def _now_str() -> str:
    return datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M:%S UTC+8")


class _TeeStream:
    """Duplicate stdout/stderr to a flushed UTF-8 log file so crashes are never silent."""

    def __init__(self, stream: Any, log_fp: Any) -> None:
        self._stream = stream
        self._log_fp = log_fp

    def write(self, data: str) -> int:
        if not data:
            return 0
        try:
            self._stream.write(data)
            self._stream.flush()
        except Exception:
            pass
        try:
            self._log_fp.write(data)
            self._log_fp.flush()
        except Exception:
            pass
        return len(data)

    def flush(self) -> None:
        for target in (self._stream, self._log_fp):
            try:
                target.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'ALIVE' }}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return "ALIVE" in (proc.stdout or "")
    except Exception:
        return False


def cleanup_stale_phase_lock() -> bool:
    """Clean stale phase.lock if its owning PID no longer exists; raise if another live PID holds it."""
    if not PHASE_LOCK_FILE.is_file():
        return False
    content = PHASE_LOCK_FILE.read_text(encoding="utf-8", errors="replace").strip()
    m = LOCK_PID_RE.search(content)
    if m:
        lock_pid = int(m.group(1))
        if lock_pid != os.getpid() and _pid_exists(lock_pid):
            raise RuntimeError(f"Another active orchestrator (PID={lock_pid}) holds {PHASE_LOCK_FILE}: {content}")
    PHASE_LOCK_FILE.unlink(missing_ok=True)
    print(f"[LOCK] Cleaned stale phase.lock ({content})")
    return True


def _set_phase(phase: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE_LOCK_FILE.write_text(f"PID={os.getpid()} PHASE={phase} TIME={_now_str()}\n", encoding="utf-8")


def _release_phase_lock() -> None:
    try:
        if PHASE_LOCK_FILE.is_file():
            content = PHASE_LOCK_FILE.read_text(encoding="utf-8", errors="replace")
            if f"PID={os.getpid()}" in content:
                PHASE_LOCK_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def is_codex_rate_limited(text: str) -> bool:
    """Return True if Codex stderr/stdout indicates rate limit, quota exhaustion, or HTTP 429."""
    return bool(RATE_LIMIT_RE.search(text or ""))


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


def _write_minimal_png(path: Path, width: int = 8, height: int = 8) -> None:
    raw = b"".join(b"\x00" + b"\x18\x18\x20" * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=1)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def capture_watchdog_screenshot(dest_path: Path = WATCHDOG_SHOT_PATH, *, allow_placeholder: bool = False) -> Path | None:
    """Capture desktop screenshot for watchdog diagnostics without crashing."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    saved = False

    # 1. Try mss + cv2
    try:
        import cv2  # type: ignore
        import mss  # type: ignore
        import numpy as np  # type: ignore

        with mss.mss() as sct:
            mon = sct.monitors[0] if len(sct.monitors) > 0 else sct.monitors[1]
            img = np.array(sct.grab(mon))[:, :, :3]
            saved = bool(cv2.imwrite(str(dest_path), img))
    except Exception:
        saved = False

    # 2. Fallback to PowerShell System.Drawing screenshot
    if not saved:
        try:
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
                "$b=[System.Windows.Forms.SystemInformation]::VirtualScreen; "
                "$bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height; "
                "$g=[System.Drawing.Graphics]::FromImage($bmp); "
                "$g.CopyFromScreen($b.Left,$b.Top,0,0,$bmp.Size); "
                f"$bmp.Save('{str(dest_path).replace(chr(39), chr(39)*2)}',[System.Drawing.Imaging.ImageFormat]::Png); "
                "$g.Dispose(); $bmp.Dispose()"
            )
            proc = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, timeout=15)
            saved = proc.returncode == 0 and dest_path.is_file()
        except Exception:
            saved = False

    # 3. Last-resort placeholder (used in headless dry-run tests)
    if not saved and allow_placeholder:
        _write_minimal_png(dest_path)
        saved = dest_path.is_file()

    if saved:
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest_path, WATCHDOG_SHOT_COPY)
        except OSError:
            pass
        return dest_path
    return None


def detect_riot_client_updating() -> dict[str, Any]:
    """Detect whether Riot Client is running an update / blocking TFT."""
    ps = (
        "$names = @('RiotClientServices','RiotClientUx','RiotClientCrashHandler','LeagueClientUx','TFTClient-Win64-Shipping'); "
        "$procs = Get-Process -Name $names -ErrorAction SilentlyContinue | "
        "Select-Object ProcessName, MainWindowTitle; "
        "$procs | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        raw = (proc.stdout or "").strip()
        items: list[dict[str, Any]] = []
        if raw:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        return {"updating": False, "tft_running": False, "riot_procs": [], "titles": []}

    riot_procs: list[str] = []
    titles: list[str] = []
    tft_running = False
    for it in items:
        name = str(it.get("ProcessName") or "")
        title = str(it.get("MainWindowTitle") or "").strip()
        if name == "TFTClient-Win64-Shipping":
            tft_running = True
        else:
            riot_procs.append(name)
        if title:
            titles.append(title)

    has_update_title = any(RIOT_UPDATE_TITLE_RE.search(t) for t in titles)
    updating = bool(riot_procs) and (has_update_title or not tft_running)
    return {
        "updating": updating,
        "tft_running": tft_running,
        "riot_procs": sorted(set(riot_procs)),
        "titles": titles[:10],
    }


def wait_for_riot_update(*, poll_sec: int = 180, max_min: float = 30.0) -> bool:
    """Poll Riot Client update state every `poll_sec` up to `max_min` minutes."""
    deadline = time.monotonic() + max(1.0, float(max_min)) * 60.0
    print(f"[WATCHDOG] Riot Client update detected. Polling every {poll_sec}s (max {max_min}m)...")
    while time.monotonic() < deadline:
        state = detect_riot_client_updating()
        if not state["updating"] or state["tft_running"]:
            print("[WATCHDOG] Riot Client update cleared or TFT client is running.")
            return True
        remaining = max(0.0, deadline - time.monotonic())
        if remaining <= 0:
            break
        time.sleep(min(float(poll_sec), remaining))
    print("[WATCHDOG] Riot Client update wait timed out.")
    return False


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
        primary_kind, primary_path = "custom", custom_cmd
    elif preferred_primary == "agy":
        primary_kind, primary_path = ("agy" if agy else None), agy
    elif preferred_primary == "gemini":
        primary_kind, primary_path = ("gemini" if gemini else None), gemini
    elif preferred_primary == "agentapi":
        primary_kind, primary_path = ("agentapi" if (agentapi and agentapi_env_ready) else None), agentapi
    else:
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


def _stage_ge_4_1(stage: str) -> bool:
    try:
        maj, mn = stage.split("-")
        return (int(maj), int(mn)) >= (4, 1)
    except (ValueError, AttributeError):
        return False


def _summarize_log_file(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    ranks = [int(m.group(1)) for m in MATCH_SETTLED_RE.finditer(text)]
    skip_hits = len(re.findall(r"\[略過\]", text))
    input_fail_hits = len(re.findall(r"\[輸入\].*未完成", text))
    unconfirmed_hits = len(re.findall(r"未確認|UNCONFIRMED", text))
    drag_fail_hits = len(DRAG_FAIL_RE.findall(text))
    err_hits = len(re.findall(r"ERROR|Exception|Traceback|失敗|錯誤", text))
    warn_hits = len(re.findall(r"WARN|WARNING|逾時|超時|timeout", text, re.IGNORECASE))

    total_ticks = 0
    total_decisions = 0
    ocr_bad = 0
    neuron_ok = 0
    gold_wastes: list[float] = []
    idle_item_stages: set[str] = set()
    cur_stage = ""

    for ln in lines:
        m_st = PREP_STAGE_FALLBACK_RE.search(ln)
        if m_st:
            cur_stage = m_st.group(1)
        if "[LIVE]" in ln:
            total_ticks += 1
            total_decisions += 1
            if "ERROR" not in ln and "Traceback" not in ln:
                neuron_ok += 1
        elif any(tag in ln for tag in ("[單場]", "[略過]", "[輸入]")):
            total_decisions += 1
        if OCR_BAD_LINE_RE.search(ln):
            ocr_bad += 1
        m_sg = STAGE_GOLD_RE.search(ln)
        if m_sg and _stage_ge_4_1(m_sg.group(1)):
            g = float(m_sg.group(2))
            gold_wastes.append(max(0.0, g - 50.0) / max(50.0, g))
        if cur_stage and PREP_IDLE_ITEMS_RE.search(ln):
            idle_item_stages.add(cur_stage)

    gold_waste_rate = round(sum(gold_wastes) / len(gold_wastes), 4) if gold_wastes else 0.0
    invalid_action_ratio = round((skip_hits + input_fail_hits + unconfirmed_hits) / float(max(1, total_decisions)), 4)
    ocr_anomaly_rate = round(ocr_bad / float(max(1, total_ticks)), 4)
    neuron_active_rate = round(min(1.0, max(0.0, neuron_ok / float(max(1, total_ticks)))), 4)

    return {
        "file": log_path.name,
        "size_bytes": log_path.stat().st_size,
        "completed_games": len(ranks),
        "ranks": ranks,
        "skip_hits": skip_hits,
        "input_fail_hits": input_fail_hits,
        "unconfirmed_hits": unconfirmed_hits,
        "drag_fail_hits": drag_fail_hits,
        "error_hits": err_hits,
        "warn_or_timeout_hits": warn_hits,
        "gold_waste_rate": gold_waste_rate,
        "idle_item_rounds": len(idle_item_stages),
        "invalid_action_ratio": invalid_action_ratio,
        "ocr_anomaly_rate": ocr_anomaly_rate,
        "neuron_active_rate": neuron_active_rate,
        "tail": [ln for ln in lines if ln.strip()][-15:],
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


def load_live_buffer(buffer_path: Path = LIVE_BUFFER_FILE) -> list[dict[str, Any]]:
    if not buffer_path.is_file():
        return []
    try:
        data = json.loads(buffer_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_live_buffer(entries: list[dict[str, Any]], buffer_path: Path = LIVE_BUFFER_FILE) -> None:
    buffer_path.parent.mkdir(parents=True, exist_ok=True)
    buffer_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def append_live_buffer(
    live_report: dict[str, Any],
    round_idx: int,
    buffer_path: Path = LIVE_BUFFER_FILE,
) -> dict[str, Any] | None:
    """Append a valid completed match to live_buffer.json. Strictly rejects aborted_infra matches."""
    if live_report.get("aborted_infra") or live_report.get("status") != "completed":
        return None
    if int(live_report.get("completed_games", 0)) < 1:
        return None

    ls = live_report.get("log_summary") or {}
    snaps = live_report.get("snapshots") or []
    snap_triggers: list[str] = []
    snap_idle_stages: set[str] = set()
    for s in snaps:
        for t in s.get("triggers", []):
            if t not in snap_triggers:
                snap_triggers.append(t)
        if int(s.get("idle_items_count") or 0) > 0 and s.get("stage"):
            snap_idle_stages.add(str(s["stage"]))

    ranks = live_report.get("ranks") or ls.get("ranks") or []
    entry = {
        "timestamp": _now_str(),
        "round": round_idx,
        "log_file": live_report.get("log_file"),
        "rank": int(ranks[-1]) if ranks else None,
        "gold_waste_rate": float(ls.get("gold_waste_rate", 0.0)),
        "idle_item_rounds": max(int(ls.get("idle_item_rounds", 0)), len(snap_idle_stages)),
        "invalid_action_ratio": float(ls.get("invalid_action_ratio", 0.0)),
        "ocr_anomaly_rate": float(ls.get("ocr_anomaly_rate", 0.0)),
        "neuron_active_rate": float(ls.get("neuron_active_rate", 1.0)),
        "skip_hits": int(ls.get("skip_hits", 0)),
        "input_fail_hits": int(ls.get("input_fail_hits", 0)),
        "unconfirmed_hits": int(ls.get("unconfirmed_hits", 0)),
        "drag_fail_hits": int(ls.get("drag_fail_hits", 0)),
        "snapshot_triggers": snap_triggers,
        "consumed_slow_track": False,
    }
    entries = load_live_buffer(buffer_path)
    entries.append(entry)
    save_live_buffer(entries, buffer_path)
    return entry


def decide_live_track(
    live_report: dict[str, Any] | None,
    buffer_entries: list[dict[str, Any]],
    *,
    brain_batch: int = 5,
) -> dict[str, Any]:
    """Dual-track noise filter:
    - `aborted_infra` -> `none` (never treated as strategy failure).
    - Fast track (1 game) -> clear perception/execution hard fault only; forbids brain/reward files.
    - Slow track (`brain_batch` valid games) -> aggregated process metrics + rank.
    - Otherwise -> `sampling_only`.
    """
    if not live_report:
        return {"track": "offline", "reason": "no_live_report", "allowed_files": [], "forbidden_files": []}
    if live_report.get("aborted_infra") or live_report.get("status") == "aborted_infra":
        return {"track": "none", "reason": "aborted_infra_excluded", "allowed_files": [], "forbidden_files": []}

    ls = live_report.get("log_summary") or {}
    snaps = live_report.get("snapshots") or []
    triggers = {t for s in snaps for t in s.get("triggers", [])}
    exec_faults = int(ls.get("skip_hits", 0)) + int(ls.get("input_fail_hits", 0)) + int(ls.get("unconfirmed_hits", 0))
    drag_fails = int(ls.get("drag_fail_hits", 0))
    ocr_rate = float(ls.get("ocr_anomaly_rate", 0.0))

    fast_reasons: list[str] = []
    if "ocr_anomaly" in triggers or ocr_rate >= 0.05:
        fast_reasons.append(f"ocr_anomaly(rate={ocr_rate:.3f})")
    if "consecutive_invalid_actions" in triggers:
        fast_reasons.append("consecutive_invalid_actions")
    if exec_faults >= 3:
        fast_reasons.append(f"exec_faults={exec_faults}")
    if drag_fails >= 2:
        fast_reasons.append(f"drag_fails={drag_fails}")

    if fast_reasons:
        return {
            "track": "fast",
            "reason": "; ".join(fast_reasons),
            "allowed_files": list(PERCEPTION_EXEC_FILES),
            "forbidden_files": list(BRAIN_REWARD_FILES),
            "target_files": ["pc_tft_fly_v3_yolo.py", "tft_board.py"],
        }

    unconsumed = [e for e in buffer_entries if not e.get("consumed_slow_track")]
    if len(unconsumed) >= max(1, int(brain_batch)):
        batch = unconsumed[-brain_batch:]
        ranks = [e["rank"] for e in batch if e.get("rank") is not None]
        n = max(1, len(batch))
        agg = {
            "games": len(batch),
            "avg_rank": round(sum(ranks) / len(ranks), 3) if ranks else None,
            "avg_gold_waste_rate": round(sum(float(e.get("gold_waste_rate", 0.0)) for e in batch) / n, 4),
            "avg_idle_item_rounds": round(sum(float(e.get("idle_item_rounds", 0.0)) for e in batch) / n, 2),
            "avg_invalid_action_ratio": round(sum(float(e.get("invalid_action_ratio", 0.0)) for e in batch) / n, 4),
            "avg_ocr_anomaly_rate": round(sum(float(e.get("ocr_anomaly_rate", 0.0)) for e in batch) / n, 4),
            "avg_neuron_active_rate": round(sum(float(e.get("neuron_active_rate", 1.0)) for e in batch) / n, 4),
        }
        return {
            "track": "slow",
            "reason": f"buffered_{len(batch)}_valid_games",
            "batch_summary": agg,
            "allowed_files": list(BRAIN_REWARD_FILES),
            "forbidden_files": [],
            "target_files": ["tft_think_engine.py", "tft_ppo_env.py"],
        }

    return {
        "track": "sampling_only",
        "reason": f"clean_game_buffer_{len(unconsumed)}_of_{brain_batch}",
        "allowed_files": [],
        "forbidden_files": [],
        "target_files": [],
    }


def run_live_ranked_session(
    *,
    games: int = 1,
    timeout_min: float = 50.0,
    heartbeat_sec: int = 30,
    stuck_sec: int = 300,
) -> dict[str, Any]:
    """Launch Start-Ranked.cmd with heartbeat watchdog, cleanly stopping python processes on exit."""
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
    aborted_infra = False
    watchdog_shot: Path | None = None
    status = "failed"
    reason = ""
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
                reason = ((err or "") + "\n" + (out or "")).strip()[:500]
                break
            time.sleep(1.0)

        if log_path is None:
            watchdog_shot = capture_watchdog_screenshot()
            return {
                "ok": False,
                "status": "aborted_infra",
                "aborted_infra": True,
                "reason": reason or "Start-Ranked.cmd did not produce a live agent log within 45s.",
                "watchdog_screenshot": str(watchdog_shot) if watchdog_shot else None,
                "completed_games": 0,
                "ranks": [],
                "timed_out": False,
                "elapsed_sec": round(time.monotonic() - start, 2),
                "log_file": None,
                "log_summary": None,
                "snapshots": [],
            }

        print(
            f"[LIVE-RANKED] Monitoring {log_path.name} "
            f"(target={games} game(s), timeout={timeout_min}m, heartbeat={heartbeat_sec}s, stuck={stuck_sec}s)..."
        )
        last_sig = (0, 0.0)
        last_progress = time.monotonic()

        while True:
            stat = log_path.stat()
            cur_sig = (stat.st_size, stat.st_mtime)
            if cur_sig != last_sig:
                last_sig = cur_sig
                last_progress = time.monotonic()

            summary = _summarize_log_file(log_path)
            if summary["completed_games"] >= games:
                status = "completed"
                print(f"[LIVE-RANKED] Completed {summary['completed_games']} game(s), ranks={summary['ranks']}.")
                break

            now = time.monotonic()
            if now - last_progress >= stuck_sec:
                aborted_infra = True
                status = "aborted_infra"
                reason = f"heartbeat_stuck_over_{stuck_sec}s"
                watchdog_shot = capture_watchdog_screenshot()
                print(f"[WATCHDOG] No log progress for {stuck_sec}s -> aborted_infra (shot={watchdog_shot}).")
                break

            if now >= deadline:
                timed_out = True
                aborted_infra = True
                status = "aborted_infra"
                reason = f"live_timeout_{timeout_min}m"
                watchdog_shot = capture_watchdog_screenshot()
                print(f"[WATCHDOG] Session timeout ({timeout_min}m) -> aborted_infra (shot={watchdog_shot}).")
                break

            if not list_live_agent_pids():
                aborted_infra = True
                status = "aborted_infra"
                reason = "agent_exited_early"
                watchdog_shot = capture_watchdog_screenshot()
                print("[WATCHDOG] Live agent exited before reaching target game count -> aborted_infra.")
                break

            remaining = max(0.5, min(float(heartbeat_sec), deadline - now))
            time.sleep(remaining)
    finally:
        unlocked = ensure_no_live_agents(timeout_sec=15.0, include_ui=False, log_path=log_path)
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
        "ok": status == "completed" and not aborted_infra,
        "status": status,
        "aborted_infra": aborted_infra,
        "reason": reason,
        "watchdog_screenshot": str(watchdog_shot) if watchdog_shot else None,
        "completed_games": log_summary["completed_games"] if log_summary else 0,
        "ranks": log_summary["ranks"] if log_summary else [],
        "timed_out": timed_out,
        "elapsed_sec": round(time.monotonic() - start, 2),
        "log_file": log_path.name if log_path else None,
        "log_summary": log_summary,
        "snapshots": snapshots,
    }


def invoke_codex_infra_recovery(
    codex_exe: str,
    screenshot_path: Path | None,
    reason: str,
    round_idx: int,
) -> tuple[bool, str]:
    """Ask Codex to resolve Riot Client update / restart / post-update UI stall ONLY."""
    out_file = REPORTS_DIR / f"codex_infra_round_{round_idx}_last.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    prompt = (
        f"[AUTO-EXP Round {round_idx} - INFRA/UPDATE TAKEOVER]\n"
        f"Live ranked stalled with status=aborted_infra, reason={reason}.\n"
        "ONLY handle the Riot Client / TFT update confirmation, client restart, or post-update UI anomaly "
        "visible in the attached screenshot.\n"
        "STRICT RULES:\n"
        "- Do NOT modify brain, reward, strategy, or evaluator code.\n"
        "- Do NOT scan the entire repository.\n"
        "- Stop immediately after resolving the client/update issue.\n"
    )
    cmd = [codex_exe, "exec", "-C", str(REPO_ROOT), "-s", "workspace-write", "--ephemeral"]
    if screenshot_path and screenshot_path.is_file():
        cmd.extend(["-i", str(screenshot_path)])
    cmd.extend(["-o", str(out_file), "-"])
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
    return proc.returncode == 0, (proc.stdout or proc.stderr).strip()[:300]


def run_live_with_watchdog(
    *,
    games: int,
    timeout_min: float,
    heartbeat_sec: int,
    stuck_sec: int,
    update_poll_sec: int,
    update_max_min: float,
    clis: dict[str, Any],
    codex_calls_used: int,
    max_codex_calls: int,
    round_idx: int,
) -> tuple[dict[str, Any], int]:
    """Run live ranked with tiered recovery: (a) wait update -> (b) retry once -> (c) Codex infra takeover."""
    report = run_live_ranked_session(
        games=games,
        timeout_min=timeout_min,
        heartbeat_sec=heartbeat_sec,
        stuck_sec=stuck_sec,
    )
    if not report.get("aborted_infra"):
        return report, codex_calls_used

    # Tier (a): Check if Riot Client is updating
    riot_state = detect_riot_client_updating()
    if riot_state.get("updating"):
        wait_for_riot_update(poll_sec=update_poll_sec, max_min=update_max_min)

    # Tier (b): Cleanly stop python live agents (preserve dashboard UI) and retry ONCE
    print("[WATCHDOG] Tier (b): Cleaning live python processes and retrying once...")
    ensure_no_live_agents(timeout_sec=15.0, include_ui=False)
    retry_report = run_live_ranked_session(
        games=games,
        timeout_min=timeout_min,
        heartbeat_sec=heartbeat_sec,
        stuck_sec=stuck_sec,
    )
    if not retry_report.get("aborted_infra"):
        return retry_report, codex_calls_used

    # Tier (c): Codex infra/update takeover if budget allows
    if clis.get("codex") and codex_calls_used < max_codex_calls:
        codex_calls_used += 1
        shot = Path(retry_report["watchdog_screenshot"]) if retry_report.get("watchdog_screenshot") else None
        print(f"[WATCHDOG] Tier (c): Invoking codex exec infra takeover (#{codex_calls_used}/{max_codex_calls})...")
        ok, msg = invoke_codex_infra_recovery(clis["codex"], shot, retry_report.get("reason", "aborted_infra"), round_idx)
        retry_report["codex_infra_recovery"] = {"ok": ok, "msg": msg}
    return retry_report, codex_calls_used


def select_bottleneck(
    baseline: dict[str, Any],
    diagnostics: dict[str, Any],
    live_report: dict[str, Any] | None = None,
    track_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select the single biggest bottleneck aligned with the active track (fast/slow/offline)."""
    if track_decision and track_decision.get("track") == "fast":
        return {
            "metric": "fast_track_perception_exec",
            "severity": 10.0,
            "value": track_decision.get("reason"),
            "target_files": track_decision.get("target_files", ["pc_tft_fly_v3_yolo.py", "tft_board.py"]),
            "goal": (
                f"FAST TRACK: Fix perception/execution hard fault ({track_decision.get('reason')}). "
                "STRICT: Do NOT modify Reward, brain architecture, or strategy weights."
            ),
            "source": "fast_track",
            "forbidden_files": list(BRAIN_REWARD_FILES),
        }

    if track_decision and track_decision.get("track") == "slow":
        agg = track_decision.get("batch_summary") or {}
        return {
            "metric": "slow_track_batch_tuning",
            "severity": 5.0,
            "value": agg,
            "target_files": track_decision.get("target_files", ["tft_think_engine.py", "tft_ppo_env.py"]),
            "goal": (
                "SLOW TRACK: Using the aggregated multi-game process metrics (gold waste, idle items, "
                "invalid actions, neuron activity, avg rank), make ONE generalizable improvement to "
                "feature encoding, legal action mask, or Reward/heuristics. No hardcoding."
            ),
            "source": "slow_track",
            "forbidden_files": [],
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
        "forbidden_files": [],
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
        "status": live_report.get("status"),
        "completed_games": live_report.get("completed_games"),
        "ranks": live_report.get("ranks"),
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
    forbidden = bottleneck.get("forbidden_files") or []
    forbidden_line = f"FORBIDDEN files in this track: {', '.join(forbidden)}\n" if forbidden else ""
    return (
        f"[AUTO-EXP Round {round_idx} - PRIMARY ({bottleneck.get('source', 'offline').upper()})]\n"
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
        f"{forbidden_line}"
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
    forbidden = bottleneck.get("forbidden_files") or []
    forbidden_line = f"FORBIDDEN files: {', '.join(forbidden)}\n" if forbidden else ""
    return (
        f"[AUTO-EXP Round {round_idx} - CODEX FALLBACK ({bottleneck.get('source', 'offline').upper()})]\n"
        "STRICT SCOPE LOCK:\n"
        "Read ONLY the following 1-2 files. DO NOT scan the entire repository. "
        "Make ONE minimal, non-cheating edit and STOP IMMEDIATELY after editing.\n"
        f"{file_list}\n"
        f"{forbidden_line}\n"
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


def run_eval_gate(
    *,
    games: int,
    device: str,
    base_ref: str = "HEAD",
    out_path: Path | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    cmd = [sys.executable, str(EVAL_GATE_SCRIPT), "--games", str(games), "--device", device, "--base-ref", base_ref]
    if fast:
        cmd.append("--fast")
    if out_path is not None:
        cmd.extend(["--output", str(out_path)])
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    b_free = base["tracks"]["free_mode"]
    c_free = cand["tracks"]["free_mode"]
    b_five = base["tracks"]["five_routes"]
    c_five = cand["tracks"]["five_routes"]
    b_s = base["summary"]
    c_s = cand["summary"]
    live_tag = f" | live_ranks={live_report['ranks']}" if (live_report and live_report.get("ranks")) else ""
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
    existing = handoff_path.read_text(encoding="utf-8", errors="replace") if handoff_path.is_file() else ""
    handoff_path.write_text("\n".join(lines) + "\n\n" + existing, encoding="utf-8")
    return lines


def _append_history(record: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def _extract_conversation_id(raw_stdout: str) -> str | None:
    """Extract conversationId from nested agentapi JSON (e.g. response.newConversation.conversationId)."""
    def _walk(obj: Any) -> str | None:
        if isinstance(obj, dict):
            for key in ("conversationId", "conversation_id"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            conv = obj.get("conversation")
            if isinstance(conv, dict) and isinstance(conv.get("id"), str) and conv["id"].strip():
                return conv["id"].strip()
            for val in obj.values():
                hit = _walk(val)
                if hit:
                    return hit
        elif isinstance(obj, list):
            for item in obj:
                hit = _walk(item)
                if hit:
                    return hit
        return None

    text = (raw_stdout or "").strip()
    if text:
        try:
            parsed = json.loads(text)
            hit = _walk(parsed)
            if hit:
                return hit
        except json.JSONDecodeError:
            # Handle JSON embedded after wrapper text
            brace = text.find("{")
            if brace >= 0:
                try:
                    parsed = json.loads(text[brace:])
                    hit = _walk(parsed)
                    if hit:
                        return hit
                except json.JSONDecodeError:
                    pass
    m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text, re.IGNORECASE)
    return m.group(0) if m else None


def is_brain_or_strategy_edit(changed_files: list[str]) -> bool:
    """Return True if any modified file touches brain/PPO/reward/strategy layers."""
    for rel in changed_files:
        name = Path(rel).name
        if name in BRAIN_REWARD_FILES or name.startswith("tft_ppo_"):
            return True
    return False


def evaluate_acceptance(
    baseline: dict[str, Any],
    cand: dict[str, Any],
    changed_files: list[str],
    *,
    live_ranked: bool = False,
) -> tuple[bool, bool, bool, str]:
    """Dual-track acceptance gate:
    - Perception/exec ("手腳／感知") edits: tests pass + anti-cheat pass + free_mode rank <= base
      + composite_score >= base (non-regression).
    - Brain/strategy edits: tests pass + anti-cheat pass + free_mode rank <= base
      + composite_score > base (strict improvement).
    Returns `(accepted, free_ok, score_ok, track_kind)`.
    """
    free_ok = cand["tracks"]["free_mode"]["avg_rank"] <= baseline["tracks"]["free_mode"]["avg_rank"]
    base_score = baseline["summary"]["composite_score"]
    cand_score = cand["summary"]["composite_score"]
    if is_brain_or_strategy_edit(changed_files):
        score_ok = cand_score > base_score
        track_kind = "brain_strategy"
    else:
        score_ok = cand_score >= base_score
        track_kind = "perception_exec"
    accepted = bool(cand["passed"]) and free_ok and score_ok
    return accepted, free_ok, score_ok, track_kind


def _invoke_agentapi(
    agentapi_path: str,
    prompt: str,
    round_idx: int,
    timeout_sec: int = 600,
    expected_file: Path | None = None,
) -> tuple[bool, str]:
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
    conv_id = _extract_conversation_id(proc.stdout)
    if not conv_id:
        return False, f"agentapi did not return conversationId: {proc.stdout[:240]}"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        time.sleep(3)
        if expected_file is not None and expected_file.is_file():
            try:
                if expected_file.read_text(encoding="utf-8", errors="ignore").strip():
                    return True, f"agentapi conversation {conv_id} wrote {expected_file.name}"
            except OSError:
                pass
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
        if any(tok in txt for tok in ('"idle"', '"completed"', '"done"', '"finished"', '"stopped"', "run_state_idle")):
            return True, f"agentapi conversation {conv_id} finished"
    return False, f"agentapi conversation {conv_id} timed out after {timeout_sec}s"


def invoke_primary(
    clis: dict[str, Any],
    prompt: str,
    round_idx: int,
    prompt_file: Path,
    *,
    timeout_sec: int = 600,
    expected_file: Path | None = None,
) -> tuple[bool, str, str]:
    if list_live_agent_pids():
        raise RuntimeError("Mutual-exclusion violation: cannot invoke code-editing agent while live ranked agent is running!")
    kind = clis.get("primary_kind")
    path = clis.get("primary_path")
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(prompt, encoding="utf-8")
    if kind == "agy" and path:
        proc = subprocess.run([path, "--print", prompt], cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
        return proc.returncode == 0, "agy", (proc.stdout or proc.stderr).strip()[:300]
    if kind == "gemini" and path:
        proc = subprocess.run([path, "-p", prompt], cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
        return proc.returncode == 0, "gemini", (proc.stdout or proc.stderr).strip()[:300]
    if kind == "agentapi" and path:
        ok, msg = _invoke_agentapi(path, prompt, round_idx, timeout_sec=timeout_sec, expected_file=expected_file)
        return ok, "agentapi", msg
    if kind == "custom" and path:
        if "{prompt_file}" in path:
            cmd = shlex.split(path.replace("{prompt_file}", str(prompt_file)))
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
        else:
            cmd = shlex.split(path)
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
        return proc.returncode == 0, "custom", (proc.stdout or proc.stderr).strip()[:300]
    return False, str(kind or "none"), "No usable primary CLI available in this environment."


def build_fallback_work_order(
    round_idx: int,
    baseline: dict[str, Any],
    bottleneck: dict[str, Any],
    failure_reasons: list[str],
) -> str:
    """Deterministic <=10-line work order used when primary CLI cannot draft one."""
    files = ", ".join(bottleneck["target_files"][:2])
    free = baseline["tracks"]["free_mode"]
    summ = baseline["summary"]
    prev = failure_reasons[-1][:140] if failure_reasons else "none"
    lines = [
        f"ROUND {round_idx} WORK ORDER",
        f"TARGET FILES: {files}",
        f"BOTTLENECK: {bottleneck['metric']} (value={bottleneck['value']})",
        f"BASELINE: free_rank={free['avg_rank']}, gold_waste={summ['gold_waste_rate']}, idle_item={summ['idle_item_rate']}, inv_act={summ['invalid_action_ratio']}",
        f"GOAL: {bottleneck['goal'][:180]}",
        f"AVOID PREVIOUS FAILURE: {prev}",
        "CONSTRAINTS: ONE minimal edit only. Read ONLY target files. No full-repo scan.",
        "ANTI-CHEAT: No hardcoded champion names, comp lists, or fixed-stage buy/roll logic.",
        "FORBIDDEN: Do NOT edit scripts/eval_gate.py, scripts/auto_orchestrator.py, or git history.",
        "STOP: Save the edit and stop immediately; do not commit/push.",
    ]
    return "\n".join(lines[:10])


def build_relay_order_prompt(
    round_idx: int,
    baseline: dict[str, Any],
    bottleneck: dict[str, Any],
    diagnostics: dict[str, Any],
    order_file: Path,
    failure_reasons: list[str],
) -> str:
    """Ask Antigravity to write a <=10-line precision work order (no code edits)."""
    handoff_head = ""
    if HANDOFF_FILE.is_file():
        handoff_head = "\n".join(HANDOFF_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[:15])
    return (
        f"[AUTO-EXP RELAY Round {round_idx} - WORK ORDER ONLY]\n"
        f"Repository: {REPO_ROOT} (branch: auto-exp)\n"
        "DO NOT EDIT ANY SOURCE CODE. ONLY write a concise work order (<= 10 lines) to:\n"
        f"{order_file}\n\n"
        f"Offline baseline: {json.dumps(baseline['summary'], ensure_ascii=False)} | free_rank={baseline['tracks']['free_mode']['avg_rank']}\n"
        f"Suggested bottleneck: {bottleneck['metric']} -> {bottleneck['target_files'][:2]}\n"
        f"Recent failures: {failure_reasons[-2:]}\n"
        f"Diagnostics: {json.dumps(diagnostics, ensure_ascii=False)[:800]}\n"
        f"HANDOFF head:\n{handoff_head[:600]}\n\n"
        "The work order MUST:\n"
        "- Be <= 10 lines\n"
        "- Lock to 1-2 target files\n"
        "- Forbid hardcoded champion names, fixed comp lists, fixed-stage buy/roll logic\n"
        "- Forbid editing scripts/eval_gate.py or scripts/auto_orchestrator.py\n"
    )


def draft_relay_work_order(
    clis: dict[str, Any],
    round_idx: int,
    baseline: dict[str, Any],
    bottleneck: dict[str, Any],
    diagnostics: dict[str, Any],
    failure_reasons: list[str],
    *,
    timeout_sec: int = 180,
) -> str:
    order_file = REPORTS_DIR / f"round_{round_idx}_order.txt"
    order_file.parent.mkdir(parents=True, exist_ok=True)
    if order_file.exists():
        order_file.unlink(missing_ok=True)
    prompt = build_relay_order_prompt(round_idx, baseline, bottleneck, diagnostics, order_file, failure_reasons)
    prompt_file = REPORTS_DIR / f"round_{round_idx}_order_prompt.txt"
    ok, label, msg = invoke_primary(clis, prompt, round_idx, prompt_file, timeout_sec=timeout_sec, expected_file=order_file)
    print(f"[RELAY] Work-order step ({label}) ok={ok}: {msg[:160]}")
    if order_file.is_file():
        lines = [ln.strip() for ln in order_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][:10]
        if lines:
            return "\n".join(lines)
    fallback = build_fallback_work_order(round_idx, baseline, bottleneck, failure_reasons)
    order_file.write_text(fallback + "\n", encoding="utf-8")
    return fallback


def prepend_handoff_failure_sync(
    round_idx: int,
    consecutive_failures: int,
    failure_reasons: list[str],
    baseline: dict[str, Any],
    handoff_path: Path = HANDOFF_FILE,
) -> list[str]:
    """Force-sync progress and failure reasons to HANDOFF.md after 2 consecutive rollbacks."""
    s = baseline["summary"]
    free = baseline["tracks"]["free_mode"]
    reason_text = " | ".join(r.replace("\n", " ")[:120] for r in failure_reasons[-2:])
    lines = [
        f"### [{_now_str()}] auto-exp Round {round_idx} — 連續 {consecutive_failures} 輪未過關（進度同步）",
        f"- 目前基準：free {free['avg_rank']:.2f} | gold {s['gold_waste_rate']:.3f} | idle {s['idle_item_rate']:.3f} | inv {s['invalid_action_ratio']:.3f} | score {s['composite_score']:.4f}",
        f"- 失敗原因：{reason_text}",
    ]
    existing = handoff_path.read_text(encoding="utf-8", errors="replace") if handoff_path.is_file() else ""
    handoff_path.write_text("\n".join(lines) + "\n\n" + existing, encoding="utf-8")
    return lines


def invoke_codex(codex_exe: str, prompt: str, round_idx: int) -> tuple[bool, str]:
    if list_live_agent_pids():
        raise RuntimeError("Mutual-exclusion violation: cannot invoke Codex while live ranked agent is running!")
    out_file = REPORTS_DIR / f"codex_round_{round_idx}_last.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # Uses local default Codex model (never hardcode -m)
    cmd = [codex_exe, "exec", "-C", str(REPO_ROOT), "-s", "workspace-write", "--ephemeral", "-o", str(out_file), "-"]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, combined[:400]


def _run_dual_track_and_watchdog_selftest(brain_batch: int) -> None:
    """Verify watchdog aborted_infra exclusion & fast/slow dual-track gating."""
    import tempfile

    print("[DRY-RUN] Verifying watchdog screenshot + aborted_infra exclusion...")
    tmp_shot = REPO_ROOT / "debug_snapshots" / "_dry_run_watchdog_stuck.png"
    shot = capture_watchdog_screenshot(tmp_shot, allow_placeholder=True)
    assert shot is not None and shot.is_file(), "Watchdog screenshot failed"
    try:
        with tempfile.TemporaryDirectory() as td:
            buf_path = Path(td) / "live_buffer.json"
            aborted = {
                "ok": False,
                "status": "aborted_infra",
                "aborted_infra": True,
                "completed_games": 0,
                "ranks": [],
                "watchdog_screenshot": str(shot),
                "log_summary": {},
                "snapshots": [],
            }
            assert append_live_buffer(aborted, 1, buf_path) is None, "aborted_infra must not enter buffer!"
            d_abort = decide_live_track(aborted, load_live_buffer(buf_path), brain_batch=brain_batch)
            assert d_abort["track"] == "none", f"Expected track=none for aborted_infra, got {d_abort}"

            # Fast track hard fault
            fault_game = {
                "ok": True,
                "status": "completed",
                "aborted_infra": False,
                "completed_games": 1,
                "ranks": [5],
                "log_file": "dry_fault.log",
                "log_summary": {
                    "gold_waste_rate": 0.02,
                    "idle_item_rounds": 1,
                    "invalid_action_ratio": 0.12,
                    "ocr_anomaly_rate": 0.08,
                    "neuron_active_rate": 0.99,
                    "skip_hits": 4,
                    "input_fail_hits": 0,
                    "unconfirmed_hits": 0,
                    "drag_fail_hits": 0,
                },
                "snapshots": [{"triggers": ["ocr_anomaly"], "stage": "3-1", "idle_items_count": 0}],
            }
            d_fast = decide_live_track(fault_game, load_live_buffer(buf_path), brain_batch=brain_batch)
            assert d_fast["track"] == "fast" and "tft_ppo_brain.py" in d_fast["forbidden_files"], f"Fast track failed: {d_fast}"

            # Clean game -> sampling_only until brain_batch reached -> slow track
            clean_game = {
                "ok": True,
                "status": "completed",
                "aborted_infra": False,
                "completed_games": 1,
                "ranks": [3],
                "log_file": "dry_clean.log",
                "log_summary": {
                    "gold_waste_rate": 0.03,
                    "idle_item_rounds": 0,
                    "invalid_action_ratio": 0.01,
                    "ocr_anomaly_rate": 0.0,
                    "neuron_active_rate": 1.0,
                    "skip_hits": 0,
                    "input_fail_hits": 0,
                    "unconfirmed_hits": 0,
                    "drag_fail_hits": 0,
                },
                "snapshots": [],
            }
            append_live_buffer(clean_game, 1, buf_path)
            d_sample = decide_live_track(clean_game, load_live_buffer(buf_path), brain_batch=brain_batch)
            assert d_sample["track"] == "sampling_only", f"Expected sampling_only, got {d_sample}"
            for i in range(2, brain_batch + 1):
                append_live_buffer(clean_game, i, buf_path)
            d_slow = decide_live_track(clean_game, load_live_buffer(buf_path), brain_batch=brain_batch)
            assert d_slow["track"] == "slow" and d_slow["batch_summary"]["games"] == brain_batch, f"Slow track failed: {d_slow}"
        print(
            f"[DRY-RUN] Watchdog & dual-track self-test PASSED "
            f"(aborted_infra->none, fault->fast, 1/{brain_batch}->sampling_only, {brain_batch}/{brain_batch}->slow)."
        )
    finally:
        for p in (tmp_shot, WATCHDOG_SHOT_COPY):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def run_dry_run(args: argparse.Namespace, clis: dict[str, Any]) -> int:
    print(f"[DRY-RUN] Started at {_now_str()} on branch 'auto-exp' (mode={args.mode}, live_ranked={args.live_ranked}, brain_batch={args.brain_batch})")
    print(f"[DRY-RUN] Real-time log active: {ORCHESTRATOR_LOG}")
    live_pids = list_live_agent_pids()
    if live_pids:
        print(f"[DRY-RUN] ERROR: residual live agent PIDs detected: {live_pids}")
        return 1
    print("[DRY-RUN] Residual live agent check: clean (0 PIDs).")

    # Verify stale phase.lock cleanup logic
    PHASE_LOCK_FILE.write_text("PID=999999 PHASE=STALE_TEST TIME=dry-run\n", encoding="utf-8")
    assert cleanup_stale_phase_lock() is True, "Stale phase.lock cleanup failed"
    print("[DRY-RUN] Stale phase.lock cleanup verified.")

    print("[DRY-RUN] CLI detection:", json.dumps(clis, ensure_ascii=False))
    probes = probe_clis(clis)
    print("[DRY-RUN] CLI probes:", json.dumps(probes, ensure_ascii=False, indent=2))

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
        print("[DRY-RUN] Riot Client state:", json.dumps(detect_riot_client_updating(), ensure_ascii=False))
        _run_dual_track_and_watchdog_selftest(args.brain_batch)

    if args.mode == "relay":
        assert is_codex_rate_limited("HTTP 429 rate limit exceeded")
        assert is_codex_rate_limited("insufficient_quota: usage limit reached")
        assert not is_codex_rate_limited("Successfully edited tft_think_engine.py")
        nested_sample = json.dumps({
            "response": {
                "newConversation": {
                    "prompt": "test",
                    "conversationId": "11111111-2222-3333-4444-555555555555",
                }
            }
        })
        assert _extract_conversation_id(nested_sample) == "11111111-2222-3333-4444-555555555555"
        print("[DRY-RUN] Codex rate-limit failover & nested agentapi JSON parser verified.")

    dry_games = args.games
    print(f"[DRY-RUN] Running real eval_gate.py --fast (games={dry_games}, device={args.device})...")
    eval_out = REPORTS_DIR / "dry_run_eval.json"
    baseline = run_eval_gate(games=dry_games, device=args.device, base_ref="HEAD", out_path=eval_out, fast=True)
    print(
        f"[DRY-RUN] eval_gate(--fast) passed={baseline['passed']} "
        f"mode={baseline['tests'].get('mode')} tests={baseline['tests']['tests_run']} "
        f"elapsed={baseline['tests']['elapsed_sec']}s sim={baseline['sim_meta']['elapsed_sec']}s "
        f"anti_cheat={baseline['anti_cheat']['passed']} "
        f"free_rank={baseline['tracks']['free_mode']['avg_rank']} "
        f"five_rank={baseline['tracks']['five_routes']['avg_rank']} "
        f"composite={baseline['summary']['composite_score']}"
    )
    if not baseline["passed"]:
        print("[DRY-RUN] ERROR: baseline eval_gate failed!", json.dumps(baseline, ensure_ascii=False, indent=2))
        return 1

    diagnostics = scan_live_diagnostics()
    bottleneck = select_bottleneck(baseline, diagnostics)
    # Dual-track threshold verification: perception/exec allows score == base, brain requires score > base
    same_cand = json.loads(json.dumps(baseline))
    acc_hand, _, _, kind_hand = evaluate_acceptance(baseline, same_cand, ["pc_tft_fly_v3_yolo.py"], live_ranked=args.live_ranked)
    acc_brain, _, _, kind_brain = evaluate_acceptance(baseline, same_cand, ["tft_think_engine.py"], live_ranked=args.live_ranked)
    assert acc_hand is True and kind_hand == "perception_exec", f"Expected perception_exec >= pass, got {(acc_hand, kind_hand)}"
    assert acc_brain is False and kind_brain == "brain_strategy", f"Expected brain_strategy == reject, got {(acc_brain, kind_brain)}"
    print("[DRY-RUN] Dual-track acceptance thresholds verified (perception_exec >= pass, brain_strategy > required).")

    if args.mode == "relay":
        if clis.get("primary_kind") == "agentapi" and clis.get("agentapi_env_ready"):
            wo = draft_relay_work_order(clis, 1, baseline, bottleneck, diagnostics, [])
        else:
            wo = build_fallback_work_order(1, baseline, bottleneck, [])
        wo_lines = wo.splitlines()
        assert len(wo_lines) <= 10, f"Work order exceeded 10 lines: {len(wo_lines)}"
        print(f"[DRY-RUN] Relay work order preview ({len(wo_lines)} lines):\n  " + "\n  ".join(wo_lines))

    print("[DRY-RUN] Testing rollback (`git checkout -- .`)...")
    pre_untracked = _untracked_snapshot()
    original_probe = EVAL_GATE_SCRIPT.read_text(encoding="utf-8")
    EVAL_GATE_SCRIPT.write_text(original_probe + "\n# auto-exp dry-run rollback probe\n", encoding="utf-8")
    if not _run_git(["diff", "--name-only"]).stdout.strip():
        EVAL_GATE_SCRIPT.write_text(original_probe, encoding="utf-8")
        print("[DRY-RUN] ERROR: git diff did not detect rollback probe edit!")
        return 1
    rollback_changes(pre_untracked)
    if _run_git(["diff", "--name-only"]).stdout.strip():
        print("[DRY-RUN] ERROR: rollback left dirty files!")
        return 1
    print("[DRY-RUN] Rollback verified clean.")

    print("[DRY-RUN] Testing HANDOFF.md 3-line prepend...")
    orig_handoff = HANDOFF_FILE.read_text(encoding="utf-8") if HANDOFF_FILE.is_file() else None
    try:
        fake_cand = json.loads(json.dumps(baseline))
        fake_cand["summary"]["composite_score"] = round(baseline["summary"]["composite_score"] + 0.1234, 4)
        written = prepend_handoff(1, "dry-run", bottleneck, baseline, fake_cand, None, HANDOFF_FILE)
        read_back = HANDOFF_FILE.read_text(encoding="utf-8").splitlines()[:3]
        assert len(written) == 3 and read_back == written, "HANDOFF prepend mismatch"
        print("[DRY-RUN] HANDOFF.md top 3 lines verified:\n  " + "\n  ".join(read_back))
    finally:
        if orig_handoff is not None:
            HANDOFF_FILE.write_text(orig_handoff, encoding="utf-8")
        elif HANDOFF_FILE.is_file():
            HANDOFF_FILE.unlink()
    if _run_git(["diff", "--name-only"]).stdout.strip():
        print("[DRY-RUN] ERROR: repo left dirty after dry-run!")
        return 1
    print("[DRY-RUN] All dry-run checks PASSED!")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unattended TFT auto-exp orchestrator")
    parser.add_argument("--mode", default="offline", choices=("offline", "relay"), help="Mode: offline or relay (Antigravity->Codex)")
    parser.add_argument("--max-rounds", type=int, default=6, help="Max auto-exp rounds (default: 6)")
    parser.add_argument("--sleep-sec", type=int, default=60, help="Seconds to sleep between rounds (default: 60)")
    parser.add_argument("--max-codex-calls", type=int, default=None, help="Max codex exec calls (default: unlimited in relay, 2 otherwise)")
    parser.add_argument("--codex-cooldown-min", type=float, default=60.0, help="Cooldown minutes when Codex hits rate limit (default: 60)")
    parser.add_argument("--games", type=int, default=None, help="Games per track for eval_gate (default: 2 in relay/dry-run, 4 otherwise)")
    parser.add_argument("--device", default="auto", help="Device for eval_gate: auto, cuda, or cpu")
    parser.add_argument("--live-ranked", action="store_true", help="Enable dual-track + watchdog live ranked loop")
    parser.add_argument("--live-games", type=int, default=1, help="Completed ranked games per round (default: 1)")
    parser.add_argument("--live-timeout-min", type=float, default=50.0, help="Timeout minutes per live ranked session (default: 50)")
    parser.add_argument("--brain-batch", type=int, default=5, help="Valid live games required for Slow Track tuning (default: 5)")
    parser.add_argument("--heartbeat-sec", type=int, default=30, help="Watchdog heartbeat interval seconds (default: 30)")
    parser.add_argument("--stuck-sec", type=int, default=300, help="No-progress threshold seconds for aborted_infra (default: 300)")
    parser.add_argument("--update-poll-sec", type=int, default=180, help="Riot update poll interval seconds (default: 180)")
    parser.add_argument("--update-max-min", type=float, default=30.0, help="Max minutes to wait for Riot update (default: 30)")
    parser.add_argument("--primary-cli", default="auto", choices=("auto", "agy", "gemini", "agentapi", "custom"))
    parser.add_argument("--primary-cli-cmd", default=None, help="Custom CLI template (optional {prompt_file})")
    parser.add_argument("--skip-push", action="store_true", help="Commit accepted rounds locally without git push")
    parser.add_argument("--dry-run", action="store_true", help="Verify CLI, fast gate, relay, watchdog, rollback, HANDOFF")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if args.games is None:
        args.games = 2 if (args.dry_run or args.mode == "relay") else 4
    if args.max_codex_calls is None:
        args.max_codex_calls = 0 if args.mode == "relay" else 2

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_out, orig_err = sys.stdout, sys.stderr
    log_fp = ORCHESTRATOR_LOG.open("a", encoding="utf-8", errors="replace")
    sys.stdout = _TeeStream(orig_out, log_fp)  # type: ignore[assignment]
    sys.stderr = _TeeStream(orig_err, log_fp)  # type: ignore[assignment]

    try:
        print(f"\n[{_now_str()}] Orchestrator PID={os.getpid()} starting args={vars(args)}")
        cleanup_stale_phase_lock()
        ensure_auto_exp_branch(require_clean=True)
        clis = detect_clis(args.primary_cli, args.primary_cli_cmd)
        if args.dry_run:
            return run_dry_run(args, clis)

        print(
            f"[AUTO-EXP] Starting loop: mode={args.mode}, live_ranked={args.live_ranked}, "
            f"max_rounds={args.max_rounds}, games={args.games}, max_codex={args.max_codex_calls or 'unlimited'}, "
            f"sleep={args.sleep_sec}s"
        )
        print("[AUTO-EXP] Detected CLIs:", json.dumps(clis, ensure_ascii=False))

        baseline: dict[str, Any] | None = None
        consecutive_failures = 0
        codex_calls_used = 0
        codex_cooldown_until = 0.0
        failure_reasons: list[str] = []

        for r in range(1, args.max_rounds + 1):
            print(f"\n=== [AUTO-EXP] Round {r}/{args.max_rounds} ({_now_str()}) ===")
            ensure_auto_exp_branch(require_clean=True)
            if list_live_agent_pids():
                ensure_no_live_agents(timeout_sec=15.0, include_ui=False)
            pre_untracked = _untracked_snapshot()

            _set_phase("OFFLINE_BASELINE")
            if baseline is None:
                print("[AUTO-EXP] Stage 1: Running fast baseline eval_gate.py --fast...")
                baseline = run_eval_gate(
                    games=args.games,
                    device=args.device,
                    base_ref="HEAD",
                    out_path=REPORTS_DIR / f"round_{r}_baseline.json",
                    fast=True,
                )
                print(
                    f"[AUTO-EXP] Baseline: passed={baseline['passed']} free={baseline['tracks']['free_mode']['avg_rank']} "
                    f"five={baseline['tracks']['five_routes']['avg_rank']} score={baseline['summary']['composite_score']} "
                    f"elapsed={baseline['tests']['elapsed_sec'] + baseline['sim_meta']['elapsed_sec']:.1f}s"
                )
                if not baseline["passed"]:
                    print("[AUTO-EXP] Baseline eval_gate FAILED. Aborting loop.")
                    return 1

            live_report: dict[str, Any] | None = None
            track_decision: dict[str, Any] | None = None
            if args.live_ranked:
                print(f"[AUTO-EXP] Stage 2: Live ranked with watchdog (games={args.live_games}, stuck={args.stuck_sec}s)...")
                live_report, codex_calls_used = run_live_with_watchdog(
                    games=args.live_games,
                    timeout_min=args.live_timeout_min,
                    heartbeat_sec=args.heartbeat_sec,
                    stuck_sec=args.stuck_sec,
                    update_poll_sec=args.update_poll_sec,
                    update_max_min=args.update_max_min,
                    clis=clis,
                    codex_calls_used=codex_calls_used,
                    max_codex_calls=args.max_codex_calls or 999999,
                    round_idx=r,
                )
                (REPORTS_DIR / f"round_{r}_live.json").write_text(
                    json.dumps(live_report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                buffered = append_live_buffer(live_report, r)
                entries = load_live_buffer()
                track_decision = decide_live_track(live_report, entries, brain_batch=args.brain_batch)
                print(
                    f"[AUTO-EXP] Stage 2 done: status={live_report['status']} ranks={live_report['ranks']} "
                    f"buffered={bool(buffered)} track={track_decision['track']} ({track_decision['reason']})"
                )
                if track_decision["track"] in ("none", "sampling_only"):
                    _append_history({
                        "time": _now_str(),
                        "round": r,
                        "agent": "none",
                        "status": track_decision["track"],
                        "reason": track_decision["reason"],
                        "live_status": live_report["status"],
                    })
                    _set_phase("IDLE")
                    if r < args.max_rounds and args.sleep_sec > 0:
                        time.sleep(args.sleep_sec)
                    continue

            _set_phase("EDITING")
            diagnostics = scan_live_diagnostics()
            bottleneck = select_bottleneck(baseline, diagnostics, live_report, track_decision)
            print(f"[AUTO-EXP] Stage 3 ({bottleneck['source']}): {bottleneck['metric']} -> {bottleneck['target_files']}")

            codex_ready = bool(clis.get("codex")) and time.monotonic() >= codex_cooldown_until
            codex_budget_ok = args.max_codex_calls == 0 or codex_calls_used < args.max_codex_calls

            if args.mode == "relay":
                _set_phase("RELAY_ORDER")
                work_order = draft_relay_work_order(clis, r, baseline, bottleneck, diagnostics, failure_reasons)
                print(f"[RELAY] Work order:\n{work_order}")
                if codex_ready and codex_budget_ok:
                    _set_phase("CODEX_EDITING")
                    codex_calls_used += 1
                    agent_label = f"relay-codex#{codex_calls_used}"
                    ok_call, call_msg = invoke_codex(clis["codex"], work_order, r)
                    if not ok_call and is_codex_rate_limited(call_msg):
                        codex_cooldown_until = time.monotonic() + args.codex_cooldown_min * 60.0
                        print(
                            f"[RELAY] Codex rate-limited! Cooling down {args.codex_cooldown_min:.0f}m "
                            "and seamlessly handing off to Antigravity..."
                        )
                        _set_phase("EDITING")
                        prompt = build_primary_prompt(r, baseline, bottleneck, diagnostics, live_report) + "\n\nWork order:\n" + work_order
                        ok_call, p_label, call_msg = invoke_primary(clis, prompt, r, REPORTS_DIR / f"round_{r}_prompt.txt")
                        agent_label = f"relay-fallback-{p_label}"
                else:
                    rem = max(0, int(codex_cooldown_until - time.monotonic()))
                    print(f"[RELAY] Codex cooling down ({rem}s remaining) or unavailable -> using Antigravity directly.")
                    _set_phase("EDITING")
                    prompt = build_primary_prompt(r, baseline, bottleneck, diagnostics, live_report) + "\n\nWork order:\n" + work_order
                    ok_call, p_label, call_msg = invoke_primary(clis, prompt, r, REPORTS_DIR / f"round_{r}_prompt.txt")
                    agent_label = f"relay-{p_label}"
            else:
                use_codex = consecutive_failures >= 2 and codex_ready and codex_budget_ok
                if use_codex:
                    _set_phase("CODEX_EDITING")
                    codex_calls_used += 1
                    agent_label = f"codex#{codex_calls_used}"
                    prompt = build_codex_prompt(r, baseline, bottleneck, failure_reasons, live_report)
                    ok_call, call_msg = invoke_codex(clis["codex"], prompt, r)
                    if not ok_call and is_codex_rate_limited(call_msg):
                        codex_cooldown_until = time.monotonic() + args.codex_cooldown_min * 60.0
                else:
                    _set_phase("EDITING")
                    prompt = build_primary_prompt(r, baseline, bottleneck, diagnostics, live_report)
                    ok_call, agent_label, call_msg = invoke_primary(clis, prompt, r, REPORTS_DIR / f"round_{r}_prompt.txt")

            print(f"[AUTO-EXP] Agent={agent_label} ok={ok_call} msg={call_msg[:260]}")
            accepted = False
            if not ok_call:
                reason = f"{agent_label} invocation failed: {call_msg[:200]}"
                rollback_changes(pre_untracked)
                failure_reasons.append(reason)
                consecutive_failures += 1
                _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "failed", "reason": reason})
            else:
                changed = [ln.strip() for ln in _run_git(["diff", "--name-only"]).stdout.splitlines() if ln.strip()]
                forbidden = set(bottleneck.get("forbidden_files") or ())
                scope_violations = sorted(f for f in changed if f in forbidden)
                if not changed:
                    reason = f"{agent_label} made no tracked file edits"
                    rollback_changes(pre_untracked)
                    failure_reasons.append(reason)
                    consecutive_failures += 1
                    _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "noop", "reason": reason})
                elif scope_violations:
                    reason = f"fast_track_scope_violation: modified forbidden files {scope_violations}"
                    rollback_changes(pre_untracked)
                    failure_reasons.append(reason)
                    consecutive_failures += 1
                    _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "rejected", "reason": reason})
                    print(f"[AUTO-EXP] REJECTED & ROLLED BACK: {reason}")
                else:
                    # Two-stage gate: --fast screening first, full unittest suite only if fast wins
                    _set_phase("OFFLINE_FAST_VERIFY")
                    cand = run_eval_gate(
                        games=args.games,
                        device=args.device,
                        base_ref="HEAD",
                        out_path=REPORTS_DIR / f"round_{r}_candidate_fast.json",
                        fast=True,
                    )
                    fast_accepted, free_ok, score_ok, track_kind = evaluate_acceptance(
                        baseline, cand, changed, live_ranked=args.live_ranked
                    )

                    if fast_accepted:
                        print(f"[AUTO-EXP] --fast passed ({track_kind})! Running FULL unittest commit gate...")
                        _set_phase("OFFLINE_FULL_VERIFY")
                        cand_full = run_eval_gate(
                            games=args.games,
                            device=args.device,
                            base_ref="HEAD",
                            out_path=REPORTS_DIR / f"round_{r}_candidate_full.json",
                            fast=False,
                        )
                        accepted, free_ok, score_ok, track_kind = evaluate_acceptance(
                            baseline, cand_full, changed, live_ranked=args.live_ranked
                        )
                        cand = cand_full

                    if accepted:
                        prepend_handoff(r, agent_label, bottleneck, baseline, cand, live_report)
                        _run_git(["add", "-u"])
                        _run_git(["add", "HANDOFF.md"])
                        _run_git(["commit", "-m", f"auto-exp(r{r}): [{bottleneck['source']}] {bottleneck['metric']} via {agent_label}"], check=True)
                        if not args.skip_push:
                            push_proc = _run_git(["push", "origin", "auto-exp"])
                            if push_proc.returncode != 0:
                                print(f"[AUTO-EXP] WARNING: git push failed: {push_proc.stderr.strip()[:200]}")
                        if track_decision and track_decision.get("track") == "slow":
                            buf = load_live_buffer()
                            unconsumed_idx = [i for i, e in enumerate(buf) if not e.get("consumed_slow_track")]
                            for idx in unconsumed_idx[-args.brain_batch:]:
                                buf[idx]["consumed_slow_track"] = True
                            save_live_buffer(buf)
                        _append_history({
                            "time": _now_str(),
                            "round": r,
                            "agent": agent_label,
                            "status": "accepted",
                            "track": bottleneck["source"],
                            "bottleneck": bottleneck["metric"],
                            "live_ranks": (live_report or {}).get("ranks"),
                            "base_score": baseline["summary"]["composite_score"],
                            "cand_score": cand["summary"]["composite_score"],
                        })
                        print(
                            f"[AUTO-EXP] ACCEPTED & PUSHED! free {baseline['tracks']['free_mode']['avg_rank']:.2f}->"
                            f"{cand['tracks']['free_mode']['avg_rank']:.2f}, score "
                            f"{baseline['summary']['composite_score']:.4f}->{cand['summary']['composite_score']:.4f}"
                        )
                        baseline = cand
                        consecutive_failures = 0
                        failure_reasons.clear()
                    else:
                        reasons: list[str] = []
                        if not cand["tests"]["passed"]:
                            reasons.append(f"unittest({cand['tests'].get('mode')}) failed (rc={cand['tests']['returncode']})")
                        if not cand["anti_cheat"]["passed"]:
                            reasons.append(f"anti_cheat failed ({len(cand['anti_cheat']['violations'])} violations)")
                        if not free_ok:
                            reasons.append(
                                f"free_mode rank regressed ({baseline['tracks']['free_mode']['avg_rank']} -> "
                                f"{cand['tracks']['free_mode']['avg_rank']})"
                            )
                        if not score_ok:
                            op = ">" if is_brain_or_strategy_edit(changed) else ">="
                            reasons.append(
                                f"composite_score failed {op} threshold ({baseline['summary']['composite_score']} -> "
                                f"{cand['summary']['composite_score']})"
                            )
                        reason = "; ".join(reasons)
                        rollback_changes(pre_untracked)
                        failure_reasons.append(reason)
                        consecutive_failures += 1
                        _append_history({"time": _now_str(), "round": r, "agent": agent_label, "status": "rejected", "reason": reason})
                        print(f"[AUTO-EXP] REJECTED & ROLLED BACK: {reason}")

            # Force progress sync to HANDOFF.md + GitHub after every 2 consecutive rollbacks
            if not accepted and consecutive_failures >= 2 and consecutive_failures % 2 == 0:
                print(f"[AUTO-EXP] {consecutive_failures} consecutive failures -> syncing HANDOFF.md to origin/auto-exp...")
                prepend_handoff_failure_sync(r, consecutive_failures, failure_reasons, baseline)
                _run_git(["add", "HANDOFF.md"])
                _run_git(["commit", "-m", f"docs(auto-exp): sync round {r} progress ({consecutive_failures} consecutive failures)"])
                if not args.skip_push:
                    push_proc = _run_git(["push", "origin", "auto-exp"])
                    if push_proc.returncode != 0:
                        print(f"[AUTO-EXP] WARNING: failure-sync push failed: {push_proc.stderr.strip()[:200]}")

            _set_phase("IDLE")
            if r < args.max_rounds and args.sleep_sec > 0:
                print(f"[AUTO-EXP] Sleeping {args.sleep_sec}s before next round...")
                time.sleep(args.sleep_sec)

        print("\n[AUTO-EXP] Loop finished.")
        return 0
    except BaseException:
        print(f"\n[FATAL] [{_now_str()}] Orchestrator crashed:\n{traceback.format_exc()}")
        return 1
    finally:
        _release_phase_lock()
        sys.stdout = orig_out
        sys.stderr = orig_err
        try:
            log_fp.flush()
            log_fp.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
