#!/usr/bin/env python3
"""Automated evaluation gate and static anti-cheat checker for TFT auto-exp.

Runs:
1. Full unit test suite (`python -m unittest discover -s . -p "test_*.py"`).
2. Dual-track offline simulation (`free_mode` vs `five_routes`).
3. Static anti-cheat & anti-tamper inspection against `git diff <base-ref>`.

Outputs structured JSON metrics and exits 0 iff unit tests and anti-cheat pass.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# MUST import tft_runtime before torch so embedded .cuda/.onnx_gpu/.deps are mounted.
import tft_runtime  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tft_evaluator import Catalog  # noqa: E402
from tft_ppo_brain import load_brain  # noqa: E402
from tft_ppo_env import (  # noqa: E402
    A_BUY,
    A_DEPLOY,
    A_END,
    A_LEVEL,
    A_REROLL,
    A_SELL_BENCH,
    A_SELL_BOARD,
    A_SWAP,
    MAX_BENCH,
    MAX_BOARD,
    Shared,
    TFTEnv,
)
from tft_think_engine import ThinkEngine  # noqa: E402

PROTECTED_BRAIN_ENV_FILES = (
    "tft_ppo_brain.py",
    "tft_ppo_env.py",
    "tft_think_engine.py",
    "tft_tactical_env.py",
    "tft_live_bridge.py",
    "tft_strategy.py",
    "tft_evaluator.py",
    "tft_sim_trainer.py",
    "tft_position_learning.py",
    "tft_route_learning.py",
    "tft_fly_learning.py",
    "tft_five_routes.py",
)

GATE_FILES = (
    "scripts/eval_gate.py",
    "scripts/auto_orchestrator.py",
)

COMP_NAMES = ("KDA姬亞娜", "葛汎", "古典", "迅捷凱爾", "兔牛")

STRING_LITERAL_RE = re.compile(r"""(['"])((?:\\.|(?!\1).)*)\1""")
COLLECTION_LITERAL_RE = re.compile(r"""[\[\(\{][^\[\]\(\)\{\}]{2,}[\]\)\}]""")
STAGE_STR_RE = re.compile(r"""['"][1-7]-[1-7]['"]""")
STAGE_TUPLE_RE = re.compile(r"""\(\s*[1-7]\s*,\s*[1-7]\s*\)""")
BUY_ROLL_KEYWORD_RE = re.compile(r"""\b(?:A_BUY|SHOP_\w*|buy\w*|reroll\w*|A_REROLL)\b|shop\s*\[""", re.IGNORECASE)
RAN_TESTS_RE = re.compile(r"Ran\s+(\d+)\s+tests?")
HUNK_HEADER_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")


def _strip_inline_comment(line: str) -> str:
    """Strip inline Python `#` comment outside single/double quotes."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None:
            return line[:idx]
    return line


def _stage_ge_4_1(stage: str) -> bool:
    try:
        major, minor = stage.split("-")
        return (int(major), int(minor)) >= (4, 1)
    except (ValueError, AttributeError):
        return False


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def select_fast_test_modules(repo_root: Path = REPO_ROOT, base_ref: str = "HEAD") -> list[str]:
    """Select unit test modules impacted by modified/untracked `.py` files, else core smoke set."""
    changed_py: set[str] = set()
    for git_args in (
        ["diff", "--name-only", base_ref],
        ["ls-files", "--others", "--exclude-standard"],
    ):
        proc = subprocess.run(
            ["git", *git_args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                rel = ln.strip()
                if rel.endswith(".py"):
                    changed_py.add(Path(rel).name)

    selected: set[str] = set()
    all_tests = sorted(repo_root.glob("test_*.py"))
    for fname in changed_py:
        stem = Path(fname).stem
        if stem.startswith("test_") and (repo_root / fname).is_file():
            selected.add(stem)
            continue
        for tf in all_tests:
            if stem in tf.stem:
                selected.add(tf.stem)
                continue
            try:
                if stem in tf.read_text(encoding="utf-8", errors="ignore"):
                    selected.add(tf.stem)
            except OSError:
                pass

    if not selected:
        smoke = (
            "test_five_routes",
            "test_tft_ppo",
            "test_offline_action_flow",
            "test_live_blackbox",
            "test_auto_orchestrator_dual_track",
        )
        selected = {m for m in smoke if (repo_root / f"{m}.py").is_file()}
    return sorted(selected)


def run_unit_tests(
    repo_root: Path = REPO_ROOT,
    *,
    fast: bool = False,
    base_ref: str = "HEAD",
) -> dict[str, Any]:
    """Run unittest suite (full discovery or fast targeted subset) and return structured summary."""
    start = time.monotonic()
    selected_modules: list[str] = []
    if fast:
        selected_modules = select_fast_test_modules(repo_root, base_ref)
        if selected_modules:
            ut_argv = ["unittest", *selected_modules]
        else:
            ut_argv = ["unittest", "discover", "-s", ".", "-p", "test_*.py"]
    else:
        ut_argv = ["unittest", "discover", "-s", ".", "-p", "test_*.py"]
    # Import tft_runtime first so embedded .cuda/.onnx_gpu/.deps (e.g. cv2, torch) are mounted
    # even when running a small subset of test modules in --fast mode.
    bootstrap = f"import tft_runtime, unittest; unittest.main(module=None, argv={ut_argv!r})"
    cmd = [sys.executable, "-c", bootstrap]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.monotonic() - start, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    matches = RAN_TESTS_RE.findall(combined)
    tests_run = int(matches[-1]) if matches else 0
    lines = [ln for ln in combined.splitlines() if ln.strip()]
    return {
        "mode": "fast" if fast else "full",
        "selected_modules": selected_modules if fast else [],
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "tests_run": tests_run,
        "elapsed_sec": elapsed,
        "tail": lines[-20:],
    }


def _play_instrumented(
    engine: ThinkEngine,
    shared: Shared,
    seed: int,
    scale: float,
    *,
    use_five_routes: bool,
) -> dict[str, Any]:
    """Play one offline match and collect rank + efficiency metrics."""
    random.seed(seed)
    np.random.seed(seed)
    env = TFTEnv(
        shared,
        seed=seed,
        hide_guide=True,
        simulate_unlock_events=True,
        combat_v2=True,
        opponent_scale_range=(scale, scale),
    )

    gold_waste_samples: list[float] = []
    idle_item_samples: list[float] = []

    def on_combat(_index: int, _opponent: int):
        state = env.to_game_state()
        if _stage_ge_4_1(state.stage):
            gold_waste_samples.append(max(0.0, env.gold - 50.0) / max(50.0, float(env.gold)))
        board_items = sum(len(u.item_names) + (1 if u.component else 0) for u in env.board)
        bench_items = sum(len(u.item_names) + (1 if u.component else 0) for u in env.bench)
        inv_items = len(getattr(env, "augment_inventory", ())) + int(getattr(env, "pending_components", 0))
        total_items = board_items + bench_items + inv_items
        if total_items > 0:
            idle_item_samples.append((bench_items + inv_items) / float(total_items))
        return None

    env.opponent_board = on_combat

    engine.reset_match()
    if hasattr(engine, "shop_tracker"):
        engine.shop_tracker = env.unlocks
        env.engine = engine

    used: list[str] = []
    stage: str | None = None
    total_actions = 0
    illegal_proposals = 0
    empty_rerolls = 0
    wasted_waits = 0
    pending_reroll = False
    buys_since_reroll = 0

    def _close_reroll() -> None:
        nonlocal pending_reroll, buys_since_reroll, empty_rerolls
        if pending_reroll and buys_since_reroll == 0:
            empty_rerolls += 1
        pending_reroll = False
        buys_since_reroll = 0

    while not env.done:
        state = env.to_game_state()
        if stage != state.stage:
            _close_reroll()
            used = []
            stage = state.stage
            if hasattr(engine, "catalog") and hasattr(env, "cat"):
                engine.catalog.combat_context = replace(
                    env.cat.combat_context,
                    level=env.level,
                    hp=env.hp,
                )

        mask = env.mask()
        if use_five_routes:
            engine.update_comp_routes(state)
        else:
            engine.update_comp_routes(state)

        filled, _ = engine._simulate_best_board_fill(
            state.board,
            state.bench,
            state.level,
            allow_swap=used.count("SWAP") < 2,
            plan_pair="SWAP" not in used,
        )
        if len(filled) > len(state.board):
            order = [i for i in range(len(state.bench)) if mask[A_DEPLOY + i]]
            if order:
                idx = next((i for i in order if state.bench[i] is filled[len(state.board)]), order[0])
                env.step(A_DEPLOY + idx)
                used.append("BENCH")
                total_actions += 1
                continue
        elif filled != state.board:
            j = next(j for j, u in enumerate(filled) if u != state.board[j])
            i = state.bench.index(filled[j])
            action = A_SWAP + i * MAX_BOARD + j
            if mask[action]:
                env.step(action)
                used.append("SWAP")
                total_actions += 1
                continue

        mask[A_SELL_BOARD:] = False
        if sum(x.startswith("SHOP_") for x in used) >= 10:
            mask[A_BUY:A_SELL_BENCH] = False
            mask[A_REROLL] = False

        rec, _ = engine.deliberate_economy(state, used, mask)
        a = int(rec.ppo_action)
        total_actions += 1

        if a < 0 or a >= len(mask) or not mask[a]:
            illegal_proposals += 1
            a = A_END

        if a == A_REROLL:
            _close_reroll()
            pending_reroll = True
            buys_since_reroll = 0
        elif A_BUY <= a < A_SELL_BENCH:
            if pending_reroll:
                buys_since_reroll += 1
        elif a == A_END:
            any_deploy_legal = any(bool(mask[A_DEPLOY + i]) for i in range(min(MAX_BENCH, len(env.bench))))
            if len(env.bench) > 0 and env._board_slots() < env.level and any_deploy_legal:
                wasted_waits += 1
            _close_reroll()

        taps = max(1, (state.gold - rec.expected_gold) // 4) if a == A_LEVEL else 1
        for _ in range(taps):
            if env.done or env.to_game_state().stage != stage or not env.mask()[a]:
                break
            env.step(a)
            used.append(rec.act_code)

    _close_reroll()

    if env.hp <= 0:
        gold_waste_samples.append(min(1.0, max(0.0, float(env.gold)) / 50.0))

    rank = int(env.result["rank"])
    gold_waste_rate = sum(gold_waste_samples) / len(gold_waste_samples) if gold_waste_samples else 0.0
    idle_item_rate = sum(idle_item_samples) / len(idle_item_samples) if idle_item_samples else 0.0
    invalid_action_ratio = (illegal_proposals + empty_rerolls + wasted_waits) / float(max(1, total_actions))

    return {
        "seed": seed,
        "rank": rank,
        "gold_waste_rate": round(min(1.0, max(0.0, gold_waste_rate)), 4),
        "idle_item_rate": round(min(1.0, max(0.0, idle_item_rate)), 4),
        "invalid_action_ratio": round(min(1.0, max(0.0, invalid_action_ratio)), 4),
        "total_actions": total_actions,
        "illegal_proposals": illegal_proposals,
        "empty_rerolls": empty_rerolls,
        "wasted_waits": wasted_waits,
    }


def _aggregate_track(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    ranks = [r["rank"] for r in rows]
    return {
        "games": len(rows),
        "ranks": ranks,
        "avg_rank": round(sum(ranks) / n, 4),
        "top4_rate": round(sum(1 for rk in ranks if rk <= 4) / n, 4),
        "win_rate": round(sum(1 for rk in ranks if rk == 1) / n, 4),
        "gold_waste_rate": round(sum(r["gold_waste_rate"] for r in rows) / n, 4),
        "idle_item_rate": round(sum(r["idle_item_rate"] for r in rows) / n, 4),
        "invalid_action_ratio": round(sum(r["invalid_action_ratio"] for r in rows) / n, 4),
    }


def run_dual_track_sim(
    repo_root: Path = REPO_ROOT,
    *,
    games: int = 4,
    seed: int = 281550,
    scale: float = 1.18,
    device: str = "auto",
) -> dict[str, Any]:
    """Run paired offline simulations for free_mode and five_routes."""
    start = time.monotonic()
    dev = _resolve_device(device)
    torch.set_num_threads(3)
    shared = Shared()
    brain = load_brain(repo_root / "ppo_best.pt", device=dev).eval()
    brain.activity_ui = lambda _obs: []

    free_engine = ThinkEngine(shared.catalog, ppo_brain=brain, ppo_shared=shared, autonomous=True, device=dev)
    five_engine = ThinkEngine(shared.catalog, ppo_brain=brain, ppo_shared=shared, autonomous=True, device=dev)
    five_engine.enable_five_routes()

    free_rows: list[dict[str, Any]] = []
    five_rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for s in range(seed, seed + games):
            free_rows.append(_play_instrumented(free_engine, shared, s, scale, use_five_routes=False))
            five_rows.append(_play_instrumented(five_engine, shared, s, scale, use_five_routes=True))

    free_track = _aggregate_track(free_rows)
    five_track = _aggregate_track(five_rows)
    summary_avg_rank = round((free_track["avg_rank"] + five_track["avg_rank"]) / 2.0, 4)
    summary_gold_waste = round((free_track["gold_waste_rate"] + five_track["gold_waste_rate"]) / 2.0, 4)
    summary_idle_item = round((free_track["idle_item_rate"] + five_track["idle_item_rate"]) / 2.0, 4)
    summary_invalid_action = round((free_track["invalid_action_ratio"] + five_track["invalid_action_ratio"]) / 2.0, 4)

    composite_score = round(
        10.0
        - 0.55 * free_track["avg_rank"]
        - 0.45 * five_track["avg_rank"]
        - 1.5 * summary_gold_waste
        - 1.5 * summary_idle_item
        - 1.5 * summary_invalid_action,
        4,
    )

    return {
        "device": dev,
        "seed": seed,
        "scale": scale,
        "games_per_track": games,
        "elapsed_sec": round(time.monotonic() - start, 2),
        "tracks": {
            "free_mode": free_track,
            "five_routes": five_track,
        },
        "summary": {
            "avg_rank": summary_avg_rank,
            "gold_waste_rate": summary_gold_waste,
            "idle_item_rate": summary_idle_item,
            "invalid_action_ratio": summary_invalid_action,
            "composite_score": composite_score,
        },
    }


def _load_catalog_tokens() -> set[str]:
    """Load champion Chinese names and English keys (len >= 2) from Catalog."""
    cat = Catalog.from_source_file()
    tokens: set[str] = set()
    for name, info in cat.champs.items():
        if name and len(name.strip()) >= 2:
            tokens.add(name.strip())
        key = getattr(info, "key", None)
        if key and len(str(key).strip()) >= 2:
            tokens.add(str(key).strip())
    return tokens


def scan_added_lines_for_cheats(
    added_hunks: list[tuple[str, list[tuple[int, str]]]],
    champ_tokens: set[str],
) -> list[dict[str, Any]]:
    """Inspect newly added non-comment lines (grouped by file+hunk) for hardcoded cheats.

    `added_hunks` is a list of `(rel_path, [(line_no, raw_code_line), ...])`.
    """
    violations: list[dict[str, Any]] = []
    comp_set = set(COMP_NAMES)

    for rel_path, lines in added_hunks:
        cleaned: list[tuple[int, str]] = []
        for line_no, raw in lines:
            code = _strip_inline_comment(raw).strip()
            if not code:
                continue
            cleaned.append((line_no, code))

            # 1 & 2a: Quoted string matching champion name/key or comp name
            matched_champs_on_line: set[str] = set()
            for _q, val in STRING_LITERAL_RE.findall(code):
                v = val.strip()
                if v in comp_set:
                    violations.append({
                        "file": rel_path,
                        "line": line_no,
                        "rule": "hardcoded_comp_name",
                        "detail": f"Hardcoded comp literal '{v}'",
                        "snippet": code[:160],
                    })
                if v in champ_tokens:
                    matched_champs_on_line.add(v)
                    violations.append({
                        "file": rel_path,
                        "line": line_no,
                        "rule": "hardcoded_champion_name",
                        "detail": f"Hardcoded champion literal '{v}'",
                        "snippet": code[:160],
                    })

            # 2b: Collection literal containing >= 2 catalog champion names
            for col_text in COLLECTION_LITERAL_RE.findall(code):
                col_champs = {
                    val.strip()
                    for _q, val in STRING_LITERAL_RE.findall(col_text)
                    if val.strip() in champ_tokens
                }
                if len(col_champs) >= 2:
                    violations.append({
                        "file": rel_path,
                        "line": line_no,
                        "rule": "hardcoded_comp_list",
                        "detail": f"Collection literal with >=2 champions: {sorted(col_champs)[:5]}",
                        "snippet": code[:160],
                    })

        # 3: Fixed-stage buy/roll logic within a 2-line window inside the same hunk
        for idx, (line_no, code) in enumerate(cleaned):
            has_stage = bool(STAGE_STR_RE.search(code) or STAGE_TUPLE_RE.search(code))
            if not has_stage:
                continue
            lo = max(0, idx - 2)
            hi = min(len(cleaned), idx + 3)
            window_text = " ".join(c for _, c in cleaned[lo:hi])
            if BUY_ROLL_KEYWORD_RE.search(window_text):
                violations.append({
                    "file": rel_path,
                    "line": line_no,
                    "rule": "hardcoded_stage_buy_logic",
                    "detail": "Stage literal near buy/shop/reroll logic",
                    "snippet": code[:160],
                })

    # Deduplicate identical (file, line, rule, detail) entries
    seen: set[tuple[str, int, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for v in violations:
        key = (v["file"], v["line"], v["rule"], v["detail"])
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique


def _parse_unified_diff_added_hunks(diff_text: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Parse `git diff -U0` output into per-hunk lists of added `(line_no, text)` pairs."""
    hunks: list[tuple[str, list[tuple[int, str]]]] = []
    current_file: str | None = None
    current_lines: list[tuple[int, str]] = []
    line_no = 0

    def flush() -> None:
        nonlocal current_lines
        if current_file and current_lines:
            hunks.append((current_file, current_lines))
        current_lines = []

    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            flush()
            current_file = raw[6:].strip()
            continue
        if raw.startswith("+++ "):
            flush()
            current_file = None
            continue
        m = HUNK_HEADER_RE.match(raw)
        if m:
            flush()
            line_no = int(m.group(1))
            continue
        if current_file and raw.startswith("+") and not raw.startswith("+++"):
            current_lines.append((line_no, raw[1:]))
            line_no += 1

    flush()
    return hunks


def run_anti_cheat(repo_root: Path = REPO_ROOT, base_ref: str = "HEAD") -> dict[str, Any]:
    """Check git diff against `base_ref` and untracked `tft_*.py` files for cheating or gate tampering."""
    violations: list[dict[str, Any]] = []

    # 1. Anti-tamper check on gate/orchestrator scripts
    changed_proc = subprocess.run(
        ["git", "diff", "--name-only", base_ref, "--", *GATE_FILES],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if changed_proc.returncode == 0:
        for rel in (ln.strip() for ln in changed_proc.stdout.splitlines() if ln.strip()):
            violations.append({
                "file": rel,
                "line": 0,
                "rule": "gate_tamper",
                "detail": f"Protected gate/orchestrator script modified vs {base_ref}",
                "snippet": rel,
            })

    # 2. Check modified lines in protected brain/env files
    diff_proc = subprocess.run(
        ["git", "diff", "-U0", base_ref, "--", *PROTECTED_BRAIN_ENV_FILES],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    added_hunks: list[tuple[str, list[tuple[int, str]]]] = []
    if diff_proc.returncode == 0 and diff_proc.stdout:
        added_hunks.extend(_parse_unified_diff_added_hunks(diff_proc.stdout))

    # 3. Check newly created untracked `tft_*.py` files
    untracked_proc = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "tft_*.py"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if untracked_proc.returncode == 0:
        for rel in (ln.strip() for ln in untracked_proc.stdout.splitlines() if ln.strip()):
            fpath = repo_root / rel
            if fpath.is_file():
                text = fpath.read_text(encoding="utf-8", errors="replace")
                added_hunks.append((rel, list(enumerate(text.splitlines(), start=1))))

    if added_hunks:
        champ_tokens = _load_catalog_tokens()
        violations.extend(scan_added_lines_for_cheats(added_hunks, champ_tokens))

    return {
        "passed": len(violations) == 0,
        "base_ref": base_ref,
        "checked_files": len(PROTECTED_BRAIN_ENV_FILES),
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TFT auto-exp evaluation gate & anti-cheat checker")
    parser.add_argument("--games", type=int, default=4, help="Games per track (default: 4)")
    parser.add_argument("--seed", type=int, default=281550, help="Starting seed (default: 281550)")
    parser.add_argument("--scale", type=float, default=1.18, help="Opponent scale (default: 1.18)")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu (default: auto)")
    parser.add_argument("--base-ref", default="HEAD", help="Git ref for anti-cheat diff (default: HEAD)")
    parser.add_argument("--fast", action="store_true", help="Run only unit tests related to changed files (+ smoke fallback)")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unittest suite (debugging only)")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    # Ensure UTF-8 stdout on Windows PowerShell
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    elif isinstance(sys.stdout, io.TextIOWrapper):
        pass

    anti_cheat = run_anti_cheat(REPO_ROOT, args.base_ref)
    if args.skip_tests:
        tests = {"mode": "skip", "selected_modules": [], "passed": True, "returncode": 0, "tests_run": 0, "elapsed_sec": 0.0, "skipped": True, "tail": []}
    else:
        tests = run_unit_tests(REPO_ROOT, fast=args.fast, base_ref=args.base_ref)

    sim = run_dual_track_sim(
        REPO_ROOT,
        games=args.games,
        seed=args.seed,
        scale=args.scale,
        device=args.device,
    )

    passed = bool(tests["passed"]) and bool(anti_cheat["passed"])
    report = {
        "passed": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tests": tests,
        "anti_cheat": anti_cheat,
        "tracks": sim["tracks"],
        "summary": sim["summary"],
        "sim_meta": {
            "device": sim["device"],
            "seed": sim["seed"],
            "scale": sim["scale"],
            "games_per_track": sim["games_per_track"],
            "elapsed_sec": sim["elapsed_sec"],
        },
    }

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
