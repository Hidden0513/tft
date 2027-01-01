"""Live ranked blackbox snapshot recorder for TFT unattended auto-exp.

Saves paired game-frame PNG + OCR/YOLO/decision JSON files under
`debug_snapshots/<session_id>/` when anomaly or milestone triggers fire:
  1. `consecutive_invalid_actions` (>= 2 consecutive invalid/skipped/unconfirmed actions)
  2. `idle_items_over_2_rounds` (unequipped items present across > 2 distinct stages)
  3. `ocr_anomaly` (missing or out-of-range gold/hp while in an active stage)
  4. `stage_transition` (entering 2-1, 3-2, 4-1, or 5-1)

Caps each session folder at `max_snapshots` (default 20), rotating oldest pairs out.
All I/O errors are caught so live gameplay is never disrupted.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import time
from typing import Any, Sequence
import zlib

MILESTONE_STAGES = frozenset({"2-1", "3-2", "4-1", "5-1"})


def _write_png_fallback(path: Path, frame: Any) -> bool:
    """Minimal stdlib PNG writer for uint8 HxWx3 BGR numpy arrays when cv2 is unavailable."""
    try:
        import numpy as np

        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, [2, 1, 0]]
        else:
            return False
        height, width, _ = rgb.shape
        raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=1)) + chunk(b"IEND", b"")
        path.write_bytes(png)
        return True
    except Exception:
        return False


def _save_png(path: Path, frame: Any) -> bool:
    try:
        import cv2  # type: ignore

        return bool(cv2.imwrite(str(path), frame))
    except Exception:
        return _write_png_fallback(path, frame)


class BlackboxRecorder:
    """Triggers and rotates paired PNG + JSON snapshots for live ranked debugging."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        session_id: str | None = None,
        max_snapshots: int = 20,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.max_snapshots = max(1, int(max_snapshots))
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S")
        self.session_dir = self.root_dir / self.session_id
        self.seq = 0
        self.consecutive_invalid = 0
        self.last_invalid_reason = ""
        self.idle_item_stages: set[str] = set()
        self.idle_triggered_stages: set[str] = set()
        self.ocr_anomaly_stages: set[str] = set()
        self.stage_transition_seen: set[str] = set()
        self.captured_pairs: list[tuple[Path, Path]] = []

    def reset_match(self, session_id: str | None = None) -> None:
        """Start a fresh session folder and clear per-match counters."""
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S")
        self.session_dir = self.root_dir / self.session_id
        self.seq = 0
        self.consecutive_invalid = 0
        self.last_invalid_reason = ""
        self.idle_item_stages.clear()
        self.idle_triggered_stages.clear()
        self.ocr_anomaly_stages.clear()
        self.stage_transition_seen.clear()
        self.captured_pairs.clear()

    def note_action_outcome(self, *, ok: bool, reason: str = "") -> None:
        """Track consecutive invalid/skipped/unconfirmed actions."""
        if ok:
            self.consecutive_invalid = 0
            self.last_invalid_reason = ""
        else:
            self.consecutive_invalid += 1
            self.last_invalid_reason = str(reason or "invalid_action")

    def _evaluate_triggers(
        self,
        *,
        stage: str,
        hp: int | None,
        gold: int | None,
        idle_items_count: int,
    ) -> list[str]:
        triggers: list[str] = []

        # 1. Two consecutive invalid/skipped/unconfirmed actions
        if self.consecutive_invalid >= 2:
            triggers.append("consecutive_invalid_actions")
            self.consecutive_invalid = 0

        # 2. Unequipped items idle across more than 2 distinct stages
        if idle_items_count > 0 and stage:
            self.idle_item_stages.add(stage)
            if len(self.idle_item_stages) > 2 and stage not in self.idle_triggered_stages:
                triggers.append("idle_items_over_2_rounds")
                self.idle_triggered_stages.add(stage)
        elif idle_items_count <= 0:
            self.idle_item_stages.clear()

        # 3. OCR anomaly during an active stage
        if stage:
            bad_gold = gold is None or gold < 0 or gold > 500
            bad_hp = hp is None or hp < 0 or hp > 100
            if (bad_gold or bad_hp) and stage not in self.ocr_anomaly_stages:
                triggers.append("ocr_anomaly")
                self.ocr_anomaly_stages.add(stage)

        # 4. Milestone stage transitions
        if stage in MILESTONE_STAGES and stage not in self.stage_transition_seen:
            triggers.append("stage_transition")
            self.stage_transition_seen.add(stage)

        return triggers

    def _rotate(self) -> None:
        while len(self.captured_pairs) > self.max_snapshots:
            old_png, old_json = self.captured_pairs.pop(0)
            for p in (old_png, old_json):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

    def observe(
        self,
        *,
        frame: Any,
        stage: str | None,
        hp: int | None,
        gold: int | None,
        shop_names: Sequence[str] | None,
        dets: dict[str, Any] | None,
        act_code: str,
        act_label: str,
        decision_summary: str = "",
        idle_items_count: int = 0,
        used: Sequence[str] = (),
    ) -> Path | None:
        """Evaluate triggers and save PNG + JSON pair if any trigger fires."""
        try:
            stage_str = str(stage or "").strip()
            triggers = self._evaluate_triggers(
                stage=stage_str,
                hp=hp,
                gold=gold,
                idle_items_count=int(idle_items_count or 0),
            )
            if not triggers or frame is None:
                return None

            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.seq += 1
            reason = triggers[0]
            stem = f"{self.seq:04d}_{reason}"
            png_path = self.session_dir / f"{stem}.png"
            json_path = self.session_dir / f"{stem}.json"

            _save_png(png_path, frame)
            yolo_counts: dict[str, int] = {}
            if isinstance(dets, dict):
                for k, v in dets.items():
                    try:
                        yolo_counts[str(k)] = len(v)
                    except TypeError:
                        yolo_counts[str(k)] = 0

            payload = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "session_id": self.session_id,
                "stage": stage_str,
                "hp": hp,
                "gold": gold,
                "shop_names": [str(s) for s in (shop_names or ())],
                "yolo_counts": yolo_counts,
                "act_code": str(act_code),
                "act_label": str(act_label),
                "decision_summary": str(decision_summary or ""),
                "idle_items_count": int(idle_items_count or 0),
                "last_invalid_reason": self.last_invalid_reason,
                "used": [str(u) for u in (used or ())],
                "triggers": triggers,
                "image_file": png_path.name,
            }
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.captured_pairs.append((png_path, json_path))
            self._rotate()
            return json_path
        except Exception as exc:
            print(f"[黑盒子] 截圖記錄略過：{exc}")
            return None
