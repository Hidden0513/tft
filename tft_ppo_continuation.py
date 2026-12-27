"""Offline PPO continuation. Keep the last completed batch separate from selection.

Start with latest = dict(path=..., sha256=..., batch=..., width="24576").
Copy latest["path"] to an isolated trial.pt. Use Continuation(latest, work, 128)
as trainer.train(args, continuation=stream). After evaluation, store stream.result
as data["continuation"] and atomically persist accepted_latest(work, latest, data)
as the new latest, even if the candidate does not pass the promotion screen.
"""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import statistics

import torch


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_adam(state):
    if not state["state"]:
        raise ValueError("Empty Adam state")
    for entry in state["state"].values():
        for key in ("step", "exp_avg", "exp_avg_sq"):
            if not torch.isfinite(entry[key]).all():
                raise ValueError("Non-finite Adam state")


@dataclass
class Continuation:
    """Pass to train() only with a disposable copy of the latest offline checkpoint.

    The first batch starts a new optimizer. Subsequent batches require the entire
    descriptor returned by publish(), including the two file hashes.
    """
    previous: dict
    directory: Path
    decay_updates: int

    def restore(self, checkpoint, opt, args):
        if not (args.resume and args.no_bc and args.bc_games == args.dagger_games == 0
                and args.autonomous_prob == 1 and args.eval_every == args.updates
                and args.updates > 0 and self.decay_updates > 0):
            raise ValueError("Continuation requires autonomous resume and a single final save")
        if (Path(checkpoint).resolve().parent != self.directory.resolve()
                or Path(checkpoint).name in ("ppo_best.pt", "resume_a.pt", "resume_b.pt")
                or Path(checkpoint).name == self.previous.get("path")):
            raise ValueError("Expected an isolated training copy")
        prev = self.previous
        if digest(checkpoint) != prev["sha256"]:
            raise ValueError("Wrong source checkpoint")
        if "adam" not in prev:
            if prev.get("completed", 0) or "adam_sha256" in prev:
                raise ValueError("Incomplete training descriptor")
            return 0
        path = self.directory / prev["adam"]
        if digest(path) != prev["adam_sha256"]:
            raise ValueError("Adam checksum mismatch")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["checkpoint"] != prev["sha256"] or data["completed"] != prev["completed"]
                or data["decay_updates"] != self.decay_updates):
            raise ValueError("Adam state does not match checkpoint or schedule")
        _check_adam(data["optimizer"])
        opt.load_state_dict(data["optimizer"])
        return data["completed"]

    def publish(self, checkpoint, opt, completed):
        """Stage into the inactive slot. Commit the descriptor only after validation."""
        name = "resume_b" if self.previous.get("path") == "resume_a.pt" else "resume_a"
        target = self.directory / (name + ".pt")
        adam = self.directory / (name + ".adam")
        state = opt.state_dict()
        _check_adam(state)
        fingerprint = digest(checkpoint)
        if fingerprint == self.previous["sha256"] or completed <= self.previous.get("completed", 0):
            raise ValueError("Missing training progress")
        tmp = target.with_suffix(".tmp")
        shutil.copyfile(checkpoint, tmp)
        if digest(tmp) != fingerprint:
            raise ValueError("Checkpoint copy failed")
        os.replace(tmp, target)
        torch.save(dict(optimizer=state, completed=completed, checkpoint=fingerprint,
                        decay_updates=self.decay_updates), tmp)
        os.replace(tmp, adam)
        self.result = dict(path=target.name, sha256=fingerprint, adam=adam.name,
                           adam_sha256=digest(adam), completed=completed)


def accepted_latest(directory, latest, data):
    """Validate a finished worker's lineage independently of its selection score."""
    nxt = data["continuation"]
    if (data["source"] != latest["sha256"] or data["source_batch"] != latest["batch"]
            or data["batch"] != latest["batch"] + 1 or data["width"] != latest["width"]
            or data["updates"] <= 0 or data["episodes"] <= 0
            or nxt["completed"] != latest.get("completed", 0) + data["updates"]
            or nxt["path"] == latest["path"] or nxt["sha256"] != data["sha256"]
            or digest(directory / nxt["path"]) != nxt["sha256"]
            or digest(directory / nxt["adam"]) != nxt["adam_sha256"]):
        raise ValueError("Stale, incomplete or mismatched PPO batch")
    return dict(nxt, batch=data["batch"], width=data["width"])


def pressure_guard(candidate, baseline, *, max_lr):
    """Check fresh paired 1.28x and 1.35x panels separately from pooled scores.

    Use for the 24576 branch already capped at 2e-6. A further confirmed
    decline can lower that ceiling once, never compound or raise it.
    """
    if not 0 < max_lr <= 2e-6:
        raise ValueError("Expected the low-rate continuation branch")
    tiers = {}
    for scale in ("1.28", "1.35"):
        a, b = candidate[scale], baseline[scale]
        x, y = a["ranks"], b["ranks"]
        if (a["start"] != b["start"] or len(x) != len(y) or len(x) < 64
                or any(r not in range(1, 9) for ranks in (x, y) for r in ranks)):
            raise ValueError("Expected at least 64 paired ranks per pressure tier")
        diff = [u - v for u, v in zip(x, y)]
        gap = statistics.mean(diff)
        lower = gap - 1.96 * statistics.stdev(diff) / len(diff) ** 0.5
        top4_delta = sum(r <= 4 for r in x) - sum(r <= 4 for r in y)
        tiers[scale] = dict(gap=gap, lower95=lower, top4_delta=top4_delta,
                            regressed=gap >= 0.25 and lower > 0 and top4_delta < 0)
    regressed = any(t["regressed"] for t in tiers.values())
    return dict(tiers=tiers, regressed=regressed,
                next_max_lr=min(max_lr, 1e-6) if regressed else max_lr)


def passes_screen(candidate, baseline):
    """Paired panels only. Require overall improvement and no hard-tier regression."""
    if set(candidate) != set(baseline) or "1.35" not in candidate:
        raise ValueError("Missing or different difficulty tiers")
    all_ranks = [[], []]
    for tier, base in baseline.items():
        trial = candidate[tier]
        if trial["start"] != base["start"] or len(trial["ranks"]) != len(base["ranks"]):
            raise ValueError("Unpaired seeds")
        for rows, panel in zip(all_ranks, (trial, base)):
            ranks = panel["ranks"]
            if not ranks or not all(1 <= x <= 8 for x in ranks):
                raise ValueError("Invalid ranks")
            rows.extend(ranks)
    def top4(ranks):
        return sum(x <= 4 for x in ranks)
    c, b = all_ranks
    hard, ref = candidate["1.35"]["ranks"], baseline["1.35"]["ranks"]
    return ((sum(c), -top4(c)) < (sum(b), -top4(b)) and top4(c) >= top4(b)
            and sum(hard) <= sum(ref) and top4(hard) >= top4(ref))
