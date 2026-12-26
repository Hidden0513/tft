"""Widen PPO 8192 and distil its masked action distribution and critic on fresh simulator states."""
import argparse
import hashlib
import json
from pathlib import Path

import tft_runtime  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from tft_ppo_brain import DISTILLED_WIDTHS, LEGACY_WIDTHS, PPOBrain, load_brain, save_brain
from tft_ppo_env import Shared, TFTEnv


@torch.no_grad()
def widen(teacher, student):
    """Replicate hidden units and divide outgoing weights by their exact replication count."""
    device = next(teacher.parameters()).device
    layers = ("sens", "hid", "dec")
    indices = {}
    for layer, old, new in zip(layers, teacher.widths, student.widths):
        if new < old:
            raise ValueError("Cannot shrink a layer")
        indices[layer] = torch.arange(new, device=device) % old
    original = teacher.state_dict()
    for name, target in student.state_dict().items():
        value = original[name]
        layer = name.split(".")[0]
        if layer in indices:
            value = value.index_select(0, indices[layer])
        if value.ndim == 2 and value.shape[1] != target.shape[1]:
            src = {"hid": "sens", "dec": "hid"}.get(layer, "dec")
            idx = indices[src]
            value = value[:, idx] / idx.bincount()[idx]
        target.copy_(value)
        if name in ("sens.0.weight", "hid.0.weight", "dec.0.weight"):
            # Break symmetry so sibling neurons receive distinct gradients.
            target.add_(torch.randn_like(target) * target.std() * 0.025)


@torch.no_grad()
def rollout(teacher, seed, games, device):
    shared = Shared()
    envs = [TFTEnv(shared, seed+i, hide_guide=bool(i % 2),
                   opponent_scale_range=(1.0, 1.4), low_hp_drill_prob=0.2) for i in range(games)]
    rows = []
    while envs:
        x = torch.as_tensor(np.stack([e.obs() for e in envs]), device=device)
        mask = torch.as_tensor(np.stack([e.mask() for e in envs]), device=device)
        logits, v = teacher(x, mask)
        rows.append((x, mask, logits, v))
        actions = torch.distributions.Categorical(logits=logits).sample().tolist()
        envs = [e for e, action in zip(envs, actions) if not e.step(action)[2]]
    return tuple(torch.cat(parts) for parts in zip(*rows))


def divergence(logits, teacher, temp):
    target = F.log_softmax(teacher / temp, -1)
    return (target.exp() * (target - F.log_softmax(logits / temp, -1))).sum(-1) * temp**2


@torch.no_grad()
def measure(model, data):
    x, mask, logits, v = data
    outputs = [model(xx, mm) for xx, mm in zip(x.split(256), mask.split(256))]
    pred, val = [torch.cat(y) for y in zip(*outputs)]
    return dict(n=len(x), kl=divergence(pred, logits, 1.).mean().item(),
                agree=(pred.argmax(-1) == logits.argmax(-1)).float().mean().item(),
                value_mse=F.mse_loss(val, v).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=324000)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.out.exists() or args.epochs < 1 or args.games < 1:
        parser.error("Choose a new output file and positive games/epochs")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    teacher = load_brain(args.teacher, device).requires_grad_(False)
    if teacher.widths != LEGACY_WIDTHS:
        raise ValueError("Expected the original PPO 8192")
    student = PPOBrain(teacher.obs_dim, teacher.n_actions, active_ratio=teacher.active_ratio,
                       layout=teacher.layout, widths=DISTILLED_WIDTHS).to(device).eval()
    widen(teacher, student)
    # Keep dropout disabled to match deterministic teacher predictions. Gradients are enabled.
    train = rollout(teacher, args.seed, args.games, device)
    valid = rollout(teacher, args.seed+args.games, 12, device)
    meta = dict(stage="distillation", teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
                teacher_widths=teacher.widths, seed=args.seed, games=args.games, samples=len(train[0]))
    print(device, meta)
    history = [measure(student, valid)]
    print("initial", history[0])
    best = float("inf")
    opt = torch.optim.Adam(student.parameters(), lr=2e-6, eps=1e-6)
    for epoch in range(1, args.epochs+1):
        opt.param_groups[0]["lr"] = 2e-6 * (args.epochs + 1 - epoch) / args.epochs
        for idx in torch.randperm(len(train[0]), device=device).split(256):
            x, mask, target, val = (a[idx] for a in train)
            logits, v = student(x, mask)
            loss = divergence(logits, target, 1.5).mean() + .25 * F.mse_loss(v, val)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), .5, error_if_nonfinite=True)
            opt.step()
        metrics = measure(student, valid)
        print(epoch, metrics)
        history.append(metrics)
        score = metrics["kl"] + .25 * metrics["value_mse"]
        if score < best:
            best = score
            save_brain(student, args.out, dict(meta, epoch=epoch, validation=metrics))
        args.out.with_suffix(".json").write_text(json.dumps(dict(meta, history=history), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
