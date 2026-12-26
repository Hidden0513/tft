"""Train a small auxiliary head on Set 19 guide-derived, synthetic economy examples."""
import json
import tft_runtime  # noqa: F401
import torch
import numpy as np
from tft_level_prior import MODEL, ROOT, XP, features, predict, round_id


def dataset(seed, n):
    data = json.loads((ROOT / "level_examples_s19.json").read_text(encoding="utf8"))
    standard = {lv: (round_id(start), reserve, round_id(late))
                for lv, start, reserve, late in data["standard"]}
    holds = {cost: (lv, round_id(stop)) for cost, lv, stop in data["reroll"]}
    rng = np.random.default_rng(seed)
    examples = []
    for _ in range(n):
        route = int(rng.choice([0, 1, 2, 3, 9], p=[.46, .13, .13, .13, .15]))
        level = int(rng.integers(3, 9))
        if route in holds and rng.random() < .55:
            level = holds[route][0]
        start, reserve, late = standard[level + 1]
        if route == 9 and level == 8:
            _, early, reserve, catch = data["fast9"]
            start, late = round_id(early), round_id(catch)
        turn = int(np.clip(rng.integers(start - 5, late + 6), 1, 35))
        hp = int(rng.integers(15, 101))
        streak = int(rng.integers(-5, 6))
        strong = streak >= 2 or rng.random() < .4
        xp = int(rng.integers(0, XP[level] // 2)) * 2
        cost = 4 * ((XP[level] - xp + 3) // 4)
        remaining = int(rng.integers(-min(20, cost - 4), 71))
        # Translate ranges and disagreements into soft preferences, never client commands.
        target = .08
        if turn >= late:
            target = .94 if remaining >= min(10, reserve) or hp < 35 else .58
        elif turn >= start:
            target = .91 if remaining >= reserve else .26
            if (level == 3 and not strong) or (level == 4 and streak <= -3):
                target = .13
            if level == 8 and (not strong or hp < 35):
                target = .16
        elif turn == start - 1 and strong and remaining >= max(40, reserve):
            target = .73
        if route in holds:
            stay, until = holds[route]
            if level == stay and turn <= until:
                target = .04
            if route == 1 and turn <= round_id("3-1"):
                target = .04
        if remaining < 0:
            target = .03
        examples.append((features(turn, level, remaining, hp, streak, strong, route), target))
    x, y = zip(*examples)
    return np.asarray(x, np.float32), np.asarray(y, np.float32)


def main():
    torch.manual_seed(193)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = dataset(193, 48000)
    test, targets = dataset(709, 12000)
    report = ROOT / "reports" / "upgrade24576"
    report.mkdir(parents=True, exist_ok=True)
    # Exclude exact duplicate states from validation.
    seen = {row.tobytes() for row in x}
    keep = [row.tobytes() not in seen for row in test]
    test, targets = test[keep], targets[keep]
    np.savez_compressed(report / "level_samples.npz", train=x, labels=y, test=test, targets=targets)
    xs, ys = torch.tensor(x, device=device), torch.tensor(y, device=device)
    nn = torch.nn
    model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, 32),
                          nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    for epoch in range(75):
        if epoch == 55:
            opt.param_groups[0]["lr"] = .002
        for j in torch.randperm(len(xs), device=device).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(model(xs[j])[:, 0], ys[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    weights = [p.detach().cpu().numpy().T.copy() for p in model.parameters()]
    scores = predict(test, weights)
    metrics = dict(device=device, train=len(x), test=len(test),
                   agreement=float(np.mean((scores >= .5) == (targets >= .5))),
                   mean_absolute_error=float(np.abs(scores - targets).mean()))
    print(metrics)
    if not np.isfinite(scores).all() or metrics["agreement"] < .90:
        raise ValueError("Insufficient agreement with synthetic examples")
    tmp = MODEL.with_suffix(".tmp.npz")
    np.savez(tmp, **dict(zip(("w1","b1","w2","b2","w3","b3"), weights)))
    tmp.replace(MODEL)
    (report / "level_training.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
