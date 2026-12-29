"""Independent front/back learner for autonomous 24576. No PPO or lineup inputs."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np

SOURCE = Path(__file__).with_name("choko_s19_source.json")
COLUMNS = (957, 1080, 836, 1195, 722, 1305, 607)
ROWS = (410, 480, 555, 635)


def examples(data):
    """One observation per unit per distinct formation. Keep whole rosters together."""
    champions = {c["key"]: c for c in data["gamedata"]["champions"]}
    groups = {}
    for comp in data["comps"]:
        for board in (comp.get("boards") or {}).values():
            if not board or board.get("status") != "ok" or board.get("source") == "derived":
                continue
            units = []
            for unit in board.get("units", []):
                pos, key = unit.get("pos"), unit.get("key")
                if (key in champions and isinstance(pos, list) and len(pos) == 2
                        and pos[0] in range(4) and pos[1] in range(7)):
                    units.append((key, int(pos[0]), int(pos[1])))
            if not units:
                continue
            roster = "|".join(sorted(key for key, _, _ in units))
            group = int(hashlib.sha256(roster.encode()).hexdigest(), 16) % 5
            groups[tuple(sorted(units))] = group
    return champions, [(k, row, group) for board, group in groups.items() for k, row, _ in board]


def fit(champions, train):
    """Regularized least squares for back-row probability, sharing range and trait evidence."""
    keys = sorted(champions)
    traits = sorted({t for c in champions.values() for t in c.get("traits", [])})
    design = np.array([
        [1., min(c["range"], 5) / 5, 2. * (c["range"] > 2)]
        + [0.5 * (t in c.get("traits", [])) for t in traits]
        + [float(key == k) for k in keys]
        for key in keys for c in (champions[key],)
    ])
    n = Counter(key for key, _, _ in train)
    back = Counter(key for key, row, _ in train if row >= 2)
    counts = np.array([n[k] for k in keys])
    targets = np.array([back[k] for k in keys])
    if not sum(counts):
        raise ValueError("沒有有效的站位樣本")
    weights = np.linalg.solve(design.T @ (counts[:, None] * design) + 3 * np.eye(design.shape[1]),
                              design.T @ targets)
    predictions = np.clip(design @ weights, 0, 1)
    if not np.isfinite(predictions).all():
        raise ValueError("站位模型數值異常")
    return {k: float(p) for k, p in zip(keys, predictions)}


def evaluate(champions, samples):
    train = [s for s in samples if s[2] != 0]
    test = [s for s in samples if s[2] == 0]
    model = fit(champions, train)
    def score(rows, predictions):
        return sum((predictions[k] >= .5) == (row >= 2) for k, row, _ in rows)
    base = {k: c["range"] > 2 for k,c in champions.items()}
    # Second check holds out entire identities, including their appearances on other boards.
    unseen = {}
    for fold in range(5):
        keys = set(sorted(champions)[fold::5])
        pred = fit(champions, [s for s in samples if s[0] not in keys])
        unseen.update({k: pred[k] for k in keys})
    return dict(train=len(train), test=len(test), baseline=score(test,base), learned=score(test,model),
                unseen=score(samples,unseen), unseen_base=score(samples,base), total=len(samples))


@lru_cache(maxsize=1)
def load_positions():
    # Small deterministic closed-form fit once per process. No model files to distribute.
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    champions, samples = examples(data)
    model = fit(champions, samples)
    print(f"[站位學習] 資料集={data['patch']['set']} 樣本={len(samples)} 棋子={len(model)}")
    return model


def probability(model, board_plan, name):
    return model.get(board_plan.stats.get(name, {}).get("key"))


def empty_tile(board, back, source=None):
    rows = reversed(ROWS[2:]) if back else ROWS[:2]
    columns = COLUMNS if source is None else sorted(COLUMNS, key=lambda x: abs(x-source[0]))
    return next(((x,y) for y in rows for x in columns
                 if all(abs(x-u)>85 or abs(y-v-48)>52 for u,v in board)), None)


def placement(model, board_plan, board, name, source=None):
    """Use the selected lineup's tile when compatible with the learned role."""
    p = probability(model, board_plan, name)
    coach = getattr(board_plan, "formation_coach", None)
    hint = None
    if coach and coach.primary and name:
        hint = board_plan.guide.position(name, getattr(board_plan, "formation_level", None))
    uncertain = p is None or .30 < p < .70
    if uncertain and not hint and (source or p is None):
        return None
    back = hint[0] >= 2 if uncertain and hint else p >= .5
    if source and back == (source[1] >= 475):
        return None
    if hint and (hint[0] >= 2) == back:
        row, col = hint
        x, y = sorted(COLUMNS)[col], ROWS[row]
        if all(abs(x-u)>85 or abs(y-v-48)>52 for u,v in board):
            return x,y
    return empty_tile(board, back, source)


def correction(model, board_plan, board, used):
    if used.count("POSITION") >= 2 or getattr(board_plan, "pending_pair", None):
        return None
    choices = []
    for x,y in board:
        name = board_plan.roles.get((x,y))
        p = probability(model, board_plan, name)
        dest = placement(model, board_plan, board, name, (x,y))
        if dest:
            choices.append((abs(p-.5) if p is not None else 0., (x,y+48), dest))
    if choices:
        _, src, dest = max(choices)
        return "POSITION", src, dest, sum(y<475 for _, y in board)
    return None


if __name__ == "__main__":
    champs, rows = examples(json.loads(SOURCE.read_text(encoding="utf-8")))
    print(evaluate(champs, rows))
    model = load_positions()
    print("front", sum(p <= .3 for p in model.values()), "back", sum(p >= .7 for p in model.values()))
