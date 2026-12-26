"""A small learned XP preference for the PPO lookahead. No direct input actions."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "level_prior_s19.npz"
# Set 19 base XP. Special encounters can override the displayed requirement.
XP = {3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 68}


def configure_xp(catalog):
    # Leave custom levels supplied by a different data source intact.
    for lv, old in ((7, 48), (8, 76), (9, 84)):
        if catalog.xp_to_next.get(lv) == old:
            catalog.xp_to_next[lv] = XP[lv]


def round_id(stage):
    major, minor = map(int, stage.split("-"))
    return 7 * (major - 2) + minor


def features(turn, level, remaining, hp, streak, strong, route):
    return [turn / 30., (level - 3) / 5., min(80, remaining) / 50.,
            hp / 100., np.clip(streak, -5, 5) / 5., float(strong),
            *[float(level == n) for n in range(3, 9)],
            *[float(route == n) for n in (1, 2, 3, 9)]]


def board_context(state, catalog):
    # Do not assume that an isolated cheap unit implies a reroll composition.
    copies = Counter()
    for unit in (*state.board, *state.bench):
        if unit.name:
            copies[unit.name] += 3 ** (unit.star - 1)
    targets = []
    for unit in state.board:
        info = catalog.get(unit.name)
        if not info or info.cost not in (1, 2, 3) or unit.star >= 3:
            continue
        n = copies[unit.name]
        if (unit.items or unit.name in state.core_targets) and 2 <= n < 9:
            targets.append((n, unit.items, info.cost))
    strong = state.streak >= 2 or any(u.star >= 2 and u.items for u in state.board)
    if targets:
        return strong, max(targets)[2]
    fast = strong and (state.hp or 0) >= 65 and state.gold >= 80
    return strong, 9 if fast else 0


@lru_cache(maxsize=1)
def parameters():
    if not MODEL.exists():
        return None
    with np.load(MODEL, allow_pickle=False) as data:
        return tuple(data[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def predict(x, weights):
    w1, b1, w2, b2, w3, b3 = weights
    z = np.maximum(0, x @ w1 + b1)
    z = np.maximum(0, z @ w2 + b2)
    logit = np.clip((z @ w3 + b3)[..., 0], -20., 20.)
    return 1 / (1 + np.exp(-logit))


def preference(state, catalog, cost):
    weights = parameters()
    if weights is None or not 3 <= state.level <= 8 or not state.stage:
        return None
    try:
        turn = round_id(state.stage)
    except ValueError:
        return None
    if not 1 <= turn <= 35:
        return None
    strong, route = board_context(state, catalog)
    hp = state.hp if state.hp is not None else 70
    x = features(turn, state.level, state.gold - cost, hp, state.streak, strong, route)
    return float(predict(np.array(x, dtype=np.float32), weights))
