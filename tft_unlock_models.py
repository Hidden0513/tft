"""S19 independent unlock inference. Suggestions never mutate PPO or the board."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tft_unlock_drill import TARGETS, UnlockObserver, features, options
from tft_unlock_events import neighbors
from tft_unlocks import EXCLUDES, learn, metadata
from tft_ppo_env import A_END, A_REROLL, A_SWAP, MAX_BOARD, STAGES, unit_slots

MODELS = Path(__file__).resolve().parent / "models/unlocks"
WIDTHS = dict(Seraphine=4, AkaliKDA=4, Mordekaiser=4, Smeech=3,
              Teemo=3, AkaliTrueDamage=4, BaronNashor=5, Taliyah=5)


def board_features(key, cat, board, group):
    if key in ("AkaliKDA", "Mordekaiser"):
        trait = "KDA" if key == "AkaliKDA" else "Pentakill"
        stars = [u.star for u in board if trait in cat.champs[u.name].traits]
        return [stars.count(i) for i in (1, 2, 3)] + [sum(stars)]
    if key == "Smeech":
        counts = Counter(t for u in board for t in cat.champs[u.name].traits)
        counts["KDA"] = sum(u.star for u in board if "KDA" in cat.champs[u.name].traits)
        counts["Collab"] = sum(cat.champs[u.name].key in group for u in board)
        gaps = [n-counts[t] for t, n in metadata()[1].items()]
        return [sum(g <= 0 for g in gaps), gaps.count(1), gaps.count(2)]
    if key == "AkaliTrueDamage":
        n = sum("TrueDamage" in cat.champs[u.name].traits for u in board)
        return [n, n*n/5, int(n >= 3), int(n >= 5)]
    if key == "Teemo":
        pop = [u for u in board if "Hyperpop" in cat.champs[u.name].traits]
        return [len(pop), sum(u.star for u in pop), sum(u.items for u in pop)]
    raise KeyError(key)


def layout_features(cat, board, cells, centers):
    band = sum("BeachPop" in cat.champs[u.name].traits for u in board)
    active = centers[:2 if band >= 5 else 1 if band >= 3 else 0]
    zone = set().union(*(neighbors(c) for c in active))
    costs = [cat.champs[u.name].cost for u in board]
    field = [cost for cost, cell in zip(costs, cells) if cell in zone]
    gaps = sum(0 <= r < 4 and 0 <= c < 7 and (r, c) not in active for r, c in zone)
    return [len(set(field)), len(field), len(set(costs)), len(active), gaps]


class UnlockModels:
    def __init__(self, directory=MODELS):
        info = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        if (info["version"] != 1 or set(info["one_step"]) != set(TARGETS)
                or set(info["multi"]) != set(WIDTHS)
                or info["frontiers"] != json.loads(json.dumps(learn()))):
            raise ValueError("S19 unlock model schema or thresholds changed")
        self.multi = {}
        for key, width in WIDTHS.items():
            path = directory / (key + ".npy")
            if sha256(path.read_bytes()).hexdigest() != info["multi"][key]["sha256"]:
                raise ValueError(key + " multi-round checksum")
            v = np.load(path, allow_pickle=False)
            if v.shape != (width,) or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError(key + " invalid multi-round weights")
            self.multi[key] = v
        for key in TARGETS:
            if sha256((directory / (key + ".pt")).read_bytes()).hexdigest() != info["one_step"][key]:
                raise ValueError(key + " one-step checksum")
        self.single = UnlockObserver(directory)

    def best(self, key, choices, rows):
        """Rank within one target only. Ties prefer the unchanged state."""
        scores = np.asarray(rows, dtype=np.float32) @ self.multi[key]
        return choices[int(np.argmax(scores))]

    def rerolls(self, turn, gold, budget=2):
        choices = [m for m in range(max(0, min(2, budget))+1) if 2*m <= gold]
        return self.best("Seraphine", choices, [[m, m*m, m*turn, m*gold/10] for m in choices])

    def market(self, gold, price, owned, *, refresh):
        """Only call with a confirmed Malzahar and an observed market visit."""
        choices = [(b, r) for b in (0, 1) for r in range(1 + int(refresh))
                   if (not b or (price in range(1, 6) and price not in owned))
                   and (price or 0)*b + 2*r <= gold]
        return self.best("BaronNashor", choices,
                         [[b, r, b*(price or 0)/5, r*gold/50, r*len(owned)/5] for b, r in choices])

    def swap(self, key, cat, moves, group=None):
        return self.best(key, [a for a, _ in moves],
                         [board_features(key, cat, b, group) for _, b in moves])

    def layout(self, cat, candidates):
        """Each candidate contains an action, resulting board, unit cells and beach cells."""
        return self.best("Taliyah", [a for a, *_ in candidates],
                         [layout_features(cat, *row) for _, *row in candidates])

    def probe(self, env, *, layouts=None, refresh=True):
        """Full information simulation. All alternatives are independent, never combined."""
        if env.done or env.event_sim is None or env.is_carousel:
            return {}
        sim = env.event_sim
        single = self.single.probe(env)
        multi = {}
        moves = list(options(env, "Teemo"))
        for key in self.multi:
            if (key in env.unlocks.opened or EXCLUDES.get(key) in env.unlocks.opened
                    or (env.unlocks.conflict and key in EXCLUDES)):
                continue
            if key == "Seraphine":
                stage = STAGES[env.s_idx]
                if stage in ("2-1", "2-2", "2-3") and env.mask()[A_REROLL]:
                    multi[key] = self.rerolls(int(stage[-1])-1, env.gold,
                                              min(2-env.rolls_this_round, 4-env.unlocks.totals["early_rolls"]))
            elif key == "BaronNashor":
                if any(env.cat.champs[u.name].key == "Malzahar" for u in env.board):
                    multi[key] = self.market(env.gold, sim.offer, sim.instruments, refresh=refresh)
            elif key == "Taliyah":
                if layouts:
                    multi[key] = self.layout(env.cat, layouts)
            elif env._board_slots() == env.level:
                multi[key] = self.swap(key, env.cat, moves, sim.group)
        return {"one_step": single, "multi": multi}

    def conservative_swap(self, key, cat, state, actions):
        """For additive features, unchanged units cancel. Bound both unknown holders."""
        def bounds(u):
            stars = (u.star,) if u.verified_live_star else (1, 2, 3)
            items = range(u.verified_completed_slots,4) if key=="Teemo" else (0,)
            rows = [board_features(key, cat, [replace(u, star=s, items=n)], None)
                    for s in stars for n in items]
            scores = np.asarray(rows, dtype=np.float32) @ self.multi[key]
            return min(scores), max(scores)
        board = [bounds(u) for u in state.board]
        bench = [bounds(u) for u in state.bench]
        best, margin = A_END, 0.
        for a in actions:
            i, j = divmod(a-A_SWAP, MAX_BOARD)
            gain = bench[i][0] - board[j][1]
            if gain > margin:
                best, margin = a, gain
        return best

    def live(self, state, tracker, shared, rolls, *, gold_known):
        """Use verified stars and item lower bounds. Never infer the group, grid or market."""
        cat = tracker.cat
        seen = tracker.opened | tracker.observed
        hints = []
        if (gold_known and state.stage in ("2-1", "2-2", "2-3") and rolls < 2
                and "Seraphine" not in seen and state.gold >= 2):
            done = tracker.totals["early_rolls"]
            n = self.rerolls(int(state.stage[-1])-1, state.gold, min(2-rolls, 4-done))
            if n:
                _, net = self.single.heads["Seraphine"]
                row = features(cat, (), (), "Seraphine", state.level, state.stage, done, A_REROLL, False)
                import torch
                with torch.inference_mode():
                    hit = net(torch.tensor([row], dtype=torch.float32)).item() >= 0
                hints.append(f"瑟菈紛 重抽 {n} 次" + ("（一步可達）" if hit else ""))
        roster = tuple(state.board) + tuple(state.bench)
        if (not state.bench or not state.board or not all(u.name in cat.champs for u in roster)
                or len({u.name for u in roster}) != len(roster)
                or sum(unit_slots(u, cat) for u in state.board) != state.level):
            return hints
        mask = shared.build_mask(done=False, gold=state.gold, level=state.level, rolls_this_round=rolls,
                                 board=state.board, bench=state.bench, shop=state.shop)
        moves = [(A_END, state.board)]
        for a in np.flatnonzero(mask[A_SWAP:]):
            i, j = divmod(int(a), MAX_BOARD)
            b = list(state.board)
            b[j] = state.bench[i]
            moves.append((A_SWAP + int(a), b))
        for key, trait in (("AkaliTrueDamage", "TrueDamage"), ("AkaliKDA", "KDA"),
                           ("Mordekaiser", "Pentakill"), ("Teemo", "Hyperpop")):
            if (key in seen or EXCLUDES.get(key) in seen or (key in EXCLUDES and tracker.conflict)
                    or not any(trait in cat.champs[u.name].traits for u in state.board)):
                continue
            if key == "AkaliTrueDamage":
                action = self.swap(key, cat, moves)
            else:
                action = self.conservative_swap(key, cat, state, [a for a, _ in moves[1:]])
            if action != A_END:
                i, j = divmod(action - A_SWAP, MAX_BOARD)
                hints.append(f"{tracker.names[key]} 上 {state.bench[i].name} 換 {state.board[j].name}")
        return hints
