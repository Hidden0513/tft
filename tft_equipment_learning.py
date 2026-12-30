"""Independent 24576 equipment policy with a bundled, verified teacher."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from tft_strategy import clean

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "fly_population_choko/equipment_24576/student.bin"
TEACHER = ROOT / "models/items/rankings.json"
EXPORT = "1e544667349077a2810f1e403c7e0d4e0a693d9c61e8dff4094e06933de28b4f"
SOURCE = "be1b8646117132b3837eeb933c819824f1145d0f180d45a4aff5ec2a98c162c9"
SCHEMA = "equipment-24576-v1"
FADE_GAMES = 64
N_ITEMS = 36
# Inventory, occupied slots, previously confirmed crafts on this holder.
N_FEATURES = 8 + 1 + N_ITEMS


def competitive_gear(coach, choices, items=None):
    """Keep near-best marginal power, using the same rule in both environments."""
    anchors=set(coach.primary["core"]) | {coach.primary["tank"]}
    gains=[gain*(1.12 if name in anchors else 1.) for name,gain in choices]
    floor=max(gains)-.2*abs(max(gains))
    keep=[i for i,gain in enumerate(gains) if gain>=floor]
    # Limit gear stranded on transitions. Do not widen the learned policy's
    # candidate pool or force a weak craft just to equip a guide member.
    targets=getattr(coach,"gear_targets",())
    if targets and items is not None:
        from tft_combat import ITEMS
        builds={row["key"]:{key for build in row["builds"] for key in build["items"]}
                for row in coach.primary["itemModel"]}
        best=max(choices[i][1] for i in keep)
        # Eligibility is specific to this holder, recipe and route. A guide
        # tank must not displace a carry just because it stays on the board.
        stable=[i for i in keep if choices[i][0] in targets and choices[i][1]>=.9*best
                and ITEMS.get(items[i],items[i]) in builds.get(coach.catalog.get(choices[i][0]).key,())]
        if best>0 and stable:
            return stable
    return keep


def live_gear_options(board, options):
    from dataclasses import replace
    from tft_evaluator import UnitState, unit_base_power
    coach=getattr(board,"formation_coach",None)
    memory=getattr(board,"memory",None)
    if not (coach and coach.gear_impact and coach.primary and memory and coach.catalog.combat_v2):
        return options
    choices, verified = [], []
    for option in options:
        plan,name,*_ = option
        x,y=plan[2]
        pos=(x,y-48)
        record=memory.lookup(pos,True,name)
        used=board.equipment_slots.get(board.same_tile(pos,board.equipment_slots),0)
        if record.part or used!=record.completed or (pos in board.itemized and not used):
            continue
        u=UnitState(name,record.star,used,pos,item_names=record.gear,star_source=record.source)
        if not u.verified_live_star or not coach.catalog.get(name):
            continue
        item=plan[3][3]
        v=replace(u,item_names=(*record.gear,item),items=3 if item=="竊賊手套" else used+1)
        choices.append((name,unit_base_power(v,coach.catalog)-unit_base_power(u,coach.catalog)))
        verified.append(option)
    if not choices:
        return options
    return [verified[i] for i in competitive_gear(coach,choices,[o[0][3][3] for o in verified])]


def _check_source():
    if hashlib.sha256((ROOT / "choko_s19_source.json").read_bytes()).hexdigest() != SOURCE:
        raise ValueError("裝備版本或來源不符")


def initial_state(blob):
    if hashlib.sha256(blob).hexdigest() != EXPORT:
        raise ValueError("教師評分雜湊不符")
    cards = json.loads(blob)["cards"]
    rows, probs, defaults = [], [], []
    items = None
    for key, card in sorted(cards.items()):
        if not card["samples"] or card["versions"] != "19.2":
            continue
        for role, scores in sorted(card["scores"].items()):
            if items is None:
                items = sorted(scores)
            if sorted(scores) != items:
                raise ValueError("成裝索引不一致")
            rows.append((key, role))
            defaults.append(role == card["default"])
            probs.append([scores[item] for item in items])
    p = np.asarray(probs, dtype=float)
    p /= p.sum(axis=1, keepdims=True)
    # Exact cross-entropy fit of independent categorical rows with label smoothing.
    # Align the best fit per holder at zero so roles with flatter scores can compete.
    def relative_logits(dist):
        return np.log(dist / dist.max(axis=1, keepdims=True))

    return dict(schema=SCHEMA, source=SOURCE, export=EXPORT, games=0, samples=0,
                rows=rows, defaults=defaults, items=items,
                teacher=relative_logits(np.maximum(p, 1e-6)),
                student=relative_logits(.95 * p + .05 / N_ITEMS),
                context=np.zeros((N_ITEMS, N_FEATURES)))


def _encode(state):
    buf = io.BytesIO()
    np.savez_compressed(buf, **state)
    data = buf.getvalue()
    return hashlib.sha256(data).digest() + data


def _decode(data):
    if hashlib.sha256(data[32:]).digest() != data[:32]:
        raise ValueError("配裝存檔校驗失敗")
    with np.load(io.BytesIO(data[32:]), allow_pickle=False) as archive:
        state = dict(archive)
    if (state["schema"].item(), state["source"].item(), state["export"].item()) != (SCHEMA, SOURCE, EXPORT):
        raise ValueError("配裝存檔版本不符")
    games, samples = state["games"].item(), state["samples"].item()
    if not (type(games) is type(samples) is int and 0 <= games <= samples):
        raise ValueError("配裝計數錯誤")
    if (state["rows"].shape != (96, 2) or len(set(map(tuple, state["rows"]))) != 96
            or state["defaults"].shape != (96,) or state["defaults"].sum() != 88
            or len(set(state["items"])) != N_ITEMS):
        raise ValueError("配裝索引錯誤")
    for name, shape in (("student", (96, N_ITEMS)), ("teacher", (96, N_ITEMS)),
                        ("context", (N_ITEMS, N_FEATURES))):
        if state[name].shape != shape or not np.isfinite(state[name]).all():
            raise ValueError(f"配裝參數錯誤 {name}")
    return state


def _replace(path, data):
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save(path, state, original=None):
    data = _encode(state)
    _decode(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    handle = lock.open("xb")
    try:
        with handle:
            if original is None:
                if path.exists():
                    raise FileExistsError("已有配裝學生，拒絕覆蓋")
            else:
                if path.read_bytes() != original:
                    raise RuntimeError("配裝存檔已變更，跳過過期更新")
                _replace(path.with_suffix(".prev"), original)
            _replace(path, data)
    finally:
        lock.unlink(missing_ok=True)


def initialize(path=STATE):
    _check_source()
    state = initial_state(TEACHER.read_bytes())
    _save(path, state)
    return EquipmentPolicy(path)


class EquipmentPolicy:
    """One match per instance. No writes before a clean, confirmed settlement."""

    def __init__(self, path, rng=None, *, inference_only=False):
        _check_source()
        self.path = path
        self.inference_only = inference_only
        self.original = (_encode(initial_state(TEACHER.read_bytes()))
                         if inference_only and not path.exists() else path.read_bytes())
        self.state = s = _decode(self.original)
        self.rows = {tuple(row): i for i, row in enumerate(s["rows"])}
        self.defaults = {key: i for (key, _), i in self.rows.items() if s["defaults"][i]}
        self.items = {key: i for i, key in enumerate(s["items"])}
        self.rng = rng if rng is not None else np.random.default_rng()
        self.alpha = .65 * max(0., 1. - int(s["games"]) / FADE_GAMES)
        self.pending = None
        self.confirmed = []
        self.worn = {}
        self.closed = False

    def _candidate(self, board, plan, inventory):
        x, y = plan[2]
        pos = x, y - 48
        name = board.roles.get(pos)
        key = board.stats.get(name, {}).get("key")
        item = board.guide.items.get(clean(plan[3][3]), {}).get("key")
        if (key not in self.defaults or item not in self.items or board.equipment_full(pos)
                or board.same_tile(pos, board.roles) != pos):
            return None
        label = board.labels.get(name, "")
        role = "tank" if "坦" in label else "carry" if label else None
        row = self.rows.get((key, role), self.defaults[key])
        used = board.equipment_slots.get(board.same_tile(pos, board.equipment_slots), 0)
        if plan[3][3] == "竊賊手套" and (used or pos in board.itemized):
            return None  # Requires all three slots.
        features = np.zeros(N_FEATURES)
        features[:8] = inventory / max(1, inventory.sum())
        features[8] = used / 3.
        memory = getattr(board, "memory", None)
        if memory:
            names = memory.lookup(pos, True, name).gear
            keys = (board.guide.items.get(clean(g), {}).get("key") for g in names)
            previous = tuple(self.items[k] for k in keys if k in self.items)
        else:
            previous = self.worn.get((pos, name), ())
        if len(previous) == used:
            for index in previous:
                features[9 + index] += 1 / 3.
        return name, row, self.items[item], features

    def scores(self, rows, items, features):
        """Shared live and simulation logits. This never opens a pending click."""
        s = self.state
        logits = s["student"][rows, items] + (s["context"][items] * features).sum(axis=1)
        if self.alpha:
            logits = (1 - self.alpha) * logits + self.alpha * s["teacher"][rows, items]
        return logits

    def choose(self, board, parts, plans, fallback):
        if self.closed:
            return fallback
        inventory = np.bincount([k for k, _ in parts], minlength=9)[1:9]
        options = []
        for plan in plans:
            candidate = self._candidate(board, plan, inventory)
            if candidate is not None:
                options.append((plan, *candidate))
        # Do not displace an unrecognized original holder with a known one.
        if len(options) < 2 or not any(o[0] == fallback for o in options):
            self.pending = None
            return fallback
        options = live_gear_options(board,options)
        signature = (board.observed_stage, tuple(parts),
                     tuple((plan, name, row, item, f.tobytes()) for plan, name, row, item, f in options))
        if self.pending and self.pending["signature"] == signature:
            return self.pending["plan"]
        rows = np.array([o[2] for o in options])
        items = np.array([o[3] for o in options])
        features = np.stack([o[4] for o in options])
        logits = self.scores(rows, items, features)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        pick = int(np.argmax(probs) if self.inference_only else self.rng.choice(len(probs), p=probs))
        plan, name, _, item, _ = options[pick]
        self.pending = dict(signature=signature, plan=plan, name=name, item=item, first=None,
                            sample=(rows, items, features, probs, pick))
        return plan

    def confirm(self, board, plan, pos, completed):
        """Two separately verified inventory changes on the same identified holder."""
        pending, self.pending = self.pending, None
        if pending is None or self.closed:
            return
        name = board.roles.get(board.same_tile(pos, board.roles))
        start = pending["plan"]
        target = start[2][0], start[2][1] - 48
        if name != pending["name"] or board.same_tile(target, [pos]) is None:
            return
        if pending["first"] is None:
            if plan == start and not completed:
                pending["first"] = pos
                self.pending = pending
            return
        _, need, _, result = start[3]
        kind, next_kind, _, actual = plan[3]
        if (completed and kind == need and next_kind is None and actual == result
                and board.same_tile(pending["first"], [pos]) is not None):
            self.confirmed.append(pending["sample"])
            self.worn.setdefault((pos, name), []).append(pending["item"])
            print(f"[配裝學習] 雙件覆核通過 {name} {result}，本場樣本={len(self.confirmed)}")

    def finish(self, rank, ppo_loss):
        if self.closed or self.inference_only:
            return False
        self.closed = True
        from tft_auto_queue import RANK_REWARDS
        if (ppo_loss is None or not np.isfinite(float(ppo_loss)) or rank not in RANK_REWARDS
                or not self.confirmed):
            print(f"[配裝學習] 跳過更新，樣本={len(self.confirmed)} 完賽通過={ppo_loss is not None}")
            return False
        # On-policy REINFORCE. Same terminal signal as the live bridge, no PPO writes.
        s = self.state
        table = np.zeros_like(s["student"])
        context = np.zeros_like(s["context"])
        for rows, items, features, probs, pick in self.confirmed:
            grad = -probs
            grad[pick] += 1
            np.add.at(table, (rows, items), grad)
            np.add.at(context, items, grad[:, None] * features)
        step = .10 * (RANK_REWARDS[rank] / 10.) * (1 - self.alpha) / len(self.confirmed)
        updated = dict(s, student=s["student"] + step * table, context=s["context"] + step * context,
                       games=int(s["games"]) + 1, samples=int(s["samples"]) + len(self.confirmed))
        _save(self.path, updated, self.original)
        print(f"[配裝學習] 第{rank}名 更新場數={updated['games']} 累計樣本={updated['samples']} "
              f"本場教師={self.alpha:.3f} 步幅={step:.5f}")
        return True


def begin_match(bridge, ranked, mid_attach, path=STATE):
    if (mid_attach or bridge is None or not bridge.autonomous
            or bridge.active_brain != "ppo" or bridge.ppo_brain.total_neurons != 24576
            or bridge.ppo_learner is None):
        return None
    try:
        if ranked and not path.exists():
            policy = initialize(path)
        else:
            policy = EquipmentPolicy(path, inference_only=not ranked)
        print(f"[配裝學習] 24576 已載入 場數={policy.state['games']} 教師={policy.alpha:.3f}")
        return policy
    except Exception as exc:
        print(f"[配裝學習] 本場沿用原配裝流程 {exc}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="建立本機獨立配裝學生，拒絕覆寫")
    args = parser.parse_args()
    policy = initialize() if args.init else EquipmentPolicy(STATE)
    print(f"24576 棋子={len(policy.defaults)} 定位列={len(policy.rows)} 成裝={len(policy.items)} "
          f"場數={policy.state['games']} 樣本={policy.state['samples']} 教師={policy.alpha:.3f}")
