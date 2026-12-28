"""Evidence retained only while an occupant has an unambiguous successor."""
from dataclasses import dataclass, replace
from time import monotonic

import numpy as np


def badge(crop):
    """Canonical BGR 22x23 crop left of the green bar. Reject flat and clipped icons."""
    if getattr(crop, "shape", None) != (22, 23, 3):
        return 0
    v = crop.astype(np.float32)
    gray = v.mean(axis=2)
    for dy in (0, -1, 1):
        for dx in (0, -1, 1):
            y, x = 11 + dy, 11 + dx
            blue, _, red = v[y-3:y+3, x+2:x+10].mean(axis=(0, 1))
            middle = gray[y:y+3, x-1:x+2].mean()
            if blue - red > 12 and middle < 65:
                # Silver double diamond with a dark centre and two bright shoulders.
                if min(gray[y-3, x], gray[y+1, x-4], gray[y+1, x+4],
                       gray[y-5, x+5], gray[y, x+9]) > max(114, middle + 75):
                    return 2
            if red - blue > 10:
                left = gray[y-1:y+2, x+3:x+5].mean()
                right = gray[y-1:y+2, x+9:x+11].mean()
                gap = gray[y-1:y+2, x+7].mean()
                if min(left, right) > max(72, gap + 43, middle + 36) and gap < 58:
                    return 1
    return 0


@dataclass(frozen=True)
class Evidence:
    name: str | None = None
    star: int = 0
    source: str = "unknown"
    observed: float = 0
    gear: tuple[str, ...] = ()
    equipped: float = 0
    gear_source: str = ""
    candidate: int = 0
    part: str | None = None

    @property
    def slots(self):
        return min(3, self.completed + int(bool(self.part)))

    @property
    def completed(self):
        return 3 if "竊賊手套" in self.gear else len(self.gear)

    def seen(self, reading):
        if reading and (reading == self.star or reading == self.candidate):
            # A verified three-star merge cannot turn back into a lower tier.
            if self.star != 3:
                return replace(self, star=reading, observed=monotonic(), source="badge", candidate=0)
        return replace(self, candidate=reading)

    def upgrade(self, rank, consumed):
        gear = self.gear + tuple(g for m in consumed for g in m.gear)
        # Overflow returns items to the inventory. Don't guess which survived.
        parts = [r.part for r in (self, *consumed) if r.part]
        if sum(m.slots for m in (self, *consumed)) > 3:
            gear = ()
            parts = []
        now = monotonic()
        part = parts[0] if len(parts)==1 else None
        return Evidence(self.name, rank, "merge", now, gear, now if gear or part else 0,
                        "merge" if gear or part else "", part=part)


class UnitMemory:
    def __init__(self, bench_slot):
        self.slot = bench_slot
        self.reserve = {}
        self.field = {}

    def key(self, pos, field):
        if not field:
            return self.slot(pos[0])
        matches = [p for p in self.field if abs(p[0]-pos[0]) < 30 and abs(p[1]-pos[1]) < 32]
        return matches[0] if len(matches) == 1 else None

    def lookup(self, pos, field, name):
        record = (self.field if field else self.reserve).get(self.key(pos, field))
        if record and (not record.name or name == record.name):
            return replace(record, name=name)
        return Evidence(name)

    def put(self, pos, field, record):
        cache = self.field if field else self.reserve
        key = self.key(pos, field)
        cache.pop(key, None)
        if record is not None:
            cache[pos if field else self.slot(pos[0])] = record

    def sync(self, plan, frame, board, bench):
        field, reserve = {}, {}
        for on_field, positions, target in ((True, board, field), (False, bench, reserve)):
            for pos in positions:
                x, y = pos
                name = plan.roles.get(pos) if on_field else plan.known.get(x)
                key = self.key(pos, on_field)
                if on_field and key and plan.same_tile(key, board) != pos:
                    continue
                if not on_field and sum(self.slot(bx) == key for bx, _ in bench) != 1:
                    continue
                record = self.lookup(pos, on_field, name)
                crop = frame[y-10:y+12, x-56:x-33] if isinstance(frame, np.ndarray) else None
                target[pos if on_field else key] = record.seen(badge(crop))
        self.field, self.reserve = field, reserve

    def merge(self, plan, name, before, after):
        """Require a bijection for all unaffected units and exactly 2+2 for a chain."""
        if any(len({self.slot(x) for x,_ in bars}) != len(bars) for bars in (before[1], after[1])):
            return
        changes, keep = [], []
        for field, old, new in ((True, before[0], after[0]), (False, before[1], after[1])):
            matched = set()
            for p in old:
                choices = [q for q in new if (plan.same_tile(p, [q]) if field
                                              else self.slot(p[0]) == self.slot(q[0]))]
                if len(choices) > 1 or choices and choices[0] in matched:
                    return
                m = (self.field if field else self.reserve).get(self.key(p, field))
                if not m or m.name != name:
                    m = Evidence()
                if not choices:
                    if not m.star:
                        return
                    changes.append(m)
                else:
                    matched.add(choices[0])
                    if m.star:
                        keep.append((choices[0], field, m))
            if len(matched) != len(new):
                return
        if len(changes) not in (1, 3):
            return
        level = 2 if len(changes) == 1 else 3
        expected = [1, 1] if level == 2 else [1, 1, 2, 2]
        hosts = [(p, f, m) for p, f, m in keep
                 if sorted(r.star for r in [*changes, m]) == expected]
        if len(hosts) == 1:
            p, f, m = hosts[0]
            return p, f, m.upgrade(level, changes)
