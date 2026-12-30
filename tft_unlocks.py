"""S19 unlock progress. Independent of PPO action choice, weights and rewards.

SeeMeta zh/tft/set-19/unlocks, TFT Desk en/unlocks (19.2b), Riot 19.1.
Live events require observations. Only explicit offline drills use estimates.
"""
from __future__ import annotations

from collections import Counter, deque
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from random import Random

# key -> (minimum level, primary measurement, optional second measurement).
# Measurements are non-negative integers. For Vladimir the first feature is
# a one-hot indicator for exactly one frontliner, not a lower bound on count.
SPEC = {
    "Kobuko": (1, 2, 1), "Ashe": (1, 2, 0), "Lulu": (1, 10, 0),
    "Samira": (1, 2, 0), "Seraphine": (1, 4, 0), "Tristana": (1, 5, 0),
    "Evelynn": (1, 3, 0), "Tibbers": (1, 2, 1),
    "Alistar": (7, 1, 0), "Alune": (7, 4, 0), "Jinx": (7, 3, 0),
    "Kayle": (7, 4, 0), "Thresh": (1, 275, 0), "Vayne": (7, 5, 0),
    "Wukong": (1, 25000, 0), "Yasuo": (7, 6, 0), "Zac": (7, 5, 0),
    "AkaliKDA": (1, 12, 0), "AkaliTrueDamage": (1, 320, 0),
    "Aphelios": (1, 2, 0), "Gwen": (1, 250, 0), "Janna": (1, 25, 0),
    "LeeSin": (1, 40, 0), "Mordekaiser": (1, 9, 0), "Pyke": (7, 85, 0),
    "Taliyah": (1, 5, 0), "Teemo": (1, 900, 0), "Vladimir": (8, 1, 0),
    "BaronNashor": (1, 5, 60000), "Rakan": (8, 4, 3),
    "Smeech": (9, 9, 0), "Sona": (10, 20, 0),
}
EXCLUDES = {"AkaliKDA": "AkaliTrueDamage", "AkaliTrueDamage": "AkaliKDA"}
COUNTERS = {
    "hyper_casts": "Lulu", "hyper_kills": "Tristana", "captivated_seconds": "Thresh",
    "xayah_team_damage": "Wukong", "bling": "AkaliTrueDamage", "cheers": "Gwen",
    "xayah_interest": "Janna", "xayah_player_damage": "LeeSin", "hype": "Teemo",
    "pvp_inspirations": "Sona", "early_rolls": "Seraphine",
}
UNIQUE = {"Evelynn": {"KDA", "Renegade"}, "Alune": {"Heartsteel", "Prodigy"},
          "Kayle": {"Pentakill", "Swiftstriker"}, "Zac": {"BeachPop", "Juggernaut"}}
STARS = {"Vayne": {"Rock", "Trickshot"}, "Yasuo": {"TrueDamage", "Slayer"},
         "AkaliKDA": {"KDA"}, "Mordekaiser": {"Pentakill"}}
ITEMS = {"Jinx": {"IonicSpark", "Hitmaker"}, "Ashe": {"BeachPop"},
         "Samira": {"Classical", "Renegade", "Trickshot"}}


def samples(key, seed=190228):
    """Synthetic mechanic observations near each boundary plus random states."""
    lv, a, b = SPEC[key]
    rng = Random(seed)
    points = set(product({1, 10, max(1, lv-1), lv}, {0, a-1, a, a+1},
                         {0, max(0, b-1), b, b+1}))
    for _ in range(192):
        points.add((rng.randint(1, 10), rng.randint(0, 2*a), rng.randint(0, 2*b+1)))
    for x, y, z in sorted(points):
        yield (x, y, z), x >= lv and y >= a and z >= b


def dominates(x, cut):
    return x[0] >= cut[0] and x[1] >= cut[1] and x[2] >= cut[2]


def fit(examples):
    """Minimal positive frontier for monotone features. Reject conflicting labels."""
    rows = list(examples)
    frontier = []
    for x, positive in sorted(rows):
        if positive and not any(dominates(x, p) for p in frontier):
            frontier.append(x)
    if not frontier or any(p != any(dominates(x, c) for c in frontier) for x, p in rows):
        raise ValueError("Inconsistent unlock observations")
    return tuple(frontier)


@lru_cache(maxsize=1)
def learn():
    return {key: fit(samples(key)) for key in SPEC}


@lru_cache(maxsize=1)
def metadata():
    data = json.loads(Path(__file__).with_name("choko_s19_source.json").read_text(
        encoding="utf-8-sig"))["gamedata"]
    names = {c["key"]: c["zh"] for c in data["champions"] if c.get("lock")}
    if set(names) != set(SPEC) or len(set(names.values())) != len(names):
        raise ValueError("S19 unlock roster mismatch")
    bps = {t["key"]: min(t["breakpoints"]) for t in data["traits"]
           if t["kind"] != "unique" and t["breakpoints"]}
    prices = {c["zh"]: c["cost"] for c in data["champions"] if c["cost"] > 5}
    return names, bps, prices


class UnlockTracker:
    def __init__(self, catalog):
        self.cat = catalog
        self.names, self.bps, self.prices = metadata()
        self.lookup = {v: k for k, v in self.names.items()}
        self.model = learn()
        self.opened = set()
        self.observed = set()
        self.pending = deque()
        self.progress = {}
        self.totals = Counter()
        self.seen = set()
        self.streak = 0
        self.last_shop = set()
        self.hud_totals = {}
        self.hud_field = {}
        self.combat_balance = None
        self.conflict = False
        self.prep = None
        self.hp_estimate = False
        self.lower_bounds = set()

    def _record(self, key, level, value, second=0):
        self.progress[key] = (int(level), int(value), int(second))

    def _resolve(self):
        hit = {k for k, point in self.progress.items() if k not in self.opened and
               EXCLUDES.get(k) not in self.opened and
               any(dominates(point, cut) for cut in self.model[k])}
        if set(EXCLUDES) <= hit:
            self.conflict = True
        if self.conflict:
            hit.difference_update(EXCLUDES)
        for k in sorted(hit):
            self.opened.add(k)
            self.pending.append(self.names[k])
        return hit

    def allowed(self, name):
        key = self.lookup.get(name)
        return key is None or key in self.opened

    def observed_shop(self, shop):
        """Separate repeated exact OCR sightings from predicted eligibility."""
        now = {(i, self.lookup[n]) for i, n in enumerate(shop) if n in self.lookup}
        self.observed.update(k for i, k in now & self.last_shop)
        self.last_shop = now

    def reroll(self, stage):
        if stage in ("1-1", "1-2", "1-3", "1-4", "2-1", "2-2", "2-3"):
            self.totals["early_rolls"] += 1
            self._record("Seraphine", 1, self.totals["early_rolls"])
            return self._resolve()
        return set()

    def board(self, units, level, *, partial=False, combat=False, front=None,
              beach_costs=None, vest_on_caster_or_marksman=None, equipment=None, collab=None):
        """Use fielded units only. Verify each live star and item on the same holder."""
        counts, stars, traits = Counter(), {}, {}
        rows = []
        for unit in units:
            info = self.cat.champs.get(unit.name)
            if info is None:
                continue
            key = info.key
            rows.append((unit, info))
            if key not in traits:
                traits[key] = set(info.traits)
                if collab is not None and key in collab:
                    traits[key].add("Collab")
                counts.update(traits[key])
            if not partial or unit.verified_live_star:
                stars[key] = max(stars.get(key, 0), unit.star)
        put = lambda k, n: self._record(k, level, n)
        counts["KDA"] = sum(stars.get(c,1) for c,t in traits.items() if "KDA" in t)
        for k, ts in UNIQUE.items():
            put(k, sum(bool(t & ts) for t in traits.values()))
        put("Smeech", sum(counts[t] >= n for t, n in self.bps.items()))
        if partial:
            from tft_unlock_events import VEST_ROLES
            if any(c.key in VEST_ROLES and u.gear_source=="component"
                   and u.component=="鎖子甲" for u,c in rows):
                vest_on_caster_or_marksman=True
            self.lower_bounds.update(UNIQUE)
            self.lower_bounds.add("Smeech")
            equipment = dict(equipment or {})
            for unit,info in rows:
                if unit.slot_key is not None and unit.verified_completed_slots:
                    equipment[unit.slot_key] = max(equipment.get(unit.slot_key,0),
                                                   unit.verified_completed_slots)
            for k,ts in STARS.items():
                known = [stars[c] for c,t in traits.items() if c in stars and t & ts]
                if known:
                    put(k,sum(known))
                    self.lower_bounds.add(k)
            for k,target in (("Kobuko","Ziggs"),("Tibbers","Annie")):
                known = [(min(2,u.star),max(u.verified_completed_slots,equipment.get(u.slot_key,0)))
                         for u,c in rows if c.key==target and u.verified_live_star]
                if known:
                    self._record(k,level,*max(known))
                    self.lower_bounds.add(k)
            lunar = [stars[n] for n in ("Alune","Yone") if n in stars]
            if lunar:
                put("Aphelios",max(lunar))
                self.lower_bounds.add("Aphelios")
            if equipment:
                for k, ts in ITEMS.items():
                    verified = [equipment[u.slot_key] for u, c in rows
                                if u.slot_key in equipment and ts & traits[c.key]]
                    if verified:
                        put(k, max(verified))
                        self.lower_bounds.add(k)
        if not partial:
            for k, ts in STARS.items():
                put(k, sum(stars[c] for c, t in traits.items() if t & ts))
            for k, ts in ITEMS.items():
                put(k, max((u.items for u, c in rows if ts & traits[c.key]), default=0))
            for k, target in (("Kobuko", "Ziggs"), ("Tibbers", "Annie")):
                # Stars and item must belong to the same copy.
                best = max(((min(2, u.star), u.items) for u, c in rows
                            if c.key == target), default=(0, 0))
                self._record(k, level, *best)
            put("Aphelios", max(stars.get("Alune", 0), stars.get("Yone", 0)))
        if front is not None:
            put("Vladimir", int(front == 1))
        if combat and beach_costs is not None:
            put("Taliyah", len(set(beach_costs) & {1, 2, 3, 4, 5}))
        if vest_on_caster_or_marksman is not None:
            put("Alistar", int(vest_on_caster_or_marksman))
        return self._resolve()

    def observe_balance(self,stage,level,gold):
        """Only a repeated qualifying combat balance can release the Pyke reserve."""
        current=(stage,level,gold)
        previous,self.combat_balance=self.combat_balance,current
        if (current!=previous or not stage or stage.endswith("-4") or "Pyke" in self.opened
                or type(level) is not int or not SPEC["Pyke"][0]<=level<=10
                or type(gold) is not int or not SPEC["Pyke"][1]<=gold<=200):
            return set()
        return self.event(("balance",stage),level,gold=gold)

    def stage_transition(self, previous, current, hp):
        """Live only. Never borrow the next round's level for a combat.
        HP is a noisy proxy, never proof that the client granted an unlock.
        """
        from tft_sim_trainer import STAGES
        if previous == current:
            return
        prep, self.prep = self.prep, None
        if (previous not in STAGES or current not in STAGES or
                STAGES.index(current) != STAGES.index(previous) + 1):
            self.streak = 0
            return
        if previous.startswith("1-") or previous.endswith(("-4", "-7")):
            return
        if (not prep or prep[0] != previous or hp is None or prep[2] is None
                or not 0 < hp <= prep[2] <= 100 or prep[2] - hp > 40):
            self.streak = 0
            return
        self.hp_estimate = True
        self.event(("live", previous), prep[1], pvp=True, won=hp == prep[2])

    def event(self, token, level, *, pvp=False, won=None, gold=None, members=None,
              hyper=False, xayah=False, **deltas):
        """One verified event per token. Absent combat metrics stay unobserved.
        Deltas refer to the qualified source only, e.g. the strongest Malzahar.
        """
        if token in self.seen:
            return set()
        if not 1 <= level <= 10 or any(k not in (set(COUNTERS) - {"early_rolls"}) | {"malz_damage"}
                                      or not isinstance(v, int) or v < 0 for k, v in deltas.items()):
            raise ValueError("Invalid combat event")
        self.seen.add(token)
        if gold is not None:
            self._record("Pyke", level, gold)
        if pvp and won is not None:
            if level < 8:
                self.streak = 0
            else:
                self.streak = max(0, self.streak)+1 if won else min(0, self.streak)-1
                # Both runs must be earned at level 8+, in either order.
                self.totals["best_win"] = max(self.totals["best_win"], self.streak)
                self.totals["best_loss"] = max(self.totals["best_loss"], -self.streak)
                self._record("Rakan", level, self.totals["best_win"], self.totals["best_loss"])
        for k, v in deltas.items():
            if ((k.startswith("hyper_") and not hyper) or
                (k.startswith("xayah_") and not xayah) or
                (k == "pvp_inspirations" and not pvp)):
                continue
            self.totals[k] += v
        if members is not None:
            self.totals["members"] = max(self.totals["members"], len(set(members)))
        if "members" in self.totals or "malz_damage" in self.totals:
            self._record("BaronNashor", level, self.totals["members"], self.totals["malz_damage"])
        for metric, key in COUNTERS.items():
            if metric in self.totals:
                self._record(key, level, self.totals[metric])
        return self._resolve()

    def confirm_objectives(self,level,first,second,stage=None):
        """The HUD shows absolute match totals. Never sum overlapping observations."""
        from tft_unlock_hud import goal,GOALS,FIELD_GOALS
        confirmed = {}
        if type(level) is not int or not 1<=level<=10:
            return confirmed
        for metric,value in first.items():
            if (metric not in GOALS or type(value) is not int or type(second.get(metric)) is not int
                    or value!=second[metric]
                    or not 0<=value<=goal(metric) or value<self.totals.get(metric,0)):
                continue
            confirmed[metric]=value
            if metric in FIELD_GOALS:
                # Snapshot only. A full bar in a locked tooltip is not proof
                # that a level requirement or end-of-round check succeeded.
                self.hud_field[metric]=(stage,level,value)
                continue
            self.totals[metric]=self.hud_totals[metric]=value
            if metric=="malz_damage":
                self._record("BaronNashor",level,self.totals["members"],value)
            else:
                self._record(COUNTERS[metric],level,value)
        if confirmed:
            self._resolve()
        return confirmed

    def summary(self):
        return {"predicted": sorted(self.opened), "shop_seen_twice": sorted(self.observed),
                "progress": dict(self.progress), "hud_totals":dict(self.hud_totals),
                "hud_field":dict(self.hud_field),
                "unknown": sorted(set(SPEC)-self.progress.keys()-self.observed),
                "lower_bounds": sorted(self.lower_bounds), "rakan_streak": self.streak,
                "rakan_hp_estimate": self.hp_estimate, "akali_ambiguous": self.conflict}

    def shop(self, level, owned, rng):
        """Legendary price and odds tier are distinct. Reserve the rightmost
        slot for one unlock per refresh. Unknown contesting players are omitted.
        """
        left = Counter(owned)
        featured = None
        while self.pending:
            name = self.pending.popleft()
            info = self.cat.champs[name]
            if left[name] < self.cat.pool_sizes[info.cost]:
                featured = name
                left[name] += 1
                break
        odds = self.cat.odds_for(level)
        shop = []
        for _ in range(5 - int(featured is not None)):
            tier = rng.choices((1, 2, 3, 4, 5), weights=odds)[0]
            size = self.cat.pool_sizes[tier]
            pool = [c.name for c in self.cat.by_cost[tier]
                    if self.allowed(c.name) and left[c.name] < size]
            if not pool:
                shop.append(None)
                continue
            name = rng.choices(pool, weights=[size-left[n] for n in pool])[0]
            left[name] += 1
            shop.append(name)
        if featured:
            shop.append(featured)
        return tuple(shop)
