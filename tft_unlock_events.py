"""S19 offline event reconstruction. No PPO actions, labels or rewards here.

Explicitly opt in with TFTEnv(..., simulate_unlock_events=True). The aggregate
combat engine has no individual targets, mana, equipment IDs or hexes. Estimates
below are for drills, never live evidence. Source/version notes in HANDOFF.md.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random

# S19 role IDs, not a range test. Source: tft-boost.net/tierlist/champions-unlocks
VEST_ROLES = frozenset("""
Neeko Varus Yunara Ziggs Zoe Ashe Ezreal Karthus Lucian Lulu Lux RenataGlasc
Samira Seraphine Tristana Bard Draven KaiSa Malzahar Senna Syndra Ahri Alune
Aurora Jinx Kayle Mel Vayne Xayah Yuumi Aphelios Janna MissFortune Taliyah Teemo
TwistedFate Zeri
""".split())
# Attack speed and starting/max mana for cast-sensitive counters.
CAST = {
    "Katarina": (0.75, 0, 40),
    "Kobuko": (0.6, 40, 90),
    "Ziggs": (0.7, 0, 50),
    "Lulu": (0.75, 0, 40),
    "Nasus": (0.6, 25, 75),
    "RenataGlasc": (0.75, 0, 45),
    "Samira": (0.75, 0, 55),
    "Tristana": (0.75, 0, 55),
    "Malzahar": (0.8, 0, 55),
    "Jhin": (0.84, 4, 4),
    "Thresh": (0.6, 40, 100),
    "Teemo": (0.8, 0, 100),
    "Vladimir": (0.75, 0, 40),
}
# S19 collaboration roster identifiers, plus Sona in every group.
# https://mobalytics.gg/tft/guides/set-19-collab-combinations
GROUPS = tuple(frozenset(row.split()) | {"Sona"} for row in (
    "Taric Camille Ezreal Senna Tibbers DrMundo",
    "Gnar Camille Nasus Yuumi Shyvana",
    "Kennen Sett Karthus Bard Evelynn TwistedFate",
    "Lillia Karthus Camille Braum Aurora",
    "Taric Kayn RenataGlasc Bard Shyvana",
    "Gnar Kennen Gragas Amumu Aurora",
    "Kayn Varus Karthus Illaoi Tibbers Graves",
    "Elise Kayn Karthus Malzahar Jhin",
    "Sett Yunara Qiyana Braum Xayah",
    "Kennen Gnar Ezreal RenataGlasc Evelynn Locke",
    "Kayn Yunara Nasus Senna Evelynn NunuWillump",
    "Gnar Yunara Gragas Qiyana Syndra Vladimir",
    "Varus Zoe Nasus Bard Draven",
    "Elise Gnar Gragas Qiyana Ezreal Jinx",
    "Katarina Lux Renekton KSante Evelynn Rell",
    "Lillia Illaoi RenataGlasc Briar Mel",
    "Katarina Zoe Gragas Malzahar Garen",
    "Lillia Sett RenataGlasc Draven Jinx Vi",
    "Lillia Ezreal Renekton Malzahar Jinx Zeri",
    "Katarina Yunara Renekton Draven Ahri",
    "Katarina Taric Karthus Galio Xayah",
    "Sett Zoe RenataGlasc Senna Tibbers Rell",
    "Yunara Zoe Illaoi KSante Jhin",
    "Varus Lux Renekton Braum Garen",
    "Sett Gragas Karthus Briar Yuumi",
    "Lillia Lux Qiyana Bard Yorick",
    "Elise Gragas RenataGlasc Draven Graves",
    "Gnar Taric Illaoi Malzahar Ahri",
    "Katarina Varus Illaoi Senna Tibbers TwistedFate",
    "Elise Zoe Nasus Braum Yone",
    "Taric Varus Qiyana Briar Vayne MissFortune",
    "Lillia Yunara Ezreal Galio Garen",
    "Gnar Gragas Renekton KSante Mel",
    "Kennen Karthus Renekton Draven Yone",
    "Sett Varus Nasus Malzahar Aurora",
    "Kennen Zoe Lux Galio Evelynn DrMundo",
    "Katarina Lillia Karthus Syndra Jinx NunuWillump",
    "Kayn RenataGlasc Renekton Braum Evelynn DrMundo",
    "Zoe Camille Illaoi Bard Xayah",
    "Elise Karthus Qiyana KSante Ahri",
))


@dataclass(frozen=True)
class Combatant:
    """One fielded copy. All counters are per fight, never lifetime totals."""
    key: str
    cell: tuple[int, int]
    star: int
    items: tuple[str, ...] = ()
    damage: int = 0
    hits: int = 0
    casts: int = 0
    takedowns: int = 0
    alive_seconds: int = 0


def neighbors(cell):
    r, c = cell
    offset = 1 if r % 2 else -1
    return {(r, c-1), (r, c+1), (r-1, c), (r+1, c),
            (r-1, c+offset), (r+1, c+offset)}


def duration(spans):
    """Union overlapping control windows per victim before summing."""
    targets = {}
    total = 0
    for target, start, stop in sorted(spans):
        if start < 0 or stop < start:
            raise ValueError("invalid control window")
        until = targets.get(target, 0)
        total += max(0, stop-max(start, until))
        targets[target] = max(until, stop)
    return total


class EventSimulation:
    def __init__(self, catalog, seed):
        self.rng = Random(seed)
        self.by_name = catalog.champs
        self.info = {c.key: c for c in catalog.champs.values()}
        self.group = self.rng.choice(GROUPS)
        self.side = self.rng.choice(("A", "B"))
        self.losses = 0
        self.half_hype = 0
        self.instruments = set()
        self.offer = None
        self.vests = {}
        self.last = {}
        self.rounds = 0
        self.offers = 0

    def on_refresh(self, board):
        """Model a separate instrument offer. Seeing one never counts as owning it."""
        self.offer = None
        if any(self.info_key(u) == "Malzahar" for u in board):
            missing = sorted(set(range(1, 6))-self.instruments)
            if missing and self.rng.random() < .25:  # scenario assumption only
                self.offer = self.rng.choice(missing)
                self.offers += 1

    def buy_instrument(self, env):
        """Explicit scenario transaction only. Never auto-spend agent gold."""
        price = self.offer  # one per tier, price = tier in this simulation
        if (price not in range(1, 6) or price in self.instruments or env.gold < price
                or not any(self.info_key(u) == "Malzahar" for u in env.board)):
            return False
        env.gold -= price
        self.instruments.add(price)
        self.offer = None
        return True

    def info_key(self, u):
        c = self.by_name.get(u.name)
        return c.key if c else None

    def on_item(self, before, after):
        # Only a new slot can receive a component. Never reroll it every round.
        for old, new in zip(before, after):
            if old.name == new.name and new.items > old.items:
                if self.rng.randrange(8) == 0 or self.vests.get(id(old)) is old:
                    self.vests[id(new)] = new

    def forecast(self, board, level, won):
        """Approximate atomic combat evidence, not win/loss or PPO reward.
        All randomness is local. No unlock thresholds are used for estimation.
        """
        rng = self.rng
        known = [(u, self.by_name[u.name]) for u in board if u.name in self.by_name]
        seats = [(r,c) for r in range(4) for c in range(7)]
        fighters = []
        seconds = rng.randint(14, 26)
        enemies = max(1, min(10, level + rng.choice((-1, 0, 0, 1))))
        kills = enemies if won else rng.randrange(enemies)
        victims = list(range(enemies))
        spans = []
        for u, c in known:
            preferred = [s for s in seats if (s[0]<2) == (c.attack_range<=2)]
            cell = rng.choice(preferred or seats)
            if getattr(self, "use_layout", False):
                x, y = u.slot_key
                cell = (y,x)
            seats.remove(cell)
            alive = seconds if won and cell[0]>=2 else rng.randint(5, seconds)
            speed, start, mana = CAST.get(c.key, (.72, 0, 65))
            attacks = int(alive*speed)
            taken = alive * (2 if cell[0] < 2 else 1) // 2
            casts = (start + 10*attacks + 4*taken)//mana
            damage = int((attacks*(30+6*c.cost) + casts*(110+35*c.cost))
                         * 1.5**(u.star-1) * (1+.18*u.items))
            assists = sum(rng.random()<min(.9, .25+alive/45) for _ in range(kills))
            vest = int(self.vests.get(id(u)) is u and u.items > 0)
            items = ("ChainVest",)*vest + ("Other",)*(u.items-vest)
            if getattr(self, "use_layout", False):
                from tft_combat import ITEMS
                items = tuple(ITEMS[name] for name in u.item_names)
                if u.component=="鎖子甲":
                    items+=("ChainVest",)
            fighters.append(Combatant(c.key, cell, u.star, items, damage, attacks+taken,
                                      casts, assists, alive))
            if "Classical" in c.traits:
                # Approximate ability coverage on anonymous enemy targets.
                window = {"Katarina": 8, "Nasus": 5, "Samira": 7, "Jhin": 4,
                          "Thresh": 12}.get(c.key, 0)
                if window:
                    for i in range(casts):
                        t = (i+1)*alive//(casts+1)
                        spans.append((rng.choice(victims), t, min(seconds, t+window)))
        bands = len({f.key for f in fighters if "BeachPop" in self.info[f.key].traits})
        instruments = rng.sample(seats, 2 if bands>=5 else 1 if bands>=3 else 0)
        return fighters, instruments, spans, kills

    def apply(self, tracker, token, level, fighters, *, pvp, won, gold,
              instruments=(), spans=(), kills=0, player_damage=0):
        """Convert raw round facts into deltas exactly once, then run learned gates."""
        if token in tracker.seen:
            return set()
        if not 1 <= level <= 10 or player_damage < 0 or (pvp and type(won) is not bool):
            raise ValueError("invalid combat result")
        if len(set(instruments)) != len(instruments) or set(instruments) & {u.cell for u in fighters}:
            raise ValueError("occupied instrument cell")
        if len({u.cell for u in fighters}) != len(fighters):
            raise ValueError("duplicate cell")
        if any(not (0 <= r < 4 and 0 <= c < 7) for r,c in
               [u.cell for u in fighters] + list(instruments)):
            raise ValueError("outside board")
        if any(u.key not in self.info or u.star not in range(1,5) or len(u.items)>3
               or min(u.damage, u.hits, u.casts, u.takedowns, u.alive_seconds)<0
               for u in fighters) or kills<0:
            raise ValueError("invalid combatant or kills")
        seconds = duration(spans)
        counts = Counter(t for k in {u.key for u in fighters} for t in self.info[k].traits)
        def band(trait):
            return [u for u in fighters if trait in self.info[u.key].traits]
        hyper = counts["Hyperpop"] >= 2
        xayah = any(u.key == "Xayah" for u in fighters)
        fields = {}
        if hyper:
            pop = band("Hyperpop")
            fields.update(hyper_casts=sum(u.casts for u in pop), hyper_kills=kills)
            if pvp:
                raw = sum((0,3,6,12,40)[u.star] + u.takedowns for u in pop)
                mult = {2:2, 3:3, 4:5}.get(counts["Hyperpop"], 6)
                fields["hype"], self.half_hype = divmod(raw*mult+self.half_hype, 2)
        if xayah:
            fields["xayah_team_damage"] = sum(u.damage for u in fighters)
            if pvp:
                fields["xayah_player_damage"] = player_damage
        if counts["Classical"] >= 2:
            fields["captivated_seconds"] = seconds
        if counts["IonicSpark"] >= 3:
            fields["cheers"] = sum(u.alive_seconds//4 for u in band("IonicSpark"))
        group = [u for u in fighters if u.key in self.group]
        if pvp and len({u.key for u in group}) >= 3:
            fields["pvp_inspirations"] = sum(u.hits//8 for u in group)
        if pvp and counts["TrueDamage"]>=3:
            if self.side == "A":
                high = counts["TrueDamage"]>=5
                fields["bling"] = kills*(4 if high else 2) + (int(won)*(20 if high else 15))
                self.losses = 0
            else:
                self.losses = 0 if won else self.losses+1
                fields["bling"] = 0 if won else 22+4*self.losses
        elif pvp:
            self.losses = 0
        malz = [u for u in fighters if u.key=="Malzahar"]
        if malz:
            fields["malz_damage"] = max(malz, key=lambda u:(u.star,len(u.items),u.damage)).damage
        active = min(len(instruments), 2 if counts["BeachPop"]>=5 else 1 if counts["BeachPop"]>=3 else 0)
        hexes = set().union(*(neighbors(s) for s in instruments[:active]))
        costs = {self.info[u.key].cost for u in fighters if u.cell in hexes
                 and self.info[u.key].name not in tracker.prices}
        vest = any(u.key in VEST_ROLES and "ChainVest" in u.items for u in fighters)
        front = sum(u.cell[0]<2 for u in fighters)
        # Preserve distinct unit identities and traits for board/level unlocks.
        from tft_evaluator import UnitState
        units = [UnitState(self.info[f.key].name, f.star, len(f.items)) for f in fighters]
        new = tracker.board(units, level, combat=True, front=front, beach_costs=costs,
                            vest_on_caster_or_marksman=vest, collab=self.group)
        new |= tracker.event(token, level, pvp=pvp, won=won, gold=gold, hyper=hyper,
                             xayah=xayah, members=self.instruments if malz else None, **fields)
        self.last = dict(fields, front=front, beach_costs=sorted(costs), vest=vest,
                         instruments=sorted(self.instruments))
        self.rounds += 1
        return new
