"""Replay fixed S19 specialist holdouts with the production inference API."""
from dataclasses import replace
from random import Random
import json

from tft_unlock_models import MODELS, UnlockModels
from tft_unlock_events import neighbors
from tft_unlock_drill import TARGETS, scenario, options
from tft_unlocks import UnlockTracker
from tft_ppo_env import Shared, TFTEnv, STAGES, UnitState, A_END, A_REROLL

LIMITS = dict(Seraphine=3, AkaliKDA=4, Mordekaiser=4, Smeech=4,
              Teemo=16, AkaliTrueDamage=18, BaronNashor=20, Taliyah=5)
BASE = dict(Teemo="Ziggs Kobuko Tristana Lulu", AkaliTrueDamage="Ekko Senna Kennen Qiyana Yasuo",
            BaronNashor="Malzahar", Taliyah="Taric Renekton Syndra Graves Zoe Vi")


def setup(shared, seed, key):
    rng = Random(seed)
    env = TFTEnv(shared, seed=seed, hide_guide=True, simulate_unlock_events=True)
    cards = {c.key: c for c in shared.catalog.champs.values()}
    if key in TARGETS:
        scenario(env, key, rng)
        env.unlocks = UnlockTracker(env.cat)
        if key == "Seraphine":
            env.gold = rng.randint(8, 16)
            env.s_idx = STAGES.index("2-1")
        if key == "Smeech" and env.level < 9:
            env.level = 9
            taken = {u.name for u in env.board + env.bench}
            pool = [c for c in cards.values() if c.name not in env.unlocks.lookup
                    and c.name not in taken and c.slots == 1]
            env.board += (UnitState(rng.choice(pool).name),)
    else:
        env.level = rng.choice([8, 9, 10])
        env.s_idx = STAGES.index("5-1")
        env.gold = rng.randint(42, 65)
        base = BASE[key].split()
        pool = [c.key for c in cards.values() if c.key not in base
                and c.name not in env.unlocks.lookup and c.slots == 1]
        picks = base + rng.sample(pool, env.level + 2 - len(base))
        if key == "BaronNashor":
            tail = picks[1:]
            rng.shuffle(tail)
            picks = picks[:1] + tail
        else:
            rng.shuffle(picks)
        units = []
        for name in picks:
            card = cards[name]
            if card.name in env.unlocks.lookup:
                env.unlocks.opened.add(name)
            stars = [1, 2, 2] if name not in base else ([2, 2, 3] if card.cost < 4 else [1, 2])
            star = rng.choice(stars)
            if name == "Malzahar" and key == "BaronNashor":
                star = rng.choice([2, 3, 3])
            items = rng.randint(2, 3) if name == "Malzahar" else rng.randint(0, 2)
            units.append(UnitState(card.name, star, items))
        env.board, env.bench = tuple(units[:-2]), tuple(units[-2:])
    env.major, env.minor = map(int, STAGES[env.s_idx].split("-"))
    env.is_pve = env.is_carousel = False
    env._refresh()
    assert key not in env.unlocks.opened
    assert all(env.unlocks.allowed(u.name) for u in env.board + env.bench)
    return env


def layouts(env, cells, centers):
    """One legal sandbox rearrangement per turn. Only bench swaps use PPO action IDs."""
    free = [(r, c) for r in range(4) for c in range(7)
            if (r, c) not in cells and (r, c) not in centers]
    zone = set().union(*(neighbors(cell) for cell in centers))
    yield (A_END, cells, centers), env.board, cells, centers
    for i, old in enumerate(cells):
        for j in range(i):
            if (old in zone) != (cells[j] in zone):
                dest = cells.copy()
                dest[i], dest[j] = dest[j], dest[i]
                yield (A_END, dest, centers), env.board, dest, centers
        for new in free:
            if (old in zone) != (new in zone):
                dest = cells.copy()
                dest[i] = new
                yield (A_END, dest, centers), env.board, dest, centers
    for i in range(len(centers)):
        for new in free:
            dest = centers.copy()
            dest[i] = new
            yield (A_END, cells, dest), env.board, cells, dest
    for action, board in options(env, "Taliyah"):
        if action != A_END:
            yield (action, cells, centers), board, cells, centers


def replay(shared, models, key, seed):
    env = setup(shared, seed, key)
    sim = env.event_sim
    combat = Random(seed + 55037)
    if key == "Taliyah":
        players, centers, _, _ = sim.forecast(env.board, env.level, True)
        cells = [u.cell for u in players]
    for turn in range(LIMITS[key]):
        sim.rng = Random(seed*71 + turn)
        won = combat.random() < .64
        action = A_END
        if key == "Seraphine":
            env.s_idx = STAGES.index("2-1") + turn
            env.major, env.minor = 2, turn + 1
            env.actions_this_round = env.rolls_this_round = 0
            for _ in range(models.rerolls(turn, env.gold)):
                assert env.mask()[A_REROLL]
                env.step(A_REROLL)
                if key in env.unlocks.opened:
                    break
        elif key == "BaronNashor":
            sim.on_refresh(env.board)
            for visit in (0, 1):
                buy, roll = models.market(env.gold, sim.offer, sim.instruments, refresh=visit == 0)
                if buy and not sim.buy_instrument(env):
                    raise ValueError("Invalid purchase")
                if not roll:
                    break
                env.gold -= 2
                sim.on_refresh(env.board)
        elif key == "Taliyah":
            action, cells, centers = models.layout(env.cat, list(layouts(env, cells, centers)))
        else:
            action = models.swap(key, env.cat, list(options(env, key)), sim.group)
        if action != A_END:
            assert env.mask()[action]
            env.step(action)
            env.actions_this_round = env.board_moves_streak = 0
        if key != "Seraphine":
            players, beach, spans, kills = sim.forecast(env.board, env.level, won)
            if key == "Taliyah":
                players = [replace(u, cell=p) for u, p in zip(players, cells)]
                beach = centers
            sim.apply(env.unlocks, ("test", turn), env.level, players, pvp=True, won=won,
                      gold=env.gold, instruments=beach, spans=spans, kills=kills)
        if key in env.unlocks.opened:
            return turn + 1
    return 0


if __name__ == "__main__":
    shared, models = Shared(), UnlockModels()
    info = json.loads((MODELS / "manifest.json").read_text(encoding="utf8"))
    mismatch = []
    for key, row in info["multi"].items():
        start = row["seed"] + 80000
        rounds = [replay(shared, models, key, i) for i in range(start, start+192)]
        result = sum(t > 0 for t in rounds), sum(t > 1 for t in rounds)
        expected = row["metrics"]["trained"], row["multi"]
        print(key, result, "expected", expected, flush=True)
        if result != expected:
            mismatch.append(key)
    if mismatch:
        raise SystemExit("Mismatch: " + ", ".join(mismatch))
