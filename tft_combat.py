"""S19 offline estimates. Never invoke the tick loop during live action search.

Base stats and ten spell magnitudes from TFT Flow 19.2 (URL + slug in JSON).
Equipment deltas, mana generation, target caps, duration averaging, trait
multipliers and generic spell profiles are estimates, not client formulas.
"""
from dataclasses import dataclass, replace
from tft_s19_spells import EXTRA, HERO, expected
from tft_combat_augments import Context, Bonus, bonuses, ramp, SUMMON
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path

DATA = json.loads(Path(__file__).with_name("tft_s19_stats.json").read_bytes())
PROFILES = DATA["units"]
ITEMS = DATA["items"]
# Approximate typical mid-fight values, including average ramp for stacking items.
SPECIAL_MODS = {"虛空之門": dict(hp=150)}
MODS = {
    "Deathblade": dict(ad=.55), "GiantSlayer": dict(ad=.2, speed=.15, amp=.10),
    "HextechGunblade": dict(ad=.15, ap=.2, vamp=.18),
    "SpearOfShojin": dict(ad=.15, ap=.15, regen=5),
    "InfinityEdge": dict(ad=.35, crit=.25), "GuinsoosRageblade": dict(speed=.55),
    "VoidStaff": dict(ap=.25, shred=.3), "KrakensFury": dict(speed=.2, ad=.35),
    "NashorsTooth": dict(speed=.35, ap=.2), "LastWhisper": dict(speed=.15, pierce=.3),
    "ArchangelsStaff": dict(ap=.50, mana=15), "Crownguard": dict(ap=.25, hp=230, armor=20),
    "IonicSpark": dict(mr=25, ap=.2, shred=.25), "JeweledGauntlet": dict(ap=.4, crit=.2),
    "BlueBuff": dict(mana=20, regen=3, ap=.15), "SpiritVisage": dict(mr=25, hp=350),
    "GargoyleStoneplate": dict(armor=55, mr=55), "SteadfastHeart": dict(hp=280, armor=30),
    "WarmogsArmor": dict(hp=850), "StrikersFlail": dict(amp=.15, crit=.2),
    "RabadonsDeathcap": dict(ap=.55, amp=.08), "Bloodthirster": dict(ad=.2, mr=20, vamp=.2),
    "SunfireCape": dict(hp=250, armor=25, amp=.08),
    "ThiefsGloves": dict(hp=250, ad=.25, ap=.25, crit=.2),
    "RedBuff": dict(speed=.35, amp=.08), "EdgeOfNight": dict(hp=180, armor=15, ad=.2),
    "SteraksGage": dict(hp=400, ad=.25), "TitansResolve": dict(armor=20, ad=.2, ap=.2),
    "Morellonomicon": dict(hp=150, ap=.25, amp=.08),
    "ProtectorsVow": dict(armor=30, mana=25, hp=200),
    "AdaptiveHelm": dict(mr=25, ap=.2, regen=3),
    "HandOfJustice": dict(ad=.2, ap=.2, vamp=.15),
    "BrambleVest": dict(armor=75, hp=150), "DragonsClaw": dict(mr=75, hp=150),
    "Evenshroud": dict(hp=250, mr=25, pierce=.3), "Quicksilver": dict(speed=.25, mr=25),
}
# Damage per cast, healing per cast, CC seconds, maximum estimated targets.
# Gragas, Yorick and Thresh fold periodic effects into a single cast.
ZERO = (0, 0, 0)
SPELLS = {
    "Qiyana": ((240,360,545), ZERO, ZERO, 2),
    "Gragas": ((117,182.5,284.5), (370,470,632.5), ZERO, 1),
    "Vayne": ((175,265,2400), ZERO, ZERO, 1),
    "Zac": ((250,375,3500), (631,806,2005.5), (.5,.5,.5), 3),
    "Jhin": ((94,141,848), ZERO, ZERO, 1),
    "Thresh": ((50,75,1000), (340,475,1500), ZERO, 3),
    "Kayle": ((180,270,2000), ZERO, ZERO, 3),
    "Yorick": ((200,310,7400), (579,752,1837), ZERO, 3),
    "Aurora": ((320,480,2000), ZERO, ZERO, 3),
    "Alistar": ((100,150,2500), (285,320,2000), (1.5,1.75,8), 3),
}


@dataclass(frozen=True)
class Stats:
    hp: float
    ad: float
    armor: float
    mr: float
    speed: float
    reach: int
    mana: float
    cap: float
    gain: float
    physical: bool
    hit: float
    heal: float
    stun: float
    targets: int
    vamp: float
    pierce: float
    shred: float
    bonus: float
    immune: bool
    shield: float = 0
    scale: float = 1
    regen: float = 0
    reduction: float = 0


@lru_cache(maxsize=8192)
def stats(key, star, gear, hero=False):
    from collections import Counter
    p = PROFILES[key]
    if hero:
        p = {**p, **p["hero"]}
    i = star-1
    mods = Counter()
    for g in gear:
        mods.update(MODS.get(ITEMS.get(g, g), SPECIAL_MODS.get(g, {})))
    physical = p["role"].startswith("Attack")
    attack = 1 + mods["ad"]
    magic = p["ap"]/100 + mods["ap"]
    amp = 1 + mods["amp"]
    speed = p["speed"] * (1 + mods["speed"])
    if key == "Jhin":
        attack += .8 * mods["speed"]
        speed = p["speed"]
    if key in SPELLS:
        hits, heals, cc, targets = SPELLS[key]
        hit, heal, stun = hits[i], heals[i], cc[i]
    else:
        spec = HERO[key] if hero else EXTRA[key]
        hit, heal, stun, targets = spec.hit[i], spec.heal[i], spec.stun[i], spec.targets
        if spec.physical is not None:
            physical = spec.physical
        if key == "Gnar":
            physical = True
        if key=="Vladimir":
            mods["vamp"] += (.3,.3,1)[i]
        if hero and key=="Lillia":
            mods["vamp"] += .18
        if key=="Zeri":
            mods["pierce"] += .35
    scale = (attack if physical else magic)*amp
    shield = 0 if key in SPELLS else spec.shield[i]*magic
    crit = min(1, p["crit"] + mods["crit"]) * (p["crit_damage"]-1)
    bonus = (45,67,500)[i]*magic if key == "Kayle" else 0
    if key in EXTRA:
        bonus = spec.bonus[i] * (attack if key=="KaiSa" else magic)
    basic = (25,38,124)[i] if key == "Jhin" else p["ad"][i]
    if key=="Yone":
        basic = (58,87,130.5)[i]
    return Stats(p["hp"][i]+mods["hp"], basic*attack*amp*(1+crit),
                 p["armor"]+mods["armor"], p["mr"]+mods["mr"], speed,
                 p["reach"], p["mana"][0]+mods["mana"], p["mana"][1],
                 10+mods["regen"], physical, hit*(attack if physical else magic)*amp,
                 heal*magic, stun, targets, mods["vamp"], min(.6, mods["pierce"]),
                 min(.6, mods["shred"]), bonus*amp, key=="Sona" or any(ITEMS.get(g,g)=="Quicksilver" for g in gear),
                 shield, scale, (10,10,40)[i] if key=="NunuWillump" else 0)


@lru_cache(maxsize=8192)
def strength(key, star, gear):
    """Per-unit sustained damage and effective HP proxy against 50 resists."""
    s = stats(key, star, gear)
    rate = s.speed * (s.gain + (4 if s.reach < 3 else 0)) / s.cap if s.cap else 0
    if key == "Jhin":
        rate = s.speed/4
    if key in ("Vayne", "Gragas"):
        rate *= 3
    if key=="Gnar":
        rate=s.speed/3
    elif key=="Smeech":
        rate=.25
    elif key=="Kennen":
        rate=1
    elif key=="Sona":
        rate=(10,10,100/3)[star-1]/s.cap
    basic = s.ad*(1.75 if key=="Jhin" else 1)*s.speed/(1.5-.5*s.pierce) + s.bonus*s.speed/(1.5-.5*s.shred)
    cast = s.hit*rate*(1+.2*(s.targets-1))/(1.5-.5*(s.pierce if s.physical else s.shred))
    if key in EXTRA:
        cast = expected(key,star)*s.scale*rate/(1.5-.5*(s.pierce if s.physical else s.shred))
    if key=="Sona":
        basic = (120,180,1000)[star-1]*s.scale/3
    damage = basic + cast
    hp = (s.hp + min(s.hp, (s.heal+s.shield) * min(rate, .25)*8 + damage*s.vamp*8))
    return sqrt(hp * (1+(s.armor+s.mr)/200) * (damage+10)) * (1+min(.15,s.stun*.05))


@lru_cache(maxsize=16384)
def power(key, star, gear, items, base, back, component=None):
    """Calibrate to existing cost/star scale. Only anonymous gear uses flat credit."""
    raw = strength(key, star, ())
    ref = 260 * (1, 1.65, 2.8)[star-1]
    value = base * (.70 + .30 * min(2, raw/ref))
    value *= strength(key, star, gear) / raw
    if back is not None and back != (PROFILES[key]["reach"] >= 3):
        value *= .9
    known = 3 if any(ITEMS.get(g,g) == "ThiefsGloves" for g in gear) else sum(
        ITEMS.get(g,g) in MODS or g in SPECIAL_MODS for g in gear)
    return value + 2*max(0, items-known-int(bool(component))) + .75*bool(component)


# Local calibration, see calibrate_s19.py. Keep sparse stages and front row unchanged.
ROW_CENTRES = (362,424,498,564)
LOSS_MIDPOINT = {2:3, 3:5}


def unit_damage(major, fraction):
    """Interpolate conditional loss around median. Never infer a win from a HP read."""
    x = min(1.,max(0.,fraction))
    mid = LOSS_MIDPOINT.get(major,4)
    delta = (mid-4)*2*min(x,1-x)
    return min(8,max(1,round(8*x+delta)))


def tile(unit, index, reach):
    """Return (column, depth from the centre), from local grid or canonical bar coords."""
    pos = unit.slot_key
    if isinstance(pos, tuple) and len(pos) == 2 and None not in pos:
        x, y = pos
        if 0 <= x < 7 and 0 <= y < 4:
            return x, y
        if 350 <= y <= 655:
            depth = min(range(4), key=lambda j:abs(y-ROW_CENTRES[j]))
            return max(0,min(6,round((x-(530,590,514,565)[depth])/(124,125,128,131)[depth]))), depth
    return (3,2,4,1,5,0,6)[index%7], (3 if reach >= 3 else 0)


@dataclass
class Fighter:
    key: str
    index: int
    side: int
    star: int
    s: Stats
    x: int
    y: float
    hp: float
    mana: float
    trait: float
    ready: float = 0
    disabled: float = 0
    boosted: float = 0
    charges: int = 0
    swords: int = 0
    attacks: int = 0
    casts: int = 0
    dealt: float = 0
    healed: float = 0
    survived: float = 0
    shield: float = 0
    expires: float = 0
    absorbed: float = 0
    slowed: float = 0
    slow_from: float = 0
    weakened: float = 0
    exposed: float = 0
    shredded: float = 0
    haste: float = 0
    buff_until: float = 0
    form: bool = False
    changed: bool = False
    blocked: int = 0
    shock_time: float = 0
    marks: int = 0
    front: bool = False
    traits: tuple = ()
    gear: tuple = ()
    buffs: frozenset = frozenset()
    aug: Bonus | None = None
    revenge: bool = False
    plates: float = 0
    shatter: float = 0
    aptitude: float = 0
    summon: str = ""

    def protect(self, amount, now, duration):
        self.shield += amount
        self.expires = max(self.expires, now+duration)

    def distance(self, other):
        return max(abs(self.x-other.x), abs(self.y-other.y))


@dataclass(frozen=True)
class Report:
    key: str
    hp: float
    damage: float
    healed: float
    survived: float
    casts: int
    trait_bonus: float
    absorbed: float = 0


@dataclass(frozen=True)
class Battle:
    winner: int  # +1 left, -1 right, 0 draw
    seconds: float
    left: tuple[Report, ...]
    right: tuple[Report, ...]
    skipped: tuple = ()
    gold: tuple = (0,0)


def _team(board, side, catalog, ctx=Context()):
    from tft_evaluator import combat_traits
    counts = combat_traits(board, catalog)
    result = []
    if ctx.solo and len(board)>1:
        raise ValueError("Solo Leveling requires a single supplied champion during its five combats")
    modifiers = bonuses(board,catalog,ctx)
    for i, u in enumerate(board):
        info = catalog.get(u.name)
        p = PROFILES.get(info.key) if info else None
        if not p or not min(p["hp"]) or u.star not in (1,2,3):
            raise ValueError(f"missing combat stats for {u.name!r} at {u.star} stars")
        aug = modifiers[i]
        s = aug.apply(stats(info.key, u.star, tuple(u.item_names), aug.hero))
        # Only activated tiers count. Actual faction-specific buffs are not modelled.
        tiers = sum(counts[t] >= threshold for t in info.traits
                    for threshold in catalog.trait_breakpoints.get(t, ()))
        x, depth = tile(u, i, s.reach)
        result.append(Fighter(info.key, i, side, u.star, s, x, side*(.5+depth),
                              s.hp*aug.start, s.mana, 1+.05*tiers*aug.trait_factor, form=aug.hero,
                              shield=s.hp*aug.opening,expires=35 if aug.opening else 0,
                              front=depth<2,traits=info.traits,gear=u.item_names,buffs=ctx.names,aug=aug))
    # The augment awards an item. Only a fielded holder can summon the Voidspawn.
    # Approximate spawn at combat start.
    for holder in tuple(result):
        if "虛空之門" not in holder.gear:
            continue
        hp, attack = ctx.portal_stats
        if hp:
            portal = replace(ctx, summon_attack=attack)
            result.append(summon("虛空之門",side,portal,len(result),hp,holder.x,.5*side))
    for name in sorted(ctx.names & SUMMON - {"劇場傳奇","虛空之門"}):
        health = ctx.summon_hp
        if name=="鈍化" and ctx.consumed_hp:
            health = .75*ctx.consumed_hp+1150*ctx.stages_since_pick
        if health:
            result.append(summon(name,side,ctx,len(result),health,3,.5*side))
    return result


def summon(name,side,ctx,index,hp,x,y):
    s = Stats(hp,ctx.summon_attack if name=="虛空之門" else 0,
              ctx.summon_armor,ctx.summon_mr,1,1,0,0,0,True,0,0,0,1,0,0,0,0,False,
              reduction=.60 if name=="獻祭假人" else 0)
    return Fighter(name,index,side,1,s,x,y,hp,0,1,aug=Bonus(),summon=name,front=True)


def fight(left, right, catalog, seconds=35, *, left_context=Context(), right_context=Context()):
    """Quarter-second simultaneous resolution. No RNG, file writes or input mutation.

    Approximate grid, with no collision blocking. Unknown health is an error for
    explicit duels. Anonymous equipment gives no fabricated named effects.
    """
    if seconds < .25:
        raise ValueError("a battle needs at least one tick")
    teams = (_team(left, -1, catalog, left_context), _team(right, 1, catalog, right_context))
    team_mana = [0,0]
    contexts=(left_context,right_context)
    statues=[0,0]
    elapsed = 0
    for tick in range(int(seconds*4)):
        now = tick/4
        alive = [[f for f in team if f.hp > 0] for team in teams]
        if not all(alive):
            break
        elapsed = now+.25
        moves, hits, heals = [], [], []
        for team in alive:
            for a in team:
                if a.expires<=now:
                    a.shield = 0
                a.mana += (a.s.regen + 2*("淚如泉湧" in a.buffs and now>=12))*.25
                if a.hp<a.s.hp/2 and "主角威能" in a.buffs:
                    a.plates=30
        if now in (8,18):
            for side,ctx in enumerate(contexts):
                if "奧術：維克特必勝" in ctx.names:
                    for enemy in alive[1-side]:
                        if not enemy.s.immune:
                            enemy.disabled = max(enemy.disabled, now+1.5)
        for side, team in enumerate(alive):
            foes = alive[1-side]
            buffs = contexts[side].names
            if now==12 and buffs.intersection(("電音高潮","電音高潮II")):
                big = "電音高潮II" in buffs
                heals.extend((a,a.s.hp*(.16 if big else .12)) for a in team)
                hits.extend((team[0],b,b.s.hp*(.12 if big else .08),"fixed",0) for b in foes)
            if now and now%3==0 and "點亮星空" in buffs:
                rate = .05+.01*sum("IonicSpark" in a.traits for a in team)
                for enemy in sorted(foes,key=lambda t:-t.hp)[:3]:
                    hits.append((team[0],enemy,rate*enemy.s.hp,"ap",0))
            for a in team:
                a.survived = elapsed
                k,s,i = a.key,a.s,a.star-1
                if a.summon and not s.ad:
                    if k=="防禦高塔" and now and now%4==0:
                        for t in sorted(foes,key=a.distance)[:3]:
                            hits.append((a,t,t.s.hp*.05,"fixed",0))
                    continue
                if now and now%5==0 and "靈魂救贖" in buffs and "振奮盔甲" in a.gear:
                    heals.extend((t,(t.s.hp-t.hp)*.08) for t in team if a.distance(t)<=1)
                if a.revenge:
                    hits.append((a,a,.22*s.hp*.25,"drain",0))
                if not a.changed and k in ("Tibbers","Shyvana"):
                    threshold = .30 if k=="Tibbers" else (.7,.7,.95)[i]
                    if a.hp<=s.hp*threshold:
                        a.changed = True
                        gain = ((300,500,800) if k=="Tibbers" else (250,450,2000))[i]
                        a.hp += gain
                        a.s = replace(s,hp=s.hp+gain,ad=s.ad*(2 if k=="Tibbers" else 1))
                        a.haste += 2 if k=="Tibbers" else (1.5,1.5,2.5)[i]
                if now and now%1==0 and k=="Kennen" and not a.form:
                    hits.extend((a,t,s.hit,"ap",0) for t in foes if a.distance(t)<=1)
                if k=="Sona":
                    if now and now%3==0:
                        a.mana += (30,30,100)[i]
                        for t in sorted(foes,key=a.distance)[:(3,3,10)[i]]:
                            hits.append((a,t,(120,180,1000)[i]*s.scale,"ap",0))
                        for t in sorted(team,key=lambda f:f.hp/f.s.hp)[:(2,2,5)[i]]:
                            t.protect((40,65,9999)[i],now,3)
                    if a.mana < s.cap:
                        continue
                if max(a.disabled, a.ready) > now:
                    continue
                s, k = a.s, a.key
                enemies = sorted(alive[1-side], key=lambda b: (a.distance(b), abs(b.y), b.index))
                b = enemies[0]
                i = a.star-1
                special = k == "Jhin"
                spec = HERO[k] if a.form else EXTRA.get(k)
                if k == "Kayle" and a.boosted and now >= a.boosted:
                    for target in enemies:
                        if b.distance(target) <= 2:
                            extra = a.swords*(45,68,480)[i] if target is b else 0
                            hits.append((a, target, s.hit+extra, "ap", 0))
                    a.boosted = a.swords = 0
                infinite = (special and a.casts >= 3) or (k=="Kayle" and now<a.boosted)
                if not infinite and a.distance(b) > s.reach:
                    moves.append((a, b))
                    continue
                cast = (special and a.attacks % 4 == 3) or (
                    not special and s.cap and a.mana >= s.cap and not a.charges and now>=a.boosted)
                if k=="Gnar":
                    cast = a.attacks%3==2
                elif k=="Smeech":
                    cast = now>=4*(a.casts+1)
                elif k=="Pyke" and min(t.hp/t.s.hp for t in enemies)<(.10,.10,.93)[i]:
                    cast = True
                    enemies.sort(key=lambda f:f.hp/f.s.hp)
                if cast:
                    a.casts += 1
                    if "我們心心相印" in buffs and "IonicSpark" in a.traits:
                        team_mana[side]+=s.cap
                        if team_mana[side]>=650:
                            team_mana[side]-=650
                            for ally in team:
                                if "IonicSpark" in ally.traits:
                                    ally.protect(.10*ally.s.hp,now,6)
                    a.mana = 0
                    if k == "Vayne":
                        a.charges = 3
                    if k in ("Gragas", "Kayle"):
                        a.boosted = now + (5 if k=="Gragas" else 4)
                    if spec:
                        cast_extra(a, team, enemies, spec, now, hits, heals)
                        a.ready = now+(1/s.speed if k=="Gnar" else .5)
                        continue
                    heal = s.heal
                    if k == "Alistar":
                        heal *= 2-a.hp/s.hp
                    if heal:
                        heals.append((a, heal))
                    if k == "Aurora":
                        enemies.sort(key=lambda t: -t.hp)
                    if k not in ("Gragas","Vayne","Kayle"):
                        for j, target in enumerate(enemies[:s.targets]):
                            if j and k != "Aurora" and b.distance(target)>2:
                                continue
                            amount = s.hit
                            if k == "Qiyana" and j:
                                amount *= .5
                            if k == "Aurora" and j >= 2:
                                amount *= (95/320,145/480,1500/2000)[i]
                            hits.append((a, target, amount, "ad" if s.physical else "ap", s.stun))
                    if special:
                        a.attacks += 1
                        a.ready = now+1/s.speed
                    else:
                        a.ready = now+.5
                    continue
                a.attacks += 1
                rate = 1+a.haste+.20*("濃縮咖啡" in buffs and now>=12)
                if a.hp < s.hp/2:
                    rate += a.aug.rush
                if a.buff_until>now:
                    rate += .4
                if a.charges and spec:
                    rate += spec.haste
                if a.slow_from < now < a.slowed:
                    rate *= .8
                a.ready = now + 1/(s.speed*rate*(1.8 if k=="Kayle" and now<a.boosted else 1))
                if k=="KaiSa" and "驚豔全場機率百分百" in buffs:
                    for key in ("KaiSa","Evelynn"):
                        partner = max((x for x in team if x.key==key),key=lambda x:x.star,default=None)
                        if partner:
                            partner.aptitude=min(.75,partner.aptitude+.03)
                b.blocked += 1
                if b.blocked%4==0 and b.shock_time<=now and b.buffs.intersection(("電光反擊","電光反擊II")):
                    b.shock_time=now+1
                    shock = (55 if "電光反擊II" in b.buffs else 25)+min(55,11*len(foes))
                    hits.extend((b,t,shock,"shock",0) for t in team if b.distance(t)<=1)
                if not special:
                    a.mana += s.gain
                if a.charges:
                    a.charges -= 1
                    hits.append((a,b,s.hit,"ad" if s.physical else "ap",0))
                    if k=="Vayne":
                        hits.append((a,b,b.s.hp*(.015,.025,.20)[i],"true",0))
                    if k=="TwistedFate":
                        hits.extend((a,t,spec.splash[i]*s.scale,"ap",0) for t in enemies[1:3])
                else:
                    violins = (4 if a.casts >= 3 else (a.attacks-1)%4+1) if special else 1
                    hits.append((a,b,s.ad*violins*(1+.4*a.aptitude),"ad",0))
                    if special and a.casts >= 3:
                        for j, target in enumerate(enemies[1:], 1):
                            hits.append((a,target,s.ad*violins*.4**j,"ad",0))
                if k=="Kayle" and now<a.boosted:
                    a.swords += 1
                if s.bonus:
                    if k=="KaiSa":
                        if a.attacks%3==0:
                            hits.append((a,b,s.bonus*3,"ad",0))
                    else:
                        hits.append((a,b,s.bonus,"ap",0))
                if k=="Yunara":
                    hits.append((a,b,s.hit*a.casts,"ad",0))
                if k=="Aphelios":
                    hits.append((a,b,(9,14,200)[i]*min(15,a.attacks//4),"ad",0))
                if k=="Olaf" and not a.form:
                    heals.append((a,(18.5,27.5,46)[i]))
                if k=="Shyvana" and a.changed and a.attacks%3==0:
                    hits.extend((a,t,(100,150,3000)[i],"ap",0) for t in enemies if b.distance(t)<=1)
                if k=="Mordekaiser" and a.casts:
                    hits.append((a,b,(315,500,3000)[i]*s.scale,"ap",0))
                if k == "Gragas" and now<a.boosted:
                    hits.append((a,b,s.hit,"ap",0))

        def step(delta):
            return max(-1,min(1,delta))

        shifted = [(a, a.x+step(b.x-a.x), a.y+step(b.y-a.y)) for a,b in moves]
        for a,x,y in shifted:
            a.x, a.y, a.ready = x, y, now+.5
        # Finish incoming hits before self decay, independent of which team is on the left.
        hits.sort(key=lambda entry: 2 if entry[3]=="drain" else int(entry[3]=="shock"))
        for a,b,raw,kind,stun in hits:
            if b.hp<=0:
                continue
            defending = int(b.side>0)
            if kind!="drain" and not b.summon and "獻祭假人" in b.buffs:
                b = next((f for f in alive[defending] if f.summon=="獻祭假人" and f.hp>0), b)
            factor = a.trait*ramp(a.buffs,now,abs(a.y)<2,kind=="ad")
            if a.weakened>now:
                factor *= .90
            if b.exposed>now:
                factor *= 1.08
            corrosion = 3*int(now//2) if b.front and "腐蝕" in a.buffs else 0
            armor = max(0,b.s.armor+b.plates-corrosion-b.shatter)*(1-a.s.pierce)
            mr = max(0,b.s.mr+b.plates-corrosion-b.shatter)*(1-a.s.shred)
            if b.shredded>now:
                mr *= .7
            if kind in ("fixed","drain"):
                damage=raw
            else:
                resist = armor if kind=="ad" else mr if kind in ("ap","shock") else 0
                damage = raw*factor*100/(100+resist)
                if now>=10 and "魂力覺醒" in a.buffs:
                    damage += .10*raw*factor
                if b.key=="Kennen" and not b.form:
                    damage=max(0,damage-(13,16,21)[b.star-1])
                damage *= max(0,1-b.s.reduction)
            absorbed = min(b.shield,damage) if kind!="drain" else 0
            b.shield -= absorbed
            b.absorbed += absorbed
            damage = min(b.hp,damage-absorbed)
            b.hp -= damage
            if kind=="drain":
                continue
            if (a.key=="Evelynn" and a.aptitude>=.75 and b.hp/b.s.hp<.12 or
                    a.key=="Pyke" and b.hp/b.s.hp<(.1,.1,.93)[a.star-1] or
                    a.key=="Sett" and a.form and b.hp/b.s.hp<.14):
                damage += b.hp
                b.hp=0
            a.dealt += damage
            b.mana += min(10,damage*.06)
            if a.s.vamp:
                heals.append((a, damage*a.s.vamp))
                if "全副武裝慷慨大方" in a.buffs and "海克斯科技槍刃" in a.gear:
                    others = [f for f in alive[int(a.side>0)] if f is not a]
                    if others:
                        heals.append((min(others,key=lambda f:f.hp/f.s.hp),damage*.18*.75))
            if a.key=="Jax" and kind=="ap":
                heals.append((a,damage*.2))
            if stun and not b.s.immune:
                b.disabled = max(b.disabled, now+stun)
            if b.hp<=0:
                if b.key=="Olaf" and not b.form and not b.revenge:
                    b.revenge=True
                    b.haste+=1
                    b.hp=b.s.hp
                    continue
                context=contexts[defending]
                if b.summon=="劇場傳奇":
                    for enemy in alive[1-defending]:
                        if enemy.distance(b)<=1 and not enemy.s.immune:
                            enemy.disabled=max(enemy.disabled,now+4)
                if "劇場傳奇" in b.buffs and context.summon_hp>0 and statues[defending]<3:
                    group = teams[defending]
                    group.append(summon("劇場傳奇",b.side,context,len(group),context.summon_hp,b.x,b.y))
                    statues[defending]+=1
                if a.key=="Karthus" or (a.key=="Elise" and a.form):
                    a.mana=a.s.cap
                if a.buffs.intersection(("治癒靈球","治癒靈球II")):
                    target = min(alive[int(a.side>0)],key=b.distance)
                    heals.append((target,575 if "治癒靈球II" in a.buffs else 250))
        for a,amount in heals:
            if a.hp > 0:
                gain = min(amount, a.s.hp-a.hp)
                a.healed += gain
                a.hp += gain
                if a.aug.barrier and amount>gain:
                    a.protect(min(max(0,a.aug.barrier-a.shield),amount-gain),now,seconds)

    def reports(team):
        return tuple(Report(f.key, f.hp, f.dealt, f.healed, f.survived,
                            f.casts, f.trait-1, f.absorbed) for f in team)

    alive = [int(any(f.hp > 0 for f in team)) for team in teams]
    return Battle(alive[0]-alive[1], elapsed, *map(reports, teams),
                  (left_context.skipped, right_context.skipped),
                  tuple(sum(int((f.s.hp-f.hp)//700) for f in team if f.summon=="皮納塔")
                        for team in teams))



def cast_extra(a, allies, enemies, spec, now, hits, heals):
    """Resolve the distinct S19 spell profiles without mutating any catalog data."""
    k, s, i = a.key, a.s, a.star-1
    if k in ("Galio","Elise") and not a.form:
        enemies.sort(key=lambda f:-f.dealt)
    elif k in ("Locke","Zoe","Briar"):
        enemies.sort(key=a.distance,reverse=True)
    b = enemies[0]
    near = sorted((x for x in allies if x is not a),key=lambda x:(a.distance(x),x.hp/x.s.hp))
    if s.shield:
        a.protect(s.shield,now,spec.duration)
    if k=="Taric" and near:
        min(near,key=lambda f:f.hp/f.s.hp).protect(s.shield,now,4)
    elif k=="Vi":
        for t in near[:(2,2,10)[i]]:
            t.protect((125,165,215)[i],now,2)
    elif k=="Sona":
        for t in allies:
            t.protect((300,650,99999)[i]/len(allies),now,5)
    elif k=="Lulu":
        target = max(near or [a],key=lambda f:f.s.ad*f.s.speed)
        if a.casts%2:
            target.buff_until = now+5
        else:
            target.protect((175,260,395)[i],now,5)
    elif k=="Nasus":
        heals.extend((t,(100,150,250)[i]) for t in near if a.distance(t)<=2)
    if k=="Ekko":
        heals.append((a,.35*(s.hp-a.hp)))
    if k=="Elise" and not a.form and a.casts==1:
        delta = (280,330,400)[i]
        a.hp += delta
        a.s = replace(s,hp=s.hp+delta)
    elif s.heal:
        heals.append((a,s.heal))
    if spec.charges:
        a.charges = spec.charges+(a.casts-1 if k=="Olaf" else 0)
        return
    if k=="Gnar":
        a.attacks += 1
        a.haste += .09
    if k in ("KaiSa","Jax"):
        a.haste += .15
    if k in ("Yunara","KaiSa","Lulu","Taric"):
        return
    if k=="Mordekaiser" and a.casts==1:
        a.s = replace(s,reach=s.reach+1,vamp=s.vamp+.20)
    if k=="Aphelios":
        a.buff_until=now+4
    targets = enemies[:s.targets]
    if k in ("Braum","Lillia","Renekton","Katarina","Swain","Nasus","Wukong","Smeech"):
        targets = [t for t in targets if a.distance(t)<=2] or [b]
    if k=="Janna" and a.casts>=(4,4,1)[i]:
        hits.extend((a,t,(1950,3000,9000)[i]/9,"ap",0) for t in enemies)
    if k=="Vladimir" and a.casts%(5,5,1)[i]==0:
        hits.extend((a,t,(400,640,9999)[i]*s.scale,"ap",0) for t in enemies)
    for j,t in enumerate(targets):
        hit = spec.splash[i]*s.scale if j and spec.splash else s.hit
        hit += spec.split[i]*s.scale/len(targets)
        stun = s.stun
        if k=="Ahri":
            hit *= min(14,6+(a.casts-1)*(2,2,4)[i])
        elif k=="AkaliKDA":
            t.exposed = now+8
            if a.casts%3==0:
                hit += (260,390,19497)[i]*s.scale
        elif k=="AkaliTrueDamage" or (k=="Elise" and a.form):
            if t.summon or "Tank" in PROFILES[t.key]["role"]:
                hit *= 1.5 if k=="AkaliTrueDamage" else 1.4
        elif k=="Bard":
            hit *= .7**j
        elif k=="Briar" and not j:
            hit += 3*(83,125,210)[i]*s.scale
        elif k in ("Garen","Lillia") and not a.form:
            t.weakened=now+4
        elif k=="Xayah":
            t.shatter+=(30,30,60)[i]
        elif k=="Varus":
            if now>=t.slowed:
                t.slow_from=now
            t.slowed=now+4
        elif k=="Malzahar":
            t.shredded=now+4
        elif k=="Leona":
            t.shatter+=4
        elif k=="Senna" and a.casts%2==0:
            hit *= 1.5
        elif k=="Taliyah" and a.casts%(3,3,1)[i]==0:
            hit = (160,240,2000)[i]*s.scale+(.03,.04,.5)[i]*t.s.hp
            stun=.5
        elif k=="Yasuo" and a.casts%3==0:
            hit = ((210,315,2200)[i]+(0 if j else (400,600,2500)[i]))*s.scale
            stun=0 if j else .75
        elif k=="Yuumi":
            t.shatter+=1
            if a.casts%5==0:
                hit *= 3.25
        elif k=="Locke":
            a.marks+=1
            hit *= 1+.15*a.marks
        if hit:
            hits.append((a,t,hit,"ad" if s.physical else "ap",stun))
