"""S19.2 numeric spell profiles, keyed by the same slugs as tft_s19_stats.json.

Single-form approximation. Fold multi-hit sequences and periodic damage into
cast totals. Radius and target caps, flight paths, random hits and procs are
estimates. A zero hit is a support, passive or empowered attack, not missing data.
"""
from dataclasses import dataclass

Z = (0,0,0)


@dataclass(frozen=True)
class Spell:
    hit: tuple = Z
    targets: int = 1
    splash: tuple | None = None
    heal: tuple = Z
    shield: tuple = Z
    stun: tuple = Z
    bonus: tuple = Z
    split: tuple = Z
    duration: float = 4
    physical: bool | None = None
    # timed attack replacements
    charges: int = 0
    haste: float = 0


def times(values, n):
    return tuple(v*n for v in values)


def cc(seconds):
    return (seconds,)*3


EXTRA = {
    "Ahri": Spell((27,40,400)),
    "AkaliKDA": Spell((80,120,5999),3),
    "AkaliTrueDamage": Spell((550,835,9999)),
    "Alune": Spell((315,475,2250),4,Z,split=(340,510,2750)),
    "Amumu": Spell((100,150,240),4,heal=(450,575,725),stun=(1.25,1.5,1.75)),
    "Annie": Spell((80,120,180),3,shield=(300,350,475)),
    "Aphelios": Spell((375,565,8300),3,split=times((56.5,85,8300),16)),
    "Ashe": Spell(times((35,53,80),3),charges=6,haste=.5),
    "Bard": Spell((265,400,690),4,physical=False),
    "BaronNashor": Spell(Z,20,split=(1200,1825,5475),stun=cc(1)),
    "Braum": Spell((120,180,300),3,shield=(385,523,731.5),stun=cc(1)),
    "Briar": Spell((95,145,230),2,heal=(80,120,160)),
    "Camille": Spell((255,380,610),2),
    "DrMundo": Spell((125,197.5,764.75),3,heal=(606,831,7212)),
    "Draven": Spell((155,235,370),3,Z,split=times((140,215,335),3)),
    "Ekko": Spell((230,345,675),heal=(125,150,200)),
    "Elise": Spell((90,135,200),heal=(230,300,350),stun=cc(1.5)),
    "Evelynn": Spell((230,345,550)),
    "Ezreal": Spell((230,345,530),3,(76,114,175)),
    "Galio": Spell((120,180,300),shield=(410,548,906.5),stun=cc(1)),
    "Garen": Spell((70,105,1500),3,heal=(531,716,2005.5)),
    "Gnar": Spell((120,180,270)),
    "Graves": Spell(times((47,70,360),5),charges=2,haste=1.25),
    "Gwen": Spell((90,135,4000),3,bonus=(60,90,1000),split=(870,1375,8000)),
    "Illaoi": Spell((120,180,270),2,heal=(300,350,550)),
    "Janna": Spell((155,250,9999),3),
    "Jax": Spell((190,285,450)),
    "Jinx": Spell(Z,3,split=times((51,77,380),8)),  # estimated burst size
    "KSante": Spell((150,225,360),3,shield=(600,700,850),stun=cc(1.25)),
    "KaiSa": Spell(bonus=(41,62,100)),
    "Karthus": Spell((440,660,1000)),
    "Katarina": Spell((360,540,895),3,(120,180,285)),
    "Kayn": Spell((120,185,285),2),
    "Kennen": Spell((12,18,30),4),
    "Kobuko": Spell(heal=times((42,57.5,82.5),8)),
    "LeeSin": Spell((505.5,799,24816),3,(215,340,10560),stun=(1,1,10)),
    "Leona": Spell(Z,3,shield=(625,775,1500),split=(350,525,37500)),
    "Lillia": Spell((120,180,270),3,heal=(330,400,600)),
    "Locke": Spell(times((15,22,400),3),bonus=(50,75,500)),
    "Lucian": Spell(times((98,147,223),2)),
    "Lulu": Spell(),
    "Lux": Spell((300,450,675),2,(160,240,360)),
    "Malzahar": Spell((419,631,1004),3,(144,216,344)),
    "Mel": Spell(Z,3,split=(570,870,12000)),
    "MissFortune": Spell(Z,4,split=times((165,250,2245),sum(max(.2,.7**n) for n in range(12)))),
    "Mordekaiser": Spell((125,187.5,1000),4),
    "Nasus": Spell(times((30,45,70),5),3,heal=times((100,130,225),5)),
    "Neeko": Spell(times((74,110,165),3)),
    "Nidalee": Spell((960,1440,396000)),
    "NunuWillump": Spell((120,180,1500),3),
    "Olaf": Spell(),
    "Pyke": Spell((300,470,8000),3,(90,135,1000)),
    "Rakan": Spell(Z,4,split=(1000,1680,76800),stun=cc(.5)),
    "Rell": Spell(times((104,156,1950),4),3,shield=(650,800,2000)),
    "RenataGlasc": Spell((350,520,1200),3,(175,260,600)),
    "Renekton": Spell((176,282,486),3,heal=(180,230,325)),
    "Samira": Spell(times((35,53,79),10),physical=True),
    "Senna": Spell((200,300,510)),
    "Seraphine": Spell((520,780,1150)),
    "Sett": Spell(times((49,88,159),2),heal=(228,260.5,310.5)),
    "Shyvana": Spell(shield=(350,400,1000)),
    "Smeech": Spell((1085,1670,17000),4,(225,350,6600),shield=(250,325,40000),duration=3),
    "Sona": Spell(Z,20,split=(1750,2750,9999999),stun=(2,2,30)),
    "Swain": Spell(times((20,30,48),5),3,heal=(275,350,475)),
    "Syndra": Spell((350,525,850),2,(110,165,265)),
    "Taliyah": Spell(times((200,300,2000),3)),
    "Taric": Spell(shield=(275,350,500)),
    "Teemo": Spell((460,725,13337),4,bonus=(85,130,1337)),
    "Tibbers": Spell(shield=(550,650,800)),
    "Tristana": Spell((310,460,690),3,(155,230,345)),
    "TwistedFate": Spell((125,190,2000),3,(30,45,1000),charges=5,haste=1),
    "Varus": Spell((275,415,660),3,(137.5,207.5,330)),
    "Vi": Spell((650,1000,320000),4,(175,275,20000),shield=(300,400,2500),duration=2),
    "Viego": Spell(times((29,45,70),11)),
    "Vladimir": Spell((110,165,1500),3),
    "Wukong": Spell(Z,4,heal=(508,694.5,2350),split=times((30,45,2500),6)),
    "Xayah": Spell((780,1200,9960)),
    "Yasuo": Spell((180,270,1400),3),
    "Yone": Spell(Z,3,split=(420,630,10500)),
    "Yunara": Spell((17,26,40)),
    "Yuumi": Spell((200,300,1500)),
    "Zeri": Spell(times((155,235,1500),6),3),
    "Ziggs": Spell((155,235,355),3,(70,105,160),bonus=(33,50,75)),
    "Zoe": Spell((470,705,1200)),
}


def expected(key, star):
    """Equivalent damage of a typical cast, for the fast non-tick estimator."""
    spec = EXTRA[key]
    i = star-1
    hit = spec.hit[i]
    if key=="Ahri":
        hit *= 8
    elif key=="Lulu":
        hit = (115,150,215)[i]
    if spec.charges:
        hit *= spec.charges
    splash = spec.splash[i] if spec.splash is not None else hit
    return hit + .2*(min(4,spec.targets)-1)*splash + spec.split[i]


HERO = {
    "Elise": Spell((250,375,600)),
    "Sett": Spell((355,535,850),3,(100,150,240)),
    "Kennen": Spell((115,170,275),3),
    "Lillia": Spell((235,355,545),3),
    "Annie": Spell((190,285,475),3,(60,90,145)),
    "Olaf": Spell((180,270,430),charges=3),
    "Renekton": Spell(times((50,75,130),6)),
}
