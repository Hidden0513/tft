"""Combat-only projections from the pinned Riot 16.24.1 zh_TW catalog.

Do not apply rewards/units a second time if they are already on the input board.
Resolve by ID or exact unique name only. Never infer a variant from ambiguous OCR.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from dataclasses import dataclass, replace
import json
from pathlib import Path

DB = json.loads(Path(__file__).with_name("augment_effects_s19.json").read_bytes())
BY_ID = {r["id"]:r for r in DB["cards"]}
NAMES = defaultdict(list)
for uid, row in BY_ID.items():
    NAMES["".join(row["name"].split())].append(uid)
HERO_CARDS = dict(zip(("泰貝爾！我看不到舞台","咬痕","他是閃電使者","舞動炫步","斧勢漸強","救生員值勤中","關鍵句"),
                      ("Annie","Elise","Kennen","Lillia","Olaf","Renekton","Sett")))
BANDS = set("IonicSpark KDA BeachPop Classical Heartsteel Rock Pentakill TrueDamage Hyperpop ILLBEATS GuFeng Jazz RAndB EDM".split())
STATIC = set("""
四之力 稀有收藏 樂團爭霸 腰帶多多 保鑣訓練 拳擊訓練 天賜聖典 天賜聖典II 天賜聖典III
逆轉佳話 暴擊符文+ 淚如泉湧 模控機械移植 模控機械上鏈 奇異二重唱 奇異二重唱II 奇異二重唱III
雙胞胎 早期教育 或戰或跑 或戰或跑II 中堅自強 靈活變通 巨大強悍 不破金鋼 玻璃大砲II 玻璃大砲
大家來抱抱 大家來抱抱II 堅守前線 投資策略 投資策略II 是我，寶貝 珠光蓮花 珠光蓮花II 大器晚成
「三」之軍團 臨時戰甲 臨時戰甲II 主角威能 誓言守護 熾天使之杖 單人磐核 美味甜點 刀劍湧流
雙生守衛 特性參天 特性參天II 特性參天III 魔杖湧流 黃金巨龍 攜手同行 濃縮咖啡
永遠熾亮燃燒 天寒地凍 不偵察不換陣容 徹夜搖滾 能力值大補包
""".split())
TIMED = set("""
奧術：維克特必勝 飛昇 不完全飛昇 巴龍巢穴 腐蝕 集中火力 魂力覺醒 進入衝撞區
電音高潮 電音高潮II 治癒靈球 治癒靈球II 電光反擊 電光反擊II 點亮星空 我們心心相印 靈魂救贖
全副武裝慷慨大方
""".split())


STATIC.update("""
力量聖杯 烹飪鍋 更致命之刃 致死之帽 冥使威壓 心之抗防 無限守護 猛禽走獸 瘋狂科學 蘭頓之兆
化苦痛為熱情 阿福快打 錫柯的號角 單打獨鬥 小分隊 全心享受 相關人員管理 相關人員管理+
""".split())
TIMED.update(("驚豔全場機率百分百","獨自升等"))
SUMMON = {"護甲立架","劇場傳奇","鈍化","獻祭假人","皮納塔","防禦高塔","虛空之門"}
NONCOMBAT = {"蘑菇大禮包II","4/4拍","3/4拍","討價還價","向上流動"}


def resolve(title):
    if title in BY_ID:
        return title
    title = "".join(str(title).split())
    ids = NAMES.get(DB["aliases"].get(title,title), ())
    return ids[0] if len(ids)==1 else None


def category(uid):
    row = BY_ID[uid]
    name = "".join(row["name"].split())
    if name in SUMMON:
        return "summon"
    if name in NONCOMBAT:
        return "outside_combat"
    if name in HERO_CARDS:
        return "hero"
    if name in TIMED or name in STATIC:
        return "combat"
    return "unmodeled" if set("ODP").intersection(row["tags"]) else "outside_combat"


@dataclass(frozen=True)
class Context:
    cards: tuple = ()
    level: int | None = None
    hp: int = 100
    rounds: int = 0
    interest: int = 0
    gifts: int = 0
    executions: int = 0
    emblem: str = ""
    granted_unit: int | None = None
    headliner: int | None = None
    manager_tiles: tuple = ()
    takedowns: tuple = ()  # per unit, only since the card was acquired
    survival: tuple = ()
    flashes: int = 0
    cooking_stacks: tuple = ()
    # Summons have no champion row. Supply observed HP instead of guessing a level curve.
    summon_hp: float = 0
    summon_attack: float = 0
    summon_armor: float = 0
    summon_mr: float = 0
    consumed_hp: float = 0
    stages_since_pick: int = 0
    solo_combats: int = 0
    stage: int | None = None

    @property
    def portal_stats(self):
        # S19 choko_s19_source patch data. Approximate the five tiers as 2 through 6+.
        hp = self.summon_hp
        if self.stage:
            hp = (1400,1850,2400,2750,3250)[max(0,min(self.stage-2,4))]
        return hp, self.summon_attack or 90

    @property
    def solo(self):
        return self.solo_combats<5 and "獨自升等" in self.names

    def __post_init__(self):
        values = (self.cards,) if isinstance(self.cards,str) else self.cards
        ids = tuple(dict.fromkeys(resolve(v) for v in values))
        if None in ids:
            raise ValueError("unknown or ambiguous augment; supply an exact card ID")
        object.__setattr__(self,"cards",ids)

    @property
    def names(self):
        return frozenset("".join(BY_ID[k]["name"].split()) for k in self.cards)

    @property
    def skipped(self):
        return tuple(k for k in self.cards if category(k) in ("unmodeled","outside_combat")
                     or (category(k)=="summon" and self.summon_hp<=0
                         and not (self.stage and BY_ID[k]["name"]=="虛空之門")
                         and not (self.consumed_hp>0 and BY_ID[k]["name"]=="鈍化")))


@dataclass
class Bonus:
    hp: float = 0
    health_pct: float = 0
    start: float = 1
    res: float = 0
    speed: float = 0
    amp: float = 0
    ad: float = 0
    ap: float = 0
    mana: float = 0
    regen: float = 0
    vamp: float = 0
    barrier: float = 0
    crit: float = 0
    spellcrit: float = 0
    reduction: float = 0
    hero: bool = False
    rush: float = 0
    opening: float = 0
    trait_factor: float = 1

    def apply(self,s):
        """Expected crit, deterministic across both sides."""
        spell = (1+self.amp)*(1+(self.ad if s.physical else self.ap))*(1+self.spellcrit)
        return replace(s,hp=(s.hp+self.hp)*(1+self.health_pct),armor=s.armor+self.res,
                       mr=s.mr+self.res,ad=s.ad*(1+self.ad)*(1+self.amp)*(1+self.crit),
                       speed=s.speed*(1+self.speed),mana=s.mana+self.mana,regen=s.regen+self.regen,
                       bonus=s.bonus*spell,hit=s.hit*spell,scale=s.scale*spell,
                       shield=s.shield*(1+self.ap),heal=s.heal*(1+self.ap),
                       vamp=s.vamp+self.vamp,reduction=self.reduction)


def bonuses(board,catalog,ctx):
    from tft_combat import tile,PROFILES
    from tft_evaluator import combat_traits
    result = [Bonus() for _ in board]
    if not ctx.cards:
        return result
    names = ctx.names
    units = [catalog.get(u.name) for u in board]
    coords = [tile(u,i,c.attack_range if c else 1) for i,(u,c) in enumerate(zip(board,units))]
    count = Counter(u.name for u in board)
    rows = Counter(y for x,y in coords)
    front = rows[0]+rows[1]
    worn = sum(u.items for u in board)
    traits = combat_traits(board,catalog)
    bands = sum(n >= min(catalog.trait_breakpoints.get(t) or (99,)) for t,n in traits.items() if t in BANDS)
    neighbors = [[j for j,(xx,yy) in enumerate(coords) if i!=j and
                  max(abs(x-xx),abs(y-yy))==1] for i,(x,y) in enumerate(coords)]
    unlocked = 0
    if "稀有收藏" in names:
        from tft_unlocks import UnlockTracker
        tracker = UnlockTracker(catalog)
        unlocked = len({u.name for u in board if u.name and not tracker.allowed(u.name)})
    kda = sorted((j for j,c in enumerate(units) if c and "KDA" in c.traits and board[j].items<3),
                 key=lambda j:(board[j].star,units[j].cost,board[j].items),reverse=True)[:2]
    for i,(u,c,b,(x,y)) in enumerate(zip(board,units,result,coords)):
        if not c:
            continue
        gear = u.item_names
        role = PROFILES.get(c.key,{}).get("role","")
        kills = ctx.takedowns[i] if i<len(ctx.takedowns) else 0
        if "烹飪鍋" in names and i<len(ctx.cooking_stacks):
            b.hp += 70*ctx.cooking_stacks[i]
        if "更致命之刃" in names and "死神之刃" in gear:
            b.ad += .01*kills
        if "致死之帽" in names and "死亡之帽" in gear:
            b.ap += .01*kills
            b.regen += kills
        if "冥使威壓" in names and set(c.traits).intersection(("Rock","Pentakill")):
            b.hp += 15*(kills//2)
            b.ap += .02*(kills//2)
            b.ad += .02*(kills//2)
        if "心之抗防" in names and "堅定之心" in gear and i<len(ctx.survival):
            b.hp += 18*(ctx.survival[i]//10)
        if "化苦痛為熱情" in names and "TrueDamage" in c.traits:
            b.hp += 10*(ctx.flashes//30)
            b.speed += .01*(ctx.flashes//30)
        if "阿福快打" in names and any("鍋" in g or "徽章" in g for g in gear):
            b.speed += .20
            b.regen += 3
        if "Heartsteel" in c.traits:
            if "單打獨鬥" in names and ctx.headliner==i:
                b.trait_factor+=1.5
            if "小分隊" in names and sum(z and "Heartsteel" in z.traits for z in units if z)<=3:
                b.trait_factor+=1.4
        if "全心享受" in names and "Jazz" in c.traits:
            b.trait_factor+=2.2
        if "Manager" in c.traits and (x,y) in ctx.manager_tiles and names.intersection(("相關人員管理","相關人員管理+")):
            b.health_pct+=.10
            b.trait_factor+=.50
        if "猛禽走獸" in names and i in kda:
            b.hp += 30
            b.amp += .10  # temporary recommended item proxy
        if "瘋狂科學" in names:  # mean of the two size rolls
            b.speed+=.08
            b.reduction+=.055
            b.health_pct+=.06
            b.ad+=.08
            b.ap+=.08
        for ally,(ax,ay) in zip(board,coords):
            if y==ay and abs(x-ax)<=2:
                if "錫柯的號角" in names and "錫柯的號角" in ally.item_names:
                    b.speed += .33
                if "力量聖杯" in names and "力量聖杯" in ally.item_names:
                    b.ap += .25
                    b.regen += 1
            if y==ay and "無限守護" in names and "無盡之力" in ally.item_names:
                b.opening = .15
            if max(abs(x-ax),abs(y-ay))<=1 and "蘭頓之兆" in names and "蘭頓之兆" in ally.item_names:
                b.res += 40
        if ctx.solo and len(board)==1:
            # Approximate public S19 breakdown, see tftclimb.com/en/cheatsheet/tft-solo-leveling.
            b.hp += 525
            b.ad += .5
            b.ap += .5
            b.crit += .04
            b.speed += 1.5
            b.amp += .3
            b.reduction += .2
            b.vamp += .2
        for name in sorted(names):
            if name in HERO_CARDS and c.key==HERO_CARDS[name]:
                b.hero = i==max((j for j,a in enumerate(board) if a.name==u.name),
                                key=lambda j:(board[j].star,board[j].items))
            elif name=="四之力" and ctx.granted_unit is not None and 0<=ctx.granted_unit<len(board):
                b.hp += 120*board[ctx.granted_unit].items
            elif name=="稀有收藏":
                b.hp += 40*unlocked
                b.speed += .03*unlocked
            elif name=="樂團爭霸" and bands>=2:
                b.ad += .18
                b.ap += .18
            elif name=="腰帶多多" and u.component=="巨人腰帶":
                b.hp += 85
            elif name=="保鑣訓練":
                b.res += 15+2*(ctx.level or len(board))
            elif name=="拳擊訓練":
                b.hp += 30*front
            elif name.startswith("天賜聖典"):
                vamp,cap = {"天賜聖典":(.12,200),"天賜聖典II":(.18,400),"天賜聖典III":(.25,1000)}[name]
                b.vamp += vamp
                b.barrier += cap
            elif name=="逆轉佳話":
                b.hp += 4*max(0,100-ctx.hp)
                b.speed += .004*max(0,100-ctx.hp)
            elif name=="暴擊符文+":
                b.crit += .004
            elif name=="淚如泉湧":
                b.regen += 1
            elif u.items and name in ("模控機械移植","模控機械上鏈"):
                b.hp += 100
                if name=="模控機械移植":
                    b.ad += .15
                else:
                    b.regen += 2
            elif name.startswith("奇異二重唱") and len(neighbors[i])==1 and len(neighbors[neighbors[i][0]])==1:
                dr,amp = {"奇異二重唱":(.03,.05),"奇異二重唱II":(.05,.08),"奇異二重唱III":(.08,.14)}[name]
                b.reduction += dr
                b.amp += amp
            elif name=="雙胞胎" and count[u.name]==2:
                b.res += 30
                b.ap += .30
                b.ad += .30
            elif name=="早期教育":
                rate = (.03+.01*ctx.rounds)*(2 if c.cost==1 else 1)
                b.ap += rate
                b.ad += rate
            elif name in ("或戰或跑","或戰或跑II") and ("Fighter" in role or "Assassin" in role):
                b.rush += .1 if name=="或戰或跑" else .18
                b.speed += b.rush
            elif name=="中堅自強" and (x,y)==(3,0):
                b.amp += .15
                b.health_pct += .25
            elif name=="靈活變通":
                b.hp += 18*sum("徽章" in g for a in board for g in a.item_names)
            elif name=="巨大強悍":
                b.hp += 225
                b.health_pct += .1
            elif name=="不破金鋼" and c.cost<5 and any(v and v.cost==5 for v in units):
                b.reduction += .08
            elif name in ("玻璃大砲","玻璃大砲II") and y>=2:
                b.start = .8
                b.amp += .25 if name.endswith("II") else .16
            elif name in ("大家來抱抱","大家來抱抱II"):
                b.res += (10 if name.endswith("II") else 7)*len(neighbors[i])
            elif name=="堅守前線" and y>=2:
                b.ad += .11*front
                b.ap += .11*front
            elif name in ("投資策略","投資策略II"):
                b.hp += ctx.interest*(10 if name.endswith("II") else 8)
            elif name=="是我，寶貝" and (x,y)==(6,3):
                b.amp += .15
                b.speed += .15
            elif name in ("珠光蓮花","珠光蓮花II"):
                b.crit += .15 if name.endswith("II") else .06
                b.spellcrit += .25 if name.endswith("II") else .16
            elif name=="大器晚成" and c.cost==5:
                b.health_pct += .12
                b.speed += .12
            elif name=="「三」之軍團" and (c.cost==3 or any("徽章" in g for g in gear)):
                b.hp += 150
                b.speed += .12
            elif name in ("臨時戰甲","臨時戰甲II") and not u.items:
                b.res += 55 if name.endswith("II") else 30
            elif name=="主角威能":
                b.res += 10
            elif name=="誓言守護" and "保衛者之誓" in gear:
                b.hp += 175
                b.regen += 1.5
            elif name=="熾天使之杖" and "大天使之杖" in gear:
                b.regen += 2
            elif name=="單人磐核" and "石像鬼磐核" in gear and rows[y]==1:
                b.health_pct += .17
            elif name=="美味甜點":
                b.hp += 16*worn
            elif name=="刀劍湧流" and u.component=="暴風之劍":
                b.speed += .04
            elif name=="魔杖湧流" and u.component=="巨型魔棒":
                b.speed += .05
            elif name=="濃縮咖啡":
                b.speed += .1
            elif name=="黃金巨龍" and "權貴之甲" in gear:
                b.hp += 600
                b.reduction += .15
            elif name=="雙生守衛" and y==0 and rows[0]==2:
                b.hp += 100
                b.res += 35
            elif name.startswith("特性參天"):
                n = sum(bool(other and set(c.traits).intersection(other.traits))
                        for j,other in enumerate(units) if j!=i)
                rate,res = {"特性參天":(.01,1.5),"特性參天II":(.02,2),"特性參天III":(.035,3)}[name]
                b.ad += n*rate
                b.ap += n*rate
                b.res += n*res
            elif name=="攜手同行" and ctx.emblem in c.traits:
                b.speed += .25
            elif name=="永遠熾亮燃燒" and "IonicSpark" in c.traits:
                b.ad += .05+.01*(ctx.gifts//50)
                b.ap += .05+.01*(ctx.gifts//50)
            elif name=="天寒地凍" and "Pentakill" in c.traits:
                b.hp += 6*ctx.executions
            elif name=="徹夜搖滾" and "Rock" in c.traits:
                b.ad += .10
                b.ap += .10
        if "能力值大補包" in names:
            amount = 8 if "DA_TonsOfStatsII" in ctx.cards else 4
            b.hp += 11*amount
            b.res += amount
            b.ad += amount/100
            b.ap += amount/100
            b.speed += amount/100
            b.mana += amount
    return result


def ramp(names,now,front,physical):
    value = 1.
    if now>=12:
        value += .35*("飛昇" in names)+.20*("不完全飛昇" in names)
    if "巴龍巢穴" in names:
        value += .04*max(0,int(now)-8)
    if "集中火力" in names and physical:
        value += .10+.04*int(now//5)
    if "魂力覺醒" in names:
        value += .015*min(10,int(now))
    if front and "進入衝撞區" in names:
        value += .025*int(now)
    return value


def quick_multiplier(board,catalog,ctx):
    """Cheap estimate only. Use an 8s and a 16s sample for time-dependent damage."""
    if not ctx or not ctx.cards or not board:
        return 1.
    key = (tuple(board),catalog,ctx)
    try:
        hash(key)
    except TypeError:
        return _quick.__wrapped__(*key)
    return _quick(*key)


@lru_cache(maxsize=512)
def _quick(board,catalog,ctx):
    portals = sum("虛空之門" in u.item_names for u in board)
    if not portals and not any(category(uid) in ("combat","hero") for uid in ctx.cards):
        return 1.
    names = ctx.names
    changes = bonuses(board,catalog,ctx)
    from tft_combat import PROFILES,tile
    total = 0
    for i,(u,b) in enumerate(zip(board,changes)):
        info = catalog.get(u.name)
        p = PROFILES.get(info.key) if info else None
        if not p:
            total += 1
            continue
        back = tile(u,i,p["reach"])[1]>=2
        physical = p["role"].startswith("Attack")
        attack = (1+b.amp)*(1+(b.ad if physical else b.ap))
        attack *= 1+.7*b.speed+.5*b.spellcrit+b.crit+.03*b.regen
        attack *= sum(ramp(names,t,not back,physical) for t in (8,16))/2
        defense = (1+b.hp/max(1,p["hp"][u.star-1]))*(1+b.health_pct)*b.start
        defense *= (1+b.res/(100+p["armor"]))*(1+b.vamp)/(1-min(.75,b.reduction))
        total += (attack*defense)**.5
    if portals:
        # Same sustained damage / effective health proxy as combat.strength.
        # The holder's +150 HP is already included in their item stats.
        from tft_combat import strength
        hp, attack = ctx.portal_stats
        army = sum(strength(info.key,u.star,tuple(u.item_names)) for u in board
                   if (info:=catalog.get(u.name)) and info.key in PROFILES)
        if hp > 0 and army > 0:
            spawn = (hp*(1+(ctx.summon_armor+ctx.summon_mr)/200)*(attack/1.5+10))**.5
            return total/len(board) + portals*spawn/army
    return total/len(board)
