"""Augment and follow-up plan ranking, with read-only live estimates."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from tft_augment_learning import ROOT, key, identify, read_card
from tft_ppo_env import (A_BUY, A_SELL_BENCH, MAX_ACTIONS_PER_ROUND, MAX_BENCH,
                         MAX_LEVEL, MAX_SELLS_PER_ROUND, UnitState, unit_slots,
                         objective_combat_power)

MODEL = ROOT / "augment_policy_s19.npz"
CLEAR, FULL, TWIN, BOX, HOLD = "思緒清晰", "思緒雜亂", "雙生守衛", "拳擊訓練", "堅守前線"
IMMEDIATE = {"銀湯匙": 10, "下載知識": 20, "下載知識II": 30}
VERTICAL = {"特性參天": (1,1.5), "特性參天II": (2,2), "特性參天III": (3.5,3)}
ARMOR = {"臨時戰甲":30, "臨時戰甲II":55}
GLASS = {"玻璃大砲":16, "玻璃大砲II":25}
CASH = {"貪財":7,"貪財+":13,"私房錢":3,"避險基金":22}
CARDS = (*CASH,CLEAR,FULL,"耐心學習",*IMMEDIATE,TWIN,BOX,HOLD,*VERTICAL,*ARMOR,*GLASS)
ADAPT = (CLEAR,FULL,TWIN,BOX,HOLD)
FEATURES = ("hp","stage","gold","streak","level","xp_left","power_ratio","size","bench",
            "front","back","shared","naked","core","pairs","carry","held",
            "now_xp","recurring","empty","full","occupancy","fired","free_units",
            "offense","defense","exposure","move_cost","sold","sale_value",
            "purchased","spent","interest_lost","core_bought","room_xp","cash","per_stage","no_interest","high_cap","reserve_value","prebuy")


@lru_cache(None)
def canonical(title):
    row = identify(title)
    if row is None:
        return None
    card = next((c for c in CARDS if key(c) == key(row["name"])), None)
    if card:
        info = read_card(card)
        if set(info["verified"]) == set(info["predicted"]):
            return card
    return None


@dataclass(frozen=True)
class Plan:
    card: str
    actions: tuple = ()
    front: tuple = ()
    moved: int = 0
    cost: int = 0
    core_bought: int = 0
    reserve: float = 0.
    prebuy: bool = False

    @property
    def changed(self):
        return bool(self.actions or self.moved)


class Position:
    """Only current visible information. No final rank, future PvP result or future shop."""
    def __init__(self, row, cat):
        self.r = row
        self.cat = cat
        self.valid = False
        if any(row.get(k) is None for k in ("board","bench","shop","core","bought",
                                              "sells","streak","actions")):
            return
        board = [u if isinstance(u,UnitState) else UnitState(*u) for u in row["board"]]
        bench = [u if isinstance(u,UnitState) else UnitState(*u) for u in row["bench"]]
        self.valid = bool(board) and all(row.get(k) is not None for k in
            ("hp","gold","level","stage","xp","opponent")) and all(
            u.name and cat.get(u.name) for u in board+bench)
        if not self.valid:
            return
        # Mirror TFTEnv._auto_fill, retaining the indices for legal sales before END.
        room = row["level"] - sum(unit_slots(u,cat) for u in board)
        ordered = sorted(range(len(bench)),key=lambda i:(bench[i].star,cat.get(bench[i].name).cost),
                         reverse=True)
        moved = set()
        for i in ordered:
            slots = unit_slots(bench[i],cat)
            if room >= slots:
                board.append(bench[i])
                moved.add(i)
                room -= slots
        self.room = room
        self.board = board
        self.bench = [(i,u) for i,u in enumerate(bench) if i not in moved]
        self.names = Counter(u.name for u in board) + Counter(u.name for _,u in self.bench)
        self.core = set(row["core"])
        self.n = len(board)
        self.power = objective_combat_power(board,cat)
        self.ranges = [cat.get(u.name).attack_range for u in board]
        # Front row is a separate offline approximation, not inferred screen coordinates.
        self.order = sorted(range(self.n), key=lambda i: (self.ranges[i],
            not bool(set(cat.get(board[i].name).traits) & {"Bodyguard","Juggernaut","Frontman"}),
            -board[i].star, -board[i].items))
        self.default = min(7, sum(d == 1 for d in self.ranges))
        self.rear = [i for i,d in enumerate(self.ranges) if d >= 3]
        traits = [set(cat.get(u.name).traits) for u in board]
        self.shared = sum(bool(a & b) for a in traits for b in traits)/self.n - 1
        self.naked = sum(u.items == 0 for u in board)/self.n
        self.carry = sum(1+board[i].items for i in self.rear)/sum(1+u.items for u in board)
        self.pairs = sum(n >= 2 for n in self.names.values())
        self.front = tuple(self.order[:self.default])
        self.budget = MAX_ACTIONS_PER_ROUND - row["actions"] - 1
        self.remaining = max(0,sum(cat.xp_needed(i) for i in range(row["level"], MAX_LEVEL))-row["xp"])
        self.marginal = (cat.xp_needed(row["level"])-row["xp"]) if row["level"]<MAX_LEVEL else 0

    def choices(self, card, held):
        """Enumerate feasible alternatives. The learned ranker may always do nothing."""
        yield Plan(card, front=self.front)
        r = self.r
        if card in (TWIN,BOX,HOLD):
            for n in range(max(1,self.default-2),min(7,self.n,self.default+2)+1):
                if n != self.default:
                    yield Plan(card, front=tuple(self.order[:n]),moved=abs(n-self.default))
        if self.remaining <= 0:
            return
        if card == CLEAR and 0 < len(self.bench) <= min(self.budget, MAX_SELLS_PER_ROUND-r["sells"]):
            protected = self.core | set(r["bought"])
            if any(u.name in protected or u.star>1 or u.items or self.names[u.name]>1
                   for _,u in self.bench):
                return
            moves = tuple(A_SELL_BENCH+i for i,u in reversed(self.bench))
            yield Plan(card, moves, self.front, cost=-sum(self.cat.get(u.name).cost for _,u in self.bench))
        if card == FULL and held and self.room == 0:
            need = MAX_BENCH-len(self.bench)
            # Purchases happen before auto-fill, so future bench vacancies
            # cannot be spent now. Merging would also defeat this plan.
            if not 0 < need <= min(self.budget,3,MAX_BENCH-len(r["bench"])):
                return
            shop = [(i,s) for i,s in enumerate(r["shop"]) if s and self.cat.get(s)]
            for pick in combinations(shop, need):
                # Don't rely on a purchase that merges a pair and frees a bench slot.
                names = Counter(s for i,s in pick)
                if any(self.names[s]+count>=3 for s,count in names.items()):
                    continue
                cost = sum(self.cat.get(s).cost for _,s in pick)
                if cost <= r["gold"]:
                    yield Plan(card,tuple(A_BUY+i for i,s in pick),self.front,cost=cost,
                               core_bought=sum(s in self.core for i,s in pick))

    def before_buy(self,slot):
        """Compare keeping a proposed reserve purchase to deferring this slot.
        Never interfere with a merge, filling a field vacancy or an unknown unit.
        """
        if self.r["bench"] or self.room or not self.remaining or not 0 <= slot < len(self.r["shop"]):
            return ()
        name = self.r["shop"][slot]
        info = self.cat.get(name) if name else None
        if not info or self.names[name] or name in self.core or self.r["gold"]<info.cost:
            return ()
        related = sum(bool(set(self.cat.get(u.name).traits)&set(info.traits)) for u in self.board)
        reserve = .65*related + .62*info.cost
        return (Plan(CLEAR,(A_BUY+slot,),self.front,cost=info.cost,prebuy=True),
                Plan(CLEAR,front=self.front,reserve=reserve,prebuy=True))

    def impact(self, p):
        """Combat stat deltas and positioning costs. Fractions are proxy units."""
        c, n = p.card, len(p.front)
        off = defense = exposure = 0.
        if c == TWIN and n == 2:
            defense = 2/self.n * (100/1050 + 35/140)
        elif c == BOX:
            defense = n*30/1050
        elif c == HOLD:
            off = .11*n*self.carry
        elif c in VERTICAL:
            ad, armor = VERTICAL[c]
            off, defense = self.shared*ad/100, self.shared*armor/140
        elif c in ARMOR:
            defense = self.naked*ARMOR[c]/140
        elif c in GLASS:
            off, exposure = self.carry*GLASS[c]/100, len(self.rear)/self.n*.2
        penalty = 0.
        for i in set(self.front)^set(p.front):
            if i in p.front:
                penalty += (.032 if self.ranges[i] < 3 else .16)*(1+self.board[i].items*.6)
                if i in self.rear and c == HOLD:
                    off -= .11*n*(1+self.board[i].items)/sum(1+u.items for u in self.board)
            else:
                penalty += .009
        return max(0.,off), defense, exposure, penalty

    def features(self,p,held):
        r,c = self.r,p.card
        bought = len(p.actions) if p.cost>0 else 0
        sold = len(p.actions) if p.cost<0 else 0
        space = len(self.bench) + bought - sold
        gifts = min(4, MAX_BENCH-space) if c==FULL and not held else 0
        space += gifts
        hit = (c==CLEAR and space==0) or (c==FULL and space==MAX_BENCH)
        lost = min(5,r["gold"]//10)-min(5,(r["gold"]-p.cost)//10)
        return [r["hp"]/100,int(r["stage"][0])/7,r["gold"]/60,np.clip(r["streak"],-5,5)/5,
                r["level"]/10,self.marginal/68,min(2,self.power/max(1,r["opponent"])),self.n/10,
                len(self.bench)/9,len(p.front)/7,len(self.rear)/self.n,self.shared/5,self.naked,
                sum(u.name in self.core for u in self.board)/self.n,self.pairs/5,self.carry,int(held),
                0 if held else IMMEDIATE.get(c,0)/30,int(c=="耐心學習"),int(c==CLEAR),int(c==FULL),
                space/9,int(hit),gifts/4,*self.impact(p),sold/3,max(0,-p.cost)/10,bought/3,
                max(0,p.cost)/10,lost/2,p.core_bought/3,min(1,self.remaining/60),
                0 if held else CASH.get(c,0)/22,int(c in ("貪財","貪財+")),
                int(c=="私房錢"),int(c=="避險基金"),p.reserve/8,int(p.prebuy)]


@lru_cache(maxsize=1)
def load_policy():
    with np.load(MODEL, allow_pickle=False) as ck:
        if ck["features"].tolist() != list(FEATURES):
            raise ValueError("模型特徵不符")
        return tuple(ck[k] for k in ("mean","scale","w1","b1","w2","b2","w3","b3"))


def predict(x, weights=None):
    mean,scale,w1,b1,w2,b2,w3,b3 = weights if weights is not None else load_policy()
    h = (np.asarray(x,dtype=np.float32)-mean)/scale
    h = np.maximum(h@w1+b1,0)
    return (np.maximum(h@w2+b2,0)@w3+b3).ravel()


def decide(pos, titles, *, held=False):
    """Choose one card, or evaluate new actions after observing the actual board."""
    if not pos.valid or not titles or (held and len(titles)!=1):
        return None
    cards = [canonical(t) for t in titles]
    if None in cards:
        return None
    plans = [p for card in cards for p in pos.choices(card,held)]
    values = predict([pos.features(p,held) for p in plans])
    return plans[int(np.argmax(values))]

def passive_estimate(state, cat, titles, stage, hp, gold, opponent):
    """Rank verified titles without assuming any follow-up purchases, sales or moves.

    OCR provides approximate stars/items. Never send this estimate as input.
    """
    cards = [canonical(t) for t in titles]
    if not cards or None in cards or not state.board:
        return None
    # Keep confirmed gear, position and provenance through the passive model.
    pos = Position(dict(board=state.board, bench=state.bench, shop=[],
                        core=state.core_targets, bought=[], sells=0, actions=0,
                        streak=state.streak, stage=stage, hp=hp, gold=gold, level=state.level,
                        xp=state.xp, opponent=opponent), cat)
    if not pos.valid:
        return None
    values = predict([pos.features(Plan(c, front=pos.front), False) for c in cards])
    return cards[int(np.argmax(values))] if np.isfinite(values).all() else None


def defer_purchase(pos,slot):
    if not pos.valid:
        return False
    plans = pos.before_buy(slot)
    if not plans:
        return False
    buy,skip = predict([pos.features(p,True) for p in plans])
    return bool(skip > buy)
