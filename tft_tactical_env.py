"""Opt-in offline S19 environment. No live client, clicks or policy writes."""
from collections import Counter
from copy import copy
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

from tft_ppo_env import TFTEnv, STAGES, UnitState, objective_combat_power
from tft_board import COMPONENT_ITEMS, KEY_TO_COMPONENT, gear_holders
from tft_combat import ITEMS, PROFILES
from tft_equipment_learning import EquipmentPolicy, STATE, N_FEATURES
from tft_position_learning import load_positions
from tft_augment_policy import CARDS, passive_estimate
from tft_augment_events import ITEM_GRANTS, FOLLOWUP
from tft_evaluator import unit_base_power

PICKS = ("2-1", "3-2", "4-2")
APPRENTICES = ("射手弟子", "鬥士弟子", "法師弟子", "坦克弟子")
PART = {name: i for i, name in COMPONENT_ITEMS.items()}
GLOVES = "竊賊手套"


@lru_cache(maxsize=1)
def resources():
    policy = EquipmentPolicy(STATE, inference_only=True)
    data = json.loads(Path(__file__).with_name("choko_s19_source.json").read_bytes())
    names = {k: n for n, k in ITEMS.items()}
    recipes = {}
    for row in data["gamedata"]["items"]:
        if row["key"] in names:
            pair = tuple(sorted(COMPONENT_ITEMS[KEY_TO_COMPONENT[k]] for k in row["recipe"]))
            recipes[pair] = names[row["key"]]
    if len(recipes) != 36 or set(names) != set(policy.items):
        raise ValueError("S19 recipe / teacher mismatch")
    return policy, recipes, load_positions()


def offers(seed):
    """Controlled exercises, not estimates of the live offer distribution.

    Separate the item exercise from the learned ranker's vocabulary. No card
    family repeats, and rerolls or shop purchases cannot change future offers.
    """
    rng = Random(seed ^ 0x519A)
    family = {}
    for name in CARDS:
        family.setdefault(name.rstrip("+I"), []).append(name)
    gear_round = rng.randrange(4)
    menu = {}
    for i, stage in enumerate(PICKS):
        if i == gear_round:
            menu[stage] = tuple(rng.sample(APPRENTICES, 3))
            continue
        keys = rng.sample(list(family), 3)
        choices = []
        for key in keys:
            group = family.pop(key)
            choices.append(group[min(i,1)] if key=="貪財" else rng.choice(group))
        menu[stage] = tuple(choices)
    return menu


def layout(board, cat):
    """Fit a collision-free formation. Compare rows when front count matters."""
    if not board:
        return ()
    model = resources()[2]
    def priority(i):
        u = board[i]
        info = cat.get(u.name)
        p = model.get(info.key, float(info.attack_range >= 3))
        hp = PROFILES[info.key]["hp"][u.star-1]
        return (p >= .5, p, -hp, -u.items, i)
    order = sorted(range(len(board)), key=priority)
    count = sum(not priority(i)[0] for i in order)
    def arrange(n, first):
        placed = list(board)
        columns = ((3,2,4,1,5,0,6), (3,2,4,1,5,0,6),
                   (0,6,2,4,1,5,3), (0,6,2,4,1,5,3))
        occupied = Counter()
        for j,i in enumerate(order):
            y = (0 if j < first else 1) if j < n else (3 if j-n < 7 else 2)
            cell = columns[y][occupied[y]], y
            occupied[y] += 1
            if board[i].slot_key != cell:
                placed[i] = replace(board[i],slot_key=cell)
        return tuple(placed)
    candidates = [arrange(count,min(7,count))]
    names = cat.combat_context.names
    if "雙生守衛" in names and len(board)>=2:
        candidates.append(arrange(max(2,min(9,count)),2))
    if names.intersection(("拳擊訓練","堅守前線")):
        for n in (count-1,count+1):
            if 0 <= n <= len(board):
                candidates.append(arrange(n,min(7,n)))
    return max(candidates,key=lambda b: objective_combat_power(b,cat)) if len(candidates)>1 else candidates[0]


def gear_plan(board, inventory, cat, coach=None):
    """Rank all craftable pairs and returned items across all legal holders."""
    policy, recipes, _ = resources()
    parts = [p for p in inventory if p in PART]
    options = [(recipes[pair],pair) for pair in sorted(set(combinations(sorted(parts),2)))]
    options += [(g,(g,)) for g in dict.fromkeys(inventory) if g in ITEMS]
    if not options or not board:
        return None
    counts = np.bincount([PART[p] for p in parts], minlength=9)[1:9]
    known, fallback = [], []
    available = [i for i,u in enumerate(board) if u.items < 3 and not u.component and cat.get(u.name)]
    holders = {name: gear_holders(name, available, lambda i: cat.get(board[i].name).attack_range,
                                  lambda i: board[i].item_names, lambda i: board[i].items,
                                  route=getattr(coach,"primary",None), identity=lambda i: board[i].name,
                                  frontline=lambda i: bool(set(getattr(cat.get(board[i].name), "traits", ())) &
                                                           {"Juggernaut", "Bodyguard", "Frontman", "Bruiser", "Guardian", "Bastion"}))
               for name,_ in options}
    for i in available:
        u = board[i]
        info = cat.get(u.name)
        row = policy.defaults.get(info.key)
        f = np.zeros(N_FEATURES)
        f[:8] = counts/max(1,len(parts))
        f[8] = u.items/3
        for name in u.item_names:
            f[9+policy.items[ITEMS[name]]] += 1/3
        for name,cost in options:
            if i not in holders[name]:
                continue
            v = replace(u,item_names=(*u.item_names,name),items=3 if name==GLOVES else u.items+1,
                        gear_source="simulated")
            gain = unit_base_power(v,cat)-unit_base_power(u,cat)
            plan = (i,v,cost,gain)
            if row is not None:
                known.append((row,policy.items[ITEMS[name]],f,plan))
            else:
                fallback.append(plan)
    if not known:
        return max(fallback,key=lambda p:p[-1],default=None)
    rows,items,features,plans = zip(*known)
    scores = policy.scores(np.array(rows),np.array(items),np.stack(features))
    if coach and coach.gear_impact and coach.primary:
        # Avoid committing rare gear to a low-impact temporary holder. The
        # equipment policy decides between comparably useful alternatives.
        from tft_equipment_learning import competitive_gear
        keep=competitive_gear(coach,[(p[1].name,p[-1]) for p in plans],
                              [p[1].item_names[-1] for p in plans])
        return max(((scores[i],plans[i]) for i in keep),key=lambda pair:(pair[0],pair[1][-1]))[1]
    return max(zip(scores,plans),key=lambda pair:(pair[0],pair[1][-1]))[1]


class TacticalEnv(TFTEnv):
    use_gear_impact = True

    def __init__(self, shared, seed=0, **kwargs):
        kwargs.update(combat_v2=True,simulate_unlock_events=True)
        self.totals = Counter()
        super().__init__(copy(shared),seed,**kwargs)

    def reset(self, seed=None, **kwargs):
        if seed is None:
            seed = self._event_seed + 1
        self.S.catalog = self.cat
        self.cat.tactical_obs = True
        self.menu = offers(seed)
        self.picks = {}
        self.drops = []
        self.parts_rng = Random(seed ^ 0xC0DE)
        self.gift_rng = Random(seed ^ 0xBEEF)
        self.stats = Counter()
        obs = super().reset(seed,**kwargs)
        self.event_sim.use_layout = True
        return obs

    def _equipment_drop(self, core):
        # One spare part enables a real choice without granting extra completed items.
        parts = tuple(self.parts_rng.choices(tuple(PART), k=2+int(not self.drops)))
        self.drops.append(parts)
        self.augment_inventory.extend(parts)

    def _add(self, name):
        before = self.board+self.bench
        if not super()._add(name):
            return False
        if len(self.board+self.bench) < len(before)+1:
            # Preserve overflow on a star merge, including the exclusive three-slot item.
            lost = Counter(g for u in before for g in u.item_names)
            lost.update(u.component for u in before if u.component)
            def normalize(u):
                names = u.item_names
                if GLOVES in names:
                    names = (GLOVES,) if names[0]==GLOVES else tuple(g for g in names if g!=GLOVES)
                lost.subtract(names)
                part=u.component if len(names)<3 and GLOVES not in names else None
                if part:
                    lost.subtract([part])
                return replace(u,item_names=names,component=part,
                               items=3 if GLOVES in names else len(names)+int(bool(part)))
            self.board = tuple(map(normalize,self.board))
            self.bench = tuple(map(normalize,self.bench))
            self.augment_inventory.extend(lost.elements())
        return True

    def _pick(self, stage):
        cards = self.menu[stage]
        if cards[0] in APPRENTICES:
            # Preview both components, but only issue the second after three PvPs.
            def value(c):
                inv = self.augment_inventory + [*ITEM_GRANTS[c],FOLLOWUP[c][1]]
                plan = gear_plan(self.board,inv,self.cat)
                return plan[-1] if plan else 0.
            pick = max(cards,key=value)
        else:
            reference = self.S.base_curve[min(self.s_idx,len(self.S.base_curve)-1)]
            pick = passive_estimate(self.to_game_state(),self.cat,cards,stage,self.hp,
                                    self.gold,reference*self.opponent_scale)
            if pick is None:
                # An empty field can occur in autonomous rollouts.
                if self.board:
                    raise ValueError("Invalid S19 choice")
                self.stats["empty_board"] += 1
                pick = cards[0]
        if pick not in cards or not self.acquire_augment(pick):
            raise ValueError("Invalid or duplicate augment")
        if pick=="思緒雜亂":
            for _ in range(4):
                name = self.gift_rng.choice(self.one_costs).name
                if not self._add(name):
                    self.pending_units.append(UnitState(name))
        self.picks[stage] = pick
        self.stats["picks"] += 1
        self.stats["pick_"+pick] += 1

    def _begin_next_stage(self):
        super()._begin_next_stage()
        self.cat.combat_context = replace(self.cat.combat_context,level=self.level,hp=self.hp)
        stage = STAGES[self.s_idx]
        if stage in self.menu:
            self._pick(stage)

    def _auto_fill(self):
        super()._auto_fill()
        if self.pending_units:
            self.pending_units = [u for u in self.pending_units if not self._add(u.name)]
            super()._auto_fill()
        self.cat.combat_context = replace(self.cat.combat_context,level=self.level,hp=self.hp)
        self.bench = tuple(replace(u,slot_key=None) if u.slot_key is not None else u for u in self.bench)
        self.board = layout(self.board,self.cat)
        coach=getattr(getattr(self,"engine",None),"five",None)
        missing=coach.missing if coach and coach.learning else ()
        if "亞歷斯塔" in missing and self.level>=7 and "鎖子甲" in self.augment_inventory:
            from tft_unlock_events import VEST_ROLES
            if not any(u.component=="鎖子甲" for u in self.board+self.bench):
                for i,u in enumerate(self.board):
                    if self.cat.get(u.name).key in VEST_ROLES and u.items<3:
                        if self.equip_augment_reward(i,"鎖子甲"):
                            break
        if "Alistar" in self.unlocks.opened:
            # Complete a held component on its original holder. Never transfer
            # components or give out gear when the inventory lacks its pair.
            for i,u in enumerate(self.board):
                if u.component=="鎖子甲":
                    for part in self.augment_inventory:
                        if part not in PART:
                            continue
                        item=resources()[1][tuple(sorted([u.component,part]))]
                        if not gear_holders(item,[i],lambda _: self.cat.get(u.name).attack_range,
                                            lambda _: u.item_names,lambda _: u.items):
                            continue
                        self.augment_inventory.remove(part)
                        v=replace(u,component=None,item_names=(*u.item_names,item))
                        self.board=self.board[:i]+(v,)+self.board[i+1:]
                        self.stats["crafts"]+=1
                        break
        if "虛空之門" in self.augment_inventory:
            front = [i for i,u in enumerate(self.board) if u.items < 3 and not u.component
                     and self.cat.get(u.name).attack_range < 3 and "虛空之門" not in u.item_names]
            if front and self.equip_augment_reward(min(front,key=lambda i:self.board[i].items),"虛空之門"):
                self.stats["reequips"] += 1
        while self.augment_inventory:
            plan = gear_plan(self.board,self.augment_inventory,self.cat,
                             coach if self.use_gear_impact else None)
            if not plan:
                break
            i,v,cost,_ = plan
            for g in cost:
                self.augment_inventory.remove(g)
            self.board = self.board[:i]+(v,)+self.board[i+1:]
            self.stats["crafts" if len(cost)==2 else "reequips"] += 1
        if self.cat.combat_context.cards:
            self.board = layout(self.board,self.cat)
        if ("弗拉迪米爾" in missing and self.level>=8 and self.board
                and not coach.panic and not self.is_carousel):
            # Try one combat with a single frontliner. Resolve via actual cells.
            units=sorted(range(len(self.board)),key=lambda i:self.board[i].slot_key[1])
            new=list(self.board)
            for j,i in enumerate(units):
                pos=(3,0) if j==0 else ((j-1)%7,2+(j-1)//7)
                new[i]=replace(self.board[i],slot_key=pos)
            if objective_combat_power(new,self.cat)>=.90*objective_combat_power(self.board,self.cat):
                self.board=tuple(new)
        self.stats["layouts"] += 1

    def _finish(self,rank,hp_bonus):
        reward = super()._finish(rank,hp_bonus)
        self.stats["games"] += 1
        self.stats["top4"] += int(rank<=4)
        self.totals.update(self.stats)
        return reward
