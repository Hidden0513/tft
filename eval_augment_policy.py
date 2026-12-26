"""Closed-loop trials. Each arm sees a paired seed and one offer per game."""
from collections import Counter,defaultdict
import json
import random

import tft_runtime
import numpy as np
import torch
from collect_augment_states import snapshot,OUT
from train_augment_policy import OFFERS
from tft_augment_policy import (Position, decide, defer_purchase, CLEAR,FULL,TWIN,HOLD,BOX,
                                ADAPT, IMMEDIATE, CASH)
from tft_ppo_env import (TFTEnv, Shared, A_BUY, A_END, A_SELL_BENCH, MAX_BENCH,
                         MAX_LEVEL, MAX_ACTIONS_PER_ROUND)
from tft_ppo_brain import load_brain
from tft_augment_learning import ROOT, project


class Game(TFTEnv):
    def __init__(self, shared, seed, offer, stage, adapt, dynamic=True):
        self.game_seed = seed
        self.offer, self.when = offer,stage
        self.adapt, self.dynamic = adapt,dynamic
        self.gifts = random.Random(seed+331)
        self.card = None
        self.stats = Counter()
        self.log = []
        self.pending = None
        super().__init__(shared,seed=seed,opponent_scale_range=(1.1,1.4))

    def position(self):
        return Position(snapshot(self,self.game_seed),self.cat)

    def credit(self,amount):
        if amount and self.level<MAX_LEVEL:
            self.stats["xp"] += amount
            self.xp += amount
            self._level_up()

    def acquire(self):
        if self.dynamic:
            choice = decide(self.position(), self.offer)
            if choice is None:
                raise ValueError(self.offer)
            self.card = choice.card
        else:
            self.card = self.offer[0]
        self.credit(IMMEDIATE.get(self.card,0))
        self.gold += CASH.get(self.card,0)
        if self.card == FULL:
            for _ in range(4):
                if self._add(self.gifts.choice(self.one_costs).name):
                    self.stats["free_units"] += 1

    def _begin_next_stage(self):
        # A successful transition means we survived. Pay XP exactly once.
        c = self.card
        if c in (CLEAR,FULL,"耐心學習") and not (self.is_pve or self.is_carousel) and self.level<MAX_LEVEL:
            e = dict(event="combat_end",won=self.streak>0,bench_count=len(self.bench),
                     bench_capacity=MAX_BENCH)
            xp = project(c,[e]).get("xp",0)
            self.stats["chances"] += 1
            self.stats["hits"] += int(xp>0)
            self.credit(xp)
        old = self.gold
        super()._begin_next_stage()
        if c == "私房錢":
            self.gold -= min(5,old//10)
            if not (self.is_carousel or self.is_pve):
                self.gold += 3
        elif c == "避險基金":
            self.gold += min(10,old//10)-min(5,old//10)
        elif c in ("貪財","貪財+") and self.minor==1:
            self.gold += 7
        if (self.major,self.minor)==self.when and c is None:
            self.acquire()

    def reconsider(self,a):
        if not self.adapt or self.card!=CLEAR or self.is_carousel or self.is_pve or self.bench:
            return a
        if not A_BUY<=a<A_SELL_BENCH:
            return a
        pos = self.position()
        if defer_purchase(pos,a-A_BUY):
            # This alternative is specifically evaluated as END without buying.
            # Do not re-sample a chain of purchases or paid refreshes.
            self.stats["deferred_proposals"] += 1
            return A_END
        return a

    def finish_planning(self):
        if not self.adapt or self.card not in ADAPT or self.is_carousel or self.is_pve:
            return
        plan = decide(self.position(),[self.card],held=True)
        if not plan or not plan.changed:
            return
        before = len(self.bench)
        for a in plan.actions:
            if not self.mask()[a] or self.actions_this_round+1>=MAX_ACTIONS_PER_ROUND:
                raise AssertionError((self.card,a,self.mask()))
            self.step(a)
            self.stats["buy" if a<A_SELL_BENCH else "sell"] += 1
        self.stats["moves"] += plan.moved
        self.pending = plan
        self.log.append(dict(stage=f"{self.major}-{self.minor}",bench=[before,len(self.bench)],
                             actions=plan.actions,front=plan.front,cost=plan.cost))

    def _end_round(self):
        scale = self.opponent_scale
        plan,self.pending = self.pending,None
        if self.card and not (self.is_pve or self.is_carousel):
            pos = self.position()
            if plan is None or not plan.moved:
                plan = next(pos.choices(self.card,True))
            if self.card == TWIN:
                self.stats["chances"] += 1
                self.stats["hits"] += int(len(plan.front)==2)
            # Front and back rows are virtual. Adjust only the relative battle
            # strength. No map clicks or synthetic in-game coordinates.
            off,defense,exposure,cost = pos.impact(plan)
            self.opponent_scale /= max(.4,1+.55*off+.45*defense-.4*exposure-cost)
        try:
            return super()._end_round()
        finally:
            self.opponent_scale = scale


@torch.inference_mode()
def run(n=24,seed_start=55000):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_brain(ROOT/"ppo_best.pt",device)
    shared = Shared()
    games = []
    for i in range(n):
        seed = seed_start+i
        for adapt in (False,True):
            for card in (CLEAR,FULL,TWIN):
                games.append(Game(shared,seed,(card,),(2,1),adapt))
            # Rotate both stage and offer. Control takes a uniformly shuffled first slot.
            for j,stage in enumerate(((2,1),(3,2),(4,2))):
                offer = list(OFFERS[(3*i+j)%len(OFFERS)])
                random.Random(100*i+j).shuffle(offer)
                games.append(Game(shared,seed,offer,stage,adapt,adapt))
                if not adapt:
                    games.append(Game(shared,seed,offer,stage,False,True))
    active = games[:]
    while active:
        obs = torch.as_tensor(np.stack([e.obs() for e in active]),device=device)
        masks = torch.as_tensor(np.stack([e.mask() for e in active]),device=device)
        scores = model(obs,masks)[0].cpu().numpy()
        for e,row in zip(active,scores):
            action = e.reconsider(int(row.argmax()))
            if action==A_END:
                e.finish_planning()
            e.step(action)
        active = [e for e in active if not e.done]
    rows,summary = [],defaultdict(list)
    for g in games:
        r = dict(seed=g.game_seed, stage=g.when,offer=g.offer,choice=g.card,adapt=g.adapt,dynamic=g.dynamic,
                 rank=g.result["rank"],hp=g.hp, stats=dict(g.stats),changes=g.log)
        rows.append(r)
        if g.card:
            label = (g.card if len(g.offer)==1 else "mixed")+("+" if g.adapt else "-")
            if len(g.offer)>1 and g.dynamic and not g.adapt:
                label = "selection_only"
            summary[label].append(r)
    result = {}
    for k,group in summary.items():
        stats = sum((Counter(r["stats"]) for r in group),Counter())
        result[k] = dict(n=len(group),avg_rank=round(float(np.mean([r["rank"] for r in group])),3),
                         top4=sum(int(r["rank"]<=4) for r in group),**stats)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"games.json").write_text(json.dumps(dict(results=result,rows=rows),ensure_ascii=False,indent=2),
                                  encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":
    run()
