"""Read-only five-route playthroughs. Keep each reroll's purchases and next field separate."""
import argparse
from pathlib import Path
import json
import random
import numpy as np
import torch

from eval_route_factors import Measured, cache_power
from eval_five_routes import play
from tft_ppo_env import (Shared, A_REROLL, A_BUY, A_SELL_BENCH, A_LEVEL, A_SWAP,
                         A_SELL_BOARD, action_name, MAX_ACTIONS_PER_ROUND, STAGES)
from tft_think_engine import ThinkEngine, objective_combat_power
from tft_ppo_brain import load_brain
from tft_ppo_continuation import digest
from train_tactical_24576 import record, SCALE


class Audit(Measured):
    def reset(self,*args,**kwargs):
        self.events = []
        self.stores = []
        self.rounds = []
        self.current = None
        self.buying = None
        self.bought = []
        self.swaps = 0
        return super().reset(*args,**kwargs)

    def _refresh(self):
        super()._refresh()
        self.stores.append(dict(stage=STAGES[self.s_idx],lv=self.level,shop=self.shop,
                                gold=self.gold,bench=len(self.bench),buys=[],offered=[]))

    def close_shop(self):
        if self.current is not None:
            self.current["delta"] = round(objective_combat_power(self.board,self.cat)-self.start_power,3)
            self.current["on_field"] = [u.name for u in self.board if any(u is b for b in self.bought)]
            self.current = None
            self.bought = []

    def _add(self,name):
        if self.buying is None:
            return super()._add(name)
        before = self.board+self.bench
        success = super()._add(name)
        if success:
            after = self.board+self.bench
            added = [u for u in after if u.name==name and all(u is not v for v in before)]
            self.bought.extend(added)
            self.current["buys"].append(dict(name=name,cost=self.engine.shop_price(self.cat.get(name)),
                 star=max((u.star for u in added),default=1),merge=len(after)<len(before)+1,
                 core=name in self.engine.five.primary["core"]))
        return success

    def step(self,action):
        if action==A_REROLL:
            self.close_shop()
            c = self.engine.five
            self.start_power = objective_combat_power(self.board,self.cat)
            self.current = dict(stage=STAGES[self.s_idx],lv=self.level,gold=self.gold,hp=self.hp,
                paid=0 if self.free_rolls else 2,bench=len(self.bench),route=c.primary["name"],
                committed=c.committed,swaps=self.swaps,remaining=MAX_ACTIONS_PER_ROUND-self.actions_this_round-1,
                seq=self.rolls_this_round+1,buys=[],levels=0,trace=self.engine.economy_trace[-380:])
            self.events.append(self.current)
        elif action>=A_SWAP:
            self.swaps+=1
        store=self.stores[-1]
        c = self.engine.five
        if action<A_SELL_BOARD and (c.smeech_goal or c.close_to_unlock(self.to_game_state())
                                   or any(n in c.early_holds or n in ("派克","斯米奇") for n in self.shop)):
            store.setdefault("support",[]).append(dict(
                level=self.level,route=c.primary["name"],gold=self.gold,hp=self.hp,
                action=action_name(action),bought=self.shop[action-A_BUY] if A_BUY<=action<A_SELL_BENCH else None,
                planned=sorted(c.early_holds.intersection(self.shop)),
                smeech=c.smeech_count(self.board) if c.smeech_goal else None,
                pyke=c.close_to_unlock(self.to_game_state()),reason=self.engine.memory.last_reason))
        late = self.level>=8 and (c.primary["name"]=="葛汎" or
                                  any(n in ("汎","札克") for n in self.shop))
        trace = late or self.level in (6,7)
        mask = self.mask() if action!=A_REROLL or trace else None
        if trace:
            # A shop may survive a level change. Attribute the choice to the
            # actual level and route, including offers discarded on a reroll.
            sold = self.bench[action-A_SELL_BENCH].name if A_SELL_BENCH<=action<A_SELL_BOARD else None
            store.setdefault("late_core" if late else "midgame",[]).append(dict(
                lv=self.level,stage=STAGES[self.s_idx],gold=self.gold,hp=self.hp,
                route=c.primary["name"],committed=c.committed,action=action_name(action),
                bought=self.shop[action-A_BUY] if A_BUY<=action<A_SELL_BENCH else None,
                sold=sold, legal=[n for i,n in enumerate(self.shop) if n and mask[A_BUY+i]],
                field=[(u.name,u.star) for u in self.board],bench=[(u.name,u.star) for u in self.bench],
                gates=c.unlock_trace, mid_holds=sorted(c.mid_holds),
                mid_entries=dict(c.mid_entries),
                economy=("" if action>=A_SELL_BOARD else
                         self.engine.economy_trace if late else self.engine.economy_trace[-260:])))
        if action!=A_REROLL:
            store["route"]=self.engine.five.primary["name"]
            store["offered"]=sorted(set(store["offered"]) | {n for i,n in enumerate(self.shop)
                                    if n and mask[A_BUY+i]})
            if A_BUY<=action<A_SELL_BENCH:
                store["buys"].append(self.shop[action-A_BUY])
        if self.current is not None:
            if action==A_LEVEL:
                self.current["levels"]+=1
            if A_BUY<=action<A_SELL_BENCH:
                self.buying=action
        result=super().step(action)
        self.buying=None
        if action==A_REROLL and self.current is not None:
            self.current["shop"]=self.shop
        return result

    def _auto_fill(self):
        self.close_shop()
        self.swaps=0
        super()._auto_fill()
        c=self.engine.five
        r=c.primary
        names={u.name for u in self.board}
        target=set(r["lineups"][str(r["target"])])
        current=set(lineup(r,self.level))
        held=names.union(u.name for u in self.bench)
        self.rounds.append(dict(stage=STAGES[self.s_idx],lv=self.level,route=r["name"],
            gear_targets=sorted(c.gear_targets),gear=[(u.name,list(u.item_names)) for u in self.board if u.items],
            level_target=len(current),level_matched=len(names & current),
            benched=sorted((held-names)&current),missing=sorted(current-held),
            unopened=sorted(n for n in current-held if not self.unlocks.allowed(n)),
            power=round(objective_combat_power(self.board,self.cat),3),
            tiers=sorted(self.engine.active_tiers(self.board)),
            committed=c.committed,board=[(u.name,u.star,u.items) for u in self.board],
            carry=r["carry"] in names,tank=r["tank"] in names,core=len(names.intersection(r["core"])),
            core_total=len(r["core"]),matched=len(names & target),target=len(target),
            reached=self.level>=r["target"],ready=c.ready,
            bench=[(u.name,u.star,u.items) for u in self.bench],
            open=sorted(self.unlocks.opened),locked=[n for n in r["core"] if not self.unlocks.allowed(n)],
            core_names=r["core"]))


@torch.inference_mode()
def audit(model,seeds,device,*,legacy_gear=False,formation="adaptive"):
    shared=Shared()
    model.activity_ui=lambda obs:[]
    engine=ThinkEngine(shared.catalog,ppo_brain=model,ppo_shared=shared,autonomous=True,device=device)
    engine.enable_five_routes()
    engine.five.formation_mode=formation
    def begin(env,engine,stage):
        engine.catalog.combat_context=env.cat.combat_context
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        games=[]
        def create(*args,**kw):
            env=Audit(*args,**kw)
            env.engine=engine
            env.use_gear_impact=not legacy_gear
            games.append(env)
            return env
        rank,actions=play(engine,shared,seed,SCALE,on_round=begin,environment=create)
        env=games[0]
        assert rank==env.result["rank"] and len(env.events)==actions["D_REROLL"]
        assert all("delta" in x for x in env.events)
        yield dict(record(env),actions=actions,events=env.events,rounds=env.rounds,trace=env.trace,stores=env.stores,opened=sorted(env.unlocks.opened))


from tft_five_routes import FiveCoach, lineup
from tft_evaluator import GameState, UnitState, Catalog
def route_probes():
    from tft_unlocks import UnlockTracker
    coach=FiveCoach(Catalog.from_source_file())
    report={}
    def reset():
        coach.reset()
        coach.tracker=UnlockTracker(coach.catalog)
    def board(r):
        return GameState(r['target'],50,board=tuple(UnitState(n,2) for n in r["lineups"][str(r["target"])]),
                         stage="4-2",hp=70)
    for r in coach.routes:
        name=r["name"]
        reset()
        coach.rank(board(r),())
        correct=coach.primary["name"]==name
        tank=r["tank"]
        field=board(r)
        coach.rank(GameState(field.level,50,board=tuple(u for u in field.board if u.name!=tank),stage="4-2",hp=70),())
        need=coach.need(tank)
        transitions=[]
        for lv,phase in r["levels"].items():
            for example in phase["examples"]:
                reset()
                units=tuple(UnitState(n,int(star)) for n,star in example["units"])
                coach.rank(GameState(int(lv),25,board=units,stage="2-3",hp=85),())
                transitions.append(coach.primary["name"]==name)
        pivots=[]
        for source in coach.routes:
            if source==r:
                continue
            reset()
            opening=source["levels"]["3"]["examples"][0]["units"]
            coach.rank(GameState(3,10,board=tuple(UnitState(n,int(s)) for n,s in opening),stage="2-1",hp=100),())
            initial=coach.primary["name"]
            coach.rank(board(r),())
            if initial!=name:
                pivots.append(coach.primary["name"]==name)
        report[name]=dict(final=correct,missing_tank=need,transition=[sum(transitions),len(transitions)],
                          switch=[sum(pivots),len(pivots)])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("start",type=int)
    p.add_argument("count",type=int)
    p.add_argument("shard",type=int)
    p.add_argument("shards",type=int)
    p.add_argument("--formation",choices=("adaptive","full","gear"),default="adaptive")
    p.add_argument("--legacy-gear",action="store_true",
                   help="Isolate route changes using the original equipment ranker")
    args=p.parse_args()
    torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    cache_power()
    model=load_brain(args.model,device="cpu").eval().to(device)
    assert model.total_neurons==24576
    sig=digest(args.model)
    with args.out.open("x",encoding="utf8") as out:
        for r in audit(model,range(args.start,args.start+args.count)[args.shard::args.shards],device,legacy_gear=args.legacy_gear,formation=args.formation):
            out.write(json.dumps(dict(r,sha256=sig,legacy_gear=args.legacy_gear,formation=args.formation),ensure_ascii=False)+"\n")
            out.flush()
            print(r["seed"],r["rank"],len(r["events"]),flush=True)
