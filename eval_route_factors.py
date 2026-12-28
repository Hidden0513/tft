"""Matched offline route diagnostics. Use only with a disposable evaluation process."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import tft_think_engine as think
from tft_ppo_brain import load_brain
from tft_ppo_continuation import digest
from tft_ppo_env import (Shared,A_END,A_REROLL,A_LEVEL,A_BUY,A_SELL_BENCH,A_SELL_BOARD,
                         A_DEPLOY,A_RETURN,A_SWAP,action_name)
from tft_tactical_env import TacticalEnv
from train_tactical_24576 import FIVE, SCALE, record
from eval_five_routes import play

# Bits: roster preference, economic overrides, route swap preference.
# Keep the latent ranking for the other two consumers even when roster choice is neutral.
def configure(engine, flags):
    select, budget, swaps = (c=="1" for c in flags)
    coach = engine.five
    if not select:
        engine.unit_route_weight = lambda name:(0.,False)
        engine.dynamic_target_sets = lambda:(frozenset(),frozenset())
        engine.route_purchases = False
    if not budget:
        coach.budget = lambda state,base:base
        coach.xp_allowed = lambda state,remaining:True
        coach.can_roll = lambda state,reserve,used:True
        coach.roll_value = lambda state,gain,upgrade,*unused:gain
    if not swaps:
        def neutral(incoming,outgoing,gain,duplicate):
            return gain+(.75 if duplicate else 0.) if engine.swap_worthwhile(gain,duplicate) else None
        coach.swap_score = neutral


def cache_power():
    original = think.objective_combat_power
    @lru_cache(maxsize=16384)
    def cached(board,cat,context):
        return original(board,cat)
    def power(board,cat):
        return cached(tuple(board),cat,cat.combat_context)
    think.objective_combat_power = power


class Measured(TacticalEnv):
    def reset(self,*args,**kwargs):
        self.trace = {}
        return super().reset(*args,**kwargs)

    def _auto_fill(self):
        super()._auto_fill()
        self.trace[self.to_game_state().stage] = dict(hp=self.hp,gold=self.gold,lv=self.level,
            bench=len(self.bench),board=len(self.board),stars=sum(u.star-1 for u in self.board),
            power=round(think.objective_combat_power(self.board,self.cat),2),
            gear=sum(len(u.item_names) for u in self.board),rolls=self.rolls_this_round)


@torch.inference_mode()
def run(model,shared,device,flags,seeds,engine_class=think.ThinkEngine,revision='current'):
    model.activity_ui = lambda obs:[]
    kwargs = {} if revision=="current" else dict(align_ppo_power=revision in ("encoding","both"),
                                                 require_route_evidence=revision in ("roster","both"))
    engine = engine_class(shared.catalog,ppo_brain=model,ppo_shared=shared,autonomous=True,device=device,**kwargs)
    engine.enable_five_routes()
    configure(engine,flags)
    def begin(env,engine,stage):
        engine.catalog.combat_context = env.cat.combat_context
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        instance = []
        def create(*a,**kw):
            instance.append(Measured(*a,**kw))
            return instance[-1]
        rank,actions = play(engine,shared,seed,SCALE,on_round=begin,environment=create)
        env = instance[0]
        assert env.result["rank"]==rank
        yield dict(record(env),flags=flags,trace=env.trace,actions=actions)


class PolicyEconomy(think.ThinkEngine):
    """Diagnostic control: identical formation, observations and legal actions.
    Let the network select one legal economic action per observation."""
    def deliberate_economy(self,state,used,legal_mask,**kw):
        self.update_comp_routes(state)
        prior,_,_ = self._ppo_priors(state,used,legal_mask)
        a = int(prior.argmax())
        code = ("WAIT" if a==A_END else "F_LEVEL" if a==A_LEVEL else
                "D_REROLL" if a==A_REROLL else "SELL" if a>=A_SELL_BENCH else
                f"SHOP_{a-A_BUY+1}")
        return think.PlanRecommendation(code,a,0,0,state.gold), []


@torch.inference_mode()
def atomic(model,shared,device,flags,seeds):
    """Match the policy's access to opponent estimates and action families in steps."""
    envs = [Measured(shared,s,hide_guide=True,opponent_scale_range=(SCALE,SCALE)) for s in seeds]
    current = envs.copy()
    for e in current:
        e.actions = Counter()
        e.used_buys = 0
    while current:
        obs,masks = [],[]
        for e in current:
            if flags=="raw":
                obs.append(e.obs())
            else:
                encoder = e.S if flags=="v2" else shared
                obs.append(encoder.encode_obs(hp=e.hp,gold=e.gold,level=e.level,xp=e.xp,
                    streak=e.streak,s_idx=e.s_idx,major=e.major,minor=e.minor,
                    is_pve=e.is_pve,is_carousel=e.is_carousel,actions_this_round=e.actions_this_round,
                    rolls_this_round=e.rolls_this_round,board=e.board,bench=e.bench,shop=e.shop,
                    win_rate=.5,hide_guide=True))
            m = e.mask()
            if flags=="limited":
                m[A_SELL_BOARD:A_DEPLOY] = False
                m[A_RETURN:A_SWAP] = False
                if e.used_buys>=10:
                    m[A_BUY:A_SELL_BENCH] = False
                    m[A_REROLL] = False
            masks.append(m)
        logits,_ = model(torch.as_tensor(np.stack(obs),device=device),
                         torch.as_tensor(np.stack(masks),device=device))
        for e,a in zip(current,logits.argmax(-1).tolist()):
            code = action_name(a).rstrip("0123456789_")
            e.actions[code] += 1
            e.used_buys += int(A_BUY <= a < A_SELL_BENCH)
            stage = e.s_idx
            e.step(a)
            if stage!=e.s_idx:
                e.used_buys = 0
        current = [e for e in current if not e.done]
    for e in envs:
        yield dict(record(e),flags=flags,trace=e.trace,actions=e.actions)


def scenarios(model,shared,device,flags,seeds,revision='current'):
    if flags in ("raw","observed","v2","limited"):
        yield from atomic(model,shared,device,flags,seeds)
    elif flags=="economic":
        for row in run(model,shared,device,"111",seeds,PolicyEconomy,revision):
            yield dict(row,flags=flags)
    else:
        yield from run(model,shared,device,flags,seeds,revision=revision)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("flags",choices=[format(i,"03b") for i in range(8)]+["raw","observed","v2","limited","economic"])
    parser.add_argument("--revision",choices=["current","original","encoding","roster","both"],
                        default="current",help="Choose the search revision for a paired replay")
    parser.add_argument("--start",type=int,default=FIVE.start)
    parser.add_argument("--count",type=int,default=len(FIVE))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    if args.count<=0 or not 0<=args.shard<min(args.shards,args.count):
        parser.error("Invalid panel or shard")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    signature=digest(args.model)
    model=load_brain(args.model,device='cpu').eval().to(device)
    assert model.total_neurons==24576
    cache_power()
    seeds = range(args.start,args.start+args.count)[args.shard::args.shards]
    t=time.monotonic()
    with args.dest.open("x",encoding="utf8") as out:
        for row in scenarios(model,Shared(),device,args.flags,seeds,args.revision):
            out.write(json.dumps(dict(row,sha256=signature,revision=args.revision),ensure_ascii=False)+"\n")
            out.flush()
            print(row["seed"],row["rank"],round(time.monotonic()-t,2),flush=True)
            t=time.monotonic()
