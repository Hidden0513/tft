"""Offline paired five-route comparison. Capture the actual boards before curve
resolution, then fight both saved teams without inventing an enemy roster.
No policy updates or checkpoint writes. Run each candidate into a separate JSONL.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from eval_five_routes import play
from tft_ppo_env import Shared, STAGES
from tft_ppo_brain import load_brain
from tft_think_engine import ThinkEngine
from tft_combat import fight
from tft_combat_augments import Context
from tft_evaluator import UnitState, Catalog

CASES = tuple((291000+i, (1.18,1.36)[i%2]) for i in range(32))
# No cards, damage, defense, and both. All assigned identically per pair.
SETS = ((),("魂力覺醒",),("保鑣訓練",),("巨大強悍","飛昇"))
PICKS = ("2-1","3-2","4-2")


def checksum(path):
    with Path(path).open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    shared=Shared()
    tag=checksum(args.model)
    brain=load_brain(args.model, device=args.device).eval()
    if brain.total_neurons!=24576:
        raise ValueError("24576 required")
    # The headless evaluator never consumes the 24,576 values used for drawing the UI.
    brain.activity_ui=lambda obs: []
    engine=ThinkEngine(shared.catalog,ppo_brain=brain,ppo_shared=shared,autonomous=True,device=args.device)
    engine.enable_five_routes()
    with args.output.open("x",encoding="utf8") as fp, torch.inference_mode():
        for i,(seed,scale) in enumerate(CASES):
            if i%args.shards!=args.shard:
                continue
            if i>=args.count:
                break
            start=time.monotonic()
            random.seed(seed)
            np.random.seed(seed)
            boards={}
            choices=SETS[(i//2)%len(SETS)]

            def begin(env,brain_engine,stage):
                if stage in PICKS and PICKS.index(stage)<len(choices):
                    env.acquire_augment(choices[PICKS.index(stage)])
                brain_engine.catalog.combat_context=replace(env.cat.combat_context,level=env.level,hp=env.hp)

            def capture(env):
                boards[STAGES[env.s_idx]]=dict(board=[asdict(u) for u in env.board],
                    cards=env.cat.combat_context.cards,level=env.level,hp=env.hp)

            rank,counts=play(engine,shared,seed,scale,on_round=begin,on_combat=capture)
            if not boards:
                raise ValueError("no PvP snapshots")
            data=dict(hash=tag,seed=seed,scale=scale,rank=rank,actions=counts,boards=boards,choices=choices)
            fp.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")
            fp.flush()
            print(tag[:8],seed,scale,rank,len(boards),round(time.monotonic()-start,2),flush=True)


def read(paths):
    data={}
    for path in paths:
        for line in Path(path).read_text(encoding="utf8").splitlines():
            row=json.loads(line)
            key=row["seed"]
            if key in data:
                raise ValueError("repeated seed")
            data[key]=row
    if len({r["hash"] for r in data.values()})!=1:
        raise ValueError("missing or mixed checkpoints")
    return data


def decode(snapshot):
    team=[]
    for unit in snapshot["board"]:
        data=dict(unit,item_names=tuple(unit["item_names"]))
        if isinstance(data.get("slot_key"),list):
            data["slot_key"]=tuple(data["slot_key"])
        team.append(UnitState(**data))
    return tuple(team),Context(snapshot["cards"],level=snapshot["level"],hp=snapshot["hp"])


def compare(first,second,cases=CASES):
    if set(first)!=set(second) or set(first)!={s for s,_ in cases}:
        raise ValueError("incomplete pairs")
    cat=Catalog.from_source_file()
    cat.combat_v2=True
    matches=[]
    for seed,scale in cases:
        a,b=first[seed],second[seed]
        if (a["scale"]!=scale or b["scale"]!=scale or a["choices"]!=b["choices"]):
            raise ValueError("mismatched experiment")
        duels=Counter()
        for stage in sorted(a["boards"].keys() & b["boards"].keys()):
            x,xc=decode(a["boards"][stage])
            y,yc=decode(b["boards"][stage])
            if xc.cards!=yc.cards:
                raise ValueError("mismatched cards")
            win=fight(x,y,cat,left_context=xc,right_context=yc).winner
            reverse=fight(y,x,cat,left_context=yc,right_context=xc).winner
            if win!=-reverse:
                raise ValueError(f"side bias {seed} {stage}")
            duels[win]+=1
        if not duels:
            raise ValueError("no overlapping rounds")
        matches.append((scale,a["rank"],b["rank"],duels[1],duels[0],duels[-1]))
    summary={}
    for key,rows in [("all",matches)]+[(str(s),[m for m in matches if m[0]==s])
                                     for s in sorted({m[0] for m in matches})]:
        scales,ra,rb,w,d,l=np.array(rows).T
        delta=ra-rb
        rng=np.random.default_rng(185)
        ids=rng.integers(0,len(rows),size=(20000,len(rows)))
        ci=np.percentile(delta[ids].mean(axis=1),[2.5,97.5])
        def ranks(r):
            return dict(avg=float(r.mean()),top4=int(sum(r<=4)),first=int(sum(r==1)),bottom2=int(sum(r>=7)))
        summary[key]=dict(pairs=len(rows),local=ranks(ra),friend=ranks(rb),
            advantage_friend=float(delta.mean()),ci95=ci.tolist(),
            local_tie_friend=[int(sum(delta<0)),int(sum(delta==0)),int(sum(delta>0))],
            duel_local_draw_friend=[int(sum(v)) for v in (w,d,l)],
            duel_pair_local_draw_friend=[int(sum(w>l)),int(sum(w==l)),int(sum(w<l))])
    return dict(first=next(iter(first.values()))["hash"],second=next(iter(second.values()))["hash"],
                results=summary,rows=matches)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--count",type=int,default=len(CASES))
    p.add_argument("--first",nargs="+")
    p.add_argument("--second",nargs="+")
    args=p.parse_args()
    if args.model:
        run(args)
    else:
        result=compare(read(args.first),read(args.second),CASES[:args.count])
        with args.output.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
        print(json.dumps(result["results"]))
