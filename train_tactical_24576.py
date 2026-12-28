"""Isolated high-difficulty PPO, pure-policy and five-route holdouts. Offline only."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import random

import numpy as np
import torch

from eval_five_routes import play
from tft_ppo_env import Shared
from tft_ppo_brain import load_brain
from tft_ppo_continuation import Continuation, digest
from tft_ppo_train import train
from tft_tactical_env import TacticalEnv
from tft_think_engine import ThinkEngine

SCALE = 1.36
POLICY = range(654300,654428)
FIVE = range(674300,674324)
DEV = range(615200,615216)


@torch.inference_mode()
def evaluate(model, shared, device, seeds):
    model.eval()
    envs = [TacticalEnv(shared,s,hide_guide=True,opponent_scale_range=(SCALE,SCALE)) for s in seeds]
    active = envs.copy()
    while active:
        inputs = torch.as_tensor(np.stack([e.obs() for e in active]),device=device)
        masks = torch.as_tensor(np.stack([e.mask() for e in active]),device=device)
        logits,_ = model(inputs,masks)
        for e,a in zip(active,logits.argmax(-1).tolist()):
            e.step(a)
        active = [e for e in active if not e.done]
    return [record(e) for e in envs]


def record(env):
    return dict(seed=env._event_seed,scale=env.opponent_scale,rank=env.result["rank"],
                menu=env.menu,drops=env.drops,picks=env.picks,stats=env.stats)


@torch.inference_mode()
def five(model, shared, device, seeds):
    model.activity_ui = lambda obs: []
    engine = ThinkEngine(shared.catalog,ppo_brain=model,ppo_shared=shared,autonomous=True,device=device)
    engine.enable_five_routes()
    def begin(env,engine,stage):
        engine.catalog.combat_context = env.cat.combat_context
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        game = []
        def factory(*args, **kwargs):
            game.append(TacticalEnv(*args, **kwargs))
            return game[-1]
        rank, actions = play(engine,shared,seed,SCALE,on_round=begin,environment=factory)
        data = record(game[0])
        assert rank == data["rank"]
        yield dict(data,actions=actions)


def specialize(model_path, directory):
    from shutil import copyfile
    directory.mkdir(exist_ok=False)
    trial = directory/"trial.pt"
    old = digest(model_path)
    copyfile(model_path, trial)
    history = dict(source=old)
    def validation(model,shared,device,envs):
        if model.total_neurons != 24576:
            raise ValueError("Expected 24576")
        totals = sum((e.totals for e in envs),Counter())
        if not all(totals[k] for k in ("games","layouts","picks","crafts")):
            raise ValueError("No tactical training activity")
        history["training"] = totals
        history["dev"] = evaluate(model,shared,device,DEV)
        ranks = [r["rank"] for r in history["dev"]]
        print("Completed",dict(totals),flush=True)
        return float(np.mean(ranks)),sum(r<=4 for r in ranks)/len(ranks)
    args = SimpleNamespace(resume=True,out=str(trial.resolve()),cpu=False,
        updates=16,envs=32,steps=128,epochs=2,mb=512,lr=4e-6,kl=.12,
        gamma=.997,lam=.95,clip=.12,vf=.5,ent=.003,autonomous_prob=1.,
        no_bc=True,bc_games=0,dagger_games=0,seed=3281,eval_every=16,
        opponent_scale_range="1.35,1.39",low_hp_drill=0.)
    cont = Continuation(dict(path=model_path.name,sha256=old),directory,64)
    train(args,continuation=cont,environment=TacticalEnv,validation=validation)
    if digest(model_path)!=old or digest(trial)!=cont.result["sha256"]:
        raise ValueError("Unexpected checkpoint change")
    history.update(resume=cont.result,args=vars(args),decay_updates=cont.decay_updates)
    (directory/"result.json").write_text(json.dumps(history,ensure_ascii=False,indent=2),"utf8")


def compare(a,b):
    if len(a)!=len(b) or not a or len({x["seed"] for x in a})!=len(a):
        raise ValueError("missing or duplicated pairs")
    for group in (a,b):
        if len({x.get("sha256") for x in group})!=1 or any(x["rank"] not in range(1,9) for x in group):
            raise ValueError("mixed checkpoints or invalid placements")
    for x,y in zip(a,b):
        if any(x[k]!=y[k] for k in ["seed","scale","menu"]):
            raise ValueError("unpaired scenarios")
        n = min(len(x["drops"]),len(y["drops"]))
        if x["drops"][:n] != y["drops"][:n]:
            raise ValueError("drop mismatch")
    old,new = (np.array([x["rank"] for x in rows]) for rows in (a,b))
    rng = np.random.default_rng(610)
    diff = (new<=4).astype(int)-(old<=4).astype(int)
    idx = rng.integers(0,len(diff),size=(20000,len(diff)))
    def stats(r):
        return dict(avg=float(r.mean()),top4=int(sum(r<=4)),first=int(sum(r==1)),bottom2=int(sum(r>=7)))
    return dict(n=len(a),before=stats(old),after=stats(new),gained=int(sum(diff>0)),lost=int(sum(diff<0)),
                delta=float(diff.mean()),ci95=np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","pure","five","same"])
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode=="train":
        specialize(args.model,args.output)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        shared = Shared()
        model = load_brain(args.model,device=device).eval()
        if model.total_neurons!=24576 or not 0<=args.shard<args.shards:
            raise ValueError("Invalid benchmark configuration")
        signature = digest(args.model)
        seeds = (POLICY if args.mode=="pure" else FIVE)[args.shard::args.shards]
        runner = five if args.mode=="five" else evaluate
        with args.output.open("x",encoding="utf8") as out:
            for r in runner(model,shared,device,seeds):
                out.write(json.dumps(dict(r,sha256=signature),ensure_ascii=False)+"\n")
                out.flush()
                print(r["seed"],r["rank"],flush=True)
