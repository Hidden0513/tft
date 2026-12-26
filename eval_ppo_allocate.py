"""Compare selected allocation to the frozen parent on disjoint seeds."""
import argparse
import json

import numpy as np
import tft_runtime
import torch
from tft_ppo_allocate import OUT,SOURCE,data,evaluate,checksum
from tft_ppo_brain import load_brain_checkpoint, PPOOnlineLearner
from tft_ppo_env import TFTEnv,Shared


@torch.no_grad()
def play(m,shared,seed,n):
    m.cuda().eval()
    games = [TFTEnv(shared,seed+i,hide_guide=hg,opponent_scale_range=(1.22,1.22))
             for hg in (False,True) for i in range(n)]
    active = games[:]
    while active:
        x = torch.as_tensor(np.stack([e.obs() for e in active]),device="cuda")
        mask = torch.as_tensor(np.stack([e.mask() for e in active]),device="cuda")
        actions = m(x,mask)[0].argmax(1).tolist()
        active = [e for e,a in zip(active,actions) if not e.step(a)[2]]
    m.cpu()
    return [e.result["rank"] for e in games]


def smoke(model,samples):
    """Run the update in memory only and verify restoration on a fresh model."""
    torch.manual_seed(71)
    model.cpu()
    opt = PPOOnlineLearner(model,device="cpu",lr=8e-6,anchor_model=model)
    opt.capture_snapshot()
    saved = opt._snapshot
    x,mask = [a[:96] for a in samples[:2]]
    with torch.no_grad():
        y,v = model(x,mask)
        actions = y.argmax(1)
        lp = y.log_softmax(1).gather(1,actions[:,None]).squeeze(1)
    for i,a in enumerate(actions):
        opt.record_step(x[i].numpy(),mask[i].numpy(),int(a),float(lp[i]),float(v[i]))
    loss = opt.finish_episode_update(.25)
    with torch.no_grad():
        after,v2 = model(x,mask)
    assert np.isfinite(loss) and torch.isfinite(v2).all() and torch.isfinite(after).all()
    assert opt.online_updates==1
    opt._snapshot = saved
    assert opt.restore_snapshot()
    with torch.no_grad():
        restored = model(x,mask)[0]
    torch.testing.assert_close(restored,y)
    return dict(loss=loss,agree=float((actions==after.argmax(1)).float().mean()),restored=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate")
    parser.add_argument("--games",type=int,default=32)
    parser.add_argument("--seed",type=int,default=824000)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    samples = data("audit")
    shared = Shared()
    report = {"seed":args.seed,"games_per_group":args.games}
    for label,path in (("base",SOURCE),("candidate",OUT/args.candidate)):
        m,meta = load_brain_checkpoint(path)
        if label=="candidate":
            assert meta["allocation"]["parent_sha256"] == report["base"]["sha256"]
        metrics = evaluate(m,samples)
        metrics["sha256"] = checksum(path)
        print(label,metrics,flush=True)
        ranks = play(m,shared,args.seed,args.games)
        metrics["ranks"] = ranks
        metrics["rank"] = float(np.mean(ranks))
        metrics["top4"] = int((np.array(ranks)<=4).sum())
        print(metrics["rank"],metrics["top4"],flush=True)
        if args.smoke:
            metrics["update"] = smoke(m,samples)
            print(metrics["update"],flush=True)
        report[label] = metrics
        del m
        torch.cuda.empty_cache()
    (OUT/(args.candidate+".audit.json")).write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
