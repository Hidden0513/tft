"""Offline layer allocation and activation calibration for structured TFT PPO.
No live inputs or automatic deployment. The old checkpoint supplies supervised
targets for the layer projections, policy queries and the scalar value head.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tft_runtime
import torch
from torch.nn import functional as F

from tft_ppo_brain import DISTILLED_WIDTHS, LEGACY_WIDTHS, PPOBrain, load_brain_checkpoint, save_brain
from tft_ppo_distill import divergence, rollout

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"reports"/"neuron_tune"
SOURCE = OUT/"pre"/"ppo_best.pt"
HEADS = ("pi_global","q_buy","q_sell_bn","q_sell_bd","q_deploy","q_return","q_swap_in","q_swap_out","v")
LAYERS = ("sens","hid","dec")


def checksum(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@torch.no_grad()
def collect():
    torch.manual_seed(8107)
    model = load_brain_checkpoint(SOURCE,"cuda")[0]
    for seed,games,name in [(821000,40,"train"),(822000,12,"dev"),(823000,16,"audit")]:
        samples = rollout(model,seed,games,"cuda")
        np.savez_compressed(OUT/(name+".npz"),**{k:t.cpu().numpy() for k,t in zip("xmlv",samples)})


def data(name):
    with np.load(OUT/(name+".npz")) as f:
        return tuple(torch.as_tensor(f[k]) for k in "xmlv")


@torch.no_grad()
def activity_stats(acts):
    # Same strict raw nonzero criterion as ReadoutMonitor. Also measure
    # switching, RMS variation and amplitude concentration independently.
    cnt = acts.count_nonzero(0)
    n = len(acts)
    return dict(usage=float(cnt.float().mean()/n),
                active=float(cnt.sum()/n), ever=int((cnt>0).sum()),
                always=int((cnt==n).sum()), switching=int(((cnt>0)&(cnt<n)).sum()),
                sd=float(acts.std(0,unbiased=False).mean()),
                effective=float(((acts.abs().sum(1)**2)/acts.square().sum(1).clamp_min(1e-12)).mean()))


@torch.no_grad()
def evaluate(model, samples):
    x,mask,ref,values = samples
    model.cuda().eval()
    logits,vs,acts = [],[],[]
    for a,b in zip(x.split(192),mask.split(192)):
        y,v,z = model(a.cuda(),b.cuda(),return_acts=True)
        logits.append(y.cpu())
        vs.append(v.cpu())
        acts.append(torch.cat(z,-1).cpu())
    pred = torch.cat(logits)
    v = torch.cat(vs)
    act = torch.cat(acts)
    if not torch.isfinite(v).all() or not torch.isfinite(pred).all() or not torch.isfinite(act).all():
        raise ValueError("Non-finite predictions")
    stats = activity_stats(act)
    stats.update(layers=[activity_stats(a) for a in act.split(model.widths,-1)], n=len(x),
                 kl=float(divergence(pred,ref,1.).mean()),
                 agree=float((pred.argmax(1)==ref.argmax(1)).float().mean()),
                 mse=float((v-values).square().mean()),widths=model.widths,
                 params=sum(p.numel() for p in model.parameters()))
    t = x[:1].cuda()
    for _ in range(20):
        model(t)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for __ in range(48):
            model(t)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000/48)
    stats["ms"] = float(np.median(times))
    model.cpu()
    return stats


@torch.no_grad()
def reference(teacher,x):
    """Capture true layer inputs and linear targets, never future game states."""
    buf = [[] for _ in range(4)]
    hooks = [teacher.sens.register_forward_pre_hook(lambda m,i: buf[0].append(i[0].cpu()))]
    for i,name in enumerate(("hid","dec"),1):
        hooks.append(getattr(teacher,name)[0].register_forward_hook(
            lambda m,a,b,i=i:buf[i].append(b.cpu())))
    teacher.cuda().eval()
    try:
        for xx in x.split(192):
            _,_,(_,_,d) = teacher(xx.cuda(),return_acts=True)
            buf[3].append(torch.cat([getattr(teacher,k)(d) for k in HEADS],1).cpu())
    finally:
        for hook in hooks:
            hook.remove()
        teacher.cpu()
    return [torch.cat(parts) for parts in buf]


def family_mean(t, family):
    # The prior 8192 -> 24576 distillation created interleaved groups at
    # offsets of one original layer width. Average their input projections.
    n = t.size(0)
    k = n//family
    return t[:family*k].unflatten(0,(k,family)).mean(0)


def remap(block,idx,prev=None):
    w = block.weight.detach().index_select(0,idx)
    if prev is not None:
        w = w.index_select(1,prev)/prev.bincount()[prev]
    return w,block.bias.detach()[idx]


@torch.no_grad()
def ridge(x,y,w,b,reg):
    """Fit a residual around teacher weights, with unpenalized intercept.
    Solve in the smaller space. CPU-backed output chunks bound peak VRAM.
    """
    x = x.cuda()
    mu = x.mean(0)
    x = x-mu
    dual = x.size(1)>x.size(0)
    gram = x@x.T if dual else x.T@x
    gram.diagonal().add_(reg*gram.diagonal().mean().clamp_min(1e-5))
    for _ in range(5):
        chol, status = torch.linalg.cholesky_ex(gram)
        if not int(status):
            break
        gram.diagonal().add_(.001*gram.diagonal().mean())
    else:
        raise ValueError("Ill-conditioned calibration matrix")
    del gram
    for j in range(0,len(w),512):
        sl = slice(j,j+512)
        target = y[:,sl].cuda()
        intercept = target.mean(0)
        initial = w[sl].cuda()
        residual = target-intercept-x@initial.T
        delta = (x.T@torch.cholesky_solve(residual,chol) if dual
                 else torch.cholesky_solve(x.T@residual,chol))
        fitted = initial+delta.T
        w[sl] = fitted.cpu()
        b[sl] = (intercept-fitted@mu).cpu()
    return w,b


@torch.no_grad()
def calibrate(seq, x, rate, keep, family):
    """Fit per-channel thresholds and restore the previous response variance.
    Keep a subset of original nonlinear features. Output still passes ReLU.
    """
    seq.cuda()
    z = torch.cat([seq[1](seq[0](a.cuda())) for a in x.split(192)])
    if rate:
        # Use the empirical quantile, including negative inputs. Never add a
        # constant to inactive outputs, and leave degenerate channels alone.
        k = max(1,round(len(z)*(1-rate)))
        cut = z.kthvalue(k,dim=0).values
        movable = (torch.rand(z.size(1),device=z.device)>=keep) & (z.std(0)>1e-4)
        if keep<0:
            movable = (torch.arange(z.size(1),device=z.device)>=int(family*abs(keep))) & (z.std(0)>1e-4)
        cut = torch.where(movable,cut,0.)
        scale = (z.relu().std(0)/(z-cut).relu().std(0).clamp_min(1e-5)).clamp(.45,1.5)
        seq[1].weight.mul_(scale)
        seq[1].bias.sub_(cut).mul_(scale)
        z = (z-cut)*scale
    y = torch.cat([seq[2](v).cpu() for v in z.split(192)])
    seq.cpu()
    return y


@torch.no_grad()
def allocate(teacher,refs,widths,rate,mode="family",reg=.001):
    torch.manual_seed(3272)
    if sum(widths)!=teacher.total_neurons or teacher.layout is None:
        raise ValueError("Expected same neuron budget and structured PPO")
    if not 0 <= rate < 1 or len(widths)!=3 or min(widths)<1:
        raise ValueError("Invalid layer budget or target rate")
    # Numeric codes in the initial search's checkpoint metadata.
    mode = {"-3":"family","-2":"two","-1":"first",".25":"random25","0":"all"}.get(mode,mode)
    average = mode == "family"
    if average and (teacher.widths != DISTILLED_WIDTHS or
                    any(w < f for w,f in zip(widths,LEGACY_WIDTHS))):
        raise ValueError("Family projection needs the original widened 8192 checkpoint")
    if mode not in ("family","first","two","random25","all"):
        raise ValueError("Unknown calibration mode")
    keep = {"family":-1, "first":-1, "two":-2, "random25":.25, "all":0}[mode]
    active = 1. if rate else teacher.active_ratio
    m = PPOBrain(teacher.obs_dim,teacher.n_actions,layout=teacher.layout,
                 active_ratio=active,widths=widths).eval()
    old = teacher.state_dict()
    for name,v in m.state_dict().items():
        if name.split(".")[0] not in HEADS+LAYERS:
            v.copy_(old[name])
    prev = None
    x = refs[0]
    for i,(name,width,src) in enumerate(zip(LAYERS,widths,teacher.widths)):
        block = getattr(m,name)
        ref = getattr(teacher,name)
        idx = torch.arange(width)%src
        w,b = remap(ref[0],idx,prev)
        family = LEGACY_WIDTHS[i]
        if i:
            target = refs[i][:,idx]
            if average:
                target[:,:family] = family_mean(refs[i].T, family).T
            w,b = ridge(x,target,w,b,reg)
            del target
        elif average:
            w[:family] = family_mean(ref[0].weight,family)
            b[:family] = family_mean(ref[0].bias,family)
        if width>src:
            # Additional units start with distinct projections.
            w[src:].add_(torch.randn_like(w[src:])*w.std()*.06)
        block[0].weight.copy_(w)
        block[0].bias.copy_(b)
        block[1].weight.copy_(ref[1].weight[idx])
        block[1].bias.copy_(ref[1].bias[idx])
        del w,b
        x = calibrate(block,x,rate,keep,LEGACY_WIDTHS[i])
        prev = idx
    heads = [getattr(teacher,k) for k in HEADS]
    wb = [remap(head,torch.arange(head.out_features),prev) for head in heads]
    w,b = ridge(x,refs[3],torch.cat([p[0] for p in wb]),torch.cat([p[1] for p in wb]),reg*.2)
    start = 0
    for name,head in zip(HEADS,heads):
        end = start+head.out_features
        getattr(m,name).weight.copy_(w[start:end])
        getattr(m,name).bias.copy_(b[start:end])
        start=end
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collect",action="store_true")
    p.add_argument("--samples",type=int,default=6144)
    p.add_argument("--config",nargs="+",default=["8192,5760,10624,.99,family"],
                   help="sens,hid,dec,rate,mode (family/first/two/random25/all)")
    args = p.parse_args()
    torch.set_num_threads(4)
    if not SOURCE.is_file():
        p.error(f"Missing original pre-allocation checkpoint: {SOURCE}")
    if args.collect:
        collect()
    teacher,meta = load_brain_checkpoint(SOURCE)
    sha = checksum(SOURCE)
    valid = data("dev")
    train = data("train")[0]
    if not 2 <= args.samples <= len(train):
        p.error("Calibration count out of range")
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(884))[:args.samples]
    refs = reference(teacher,train[ids])
    for spec in ["base"]+args.config:
        if spec=="base":
            model = teacher
        else:
            a,b,c,r,k = spec.split(",")
            model = allocate(teacher,refs,(int(a),int(b),int(c)),float(r),k)
        stats = evaluate(model,valid)
        print(spec,{k:round(v,6) for k,v in stats.items() if isinstance(v,(float,int))},flush=True)
        stem = f"{spec}_{len(ids)}"
        (OUT/(stem+".json")).write_text(json.dumps(stats,indent=2),encoding="utf8")
        if spec!="base":
            info = dict(parent_sha256=sha,spec=spec,samples=len(ids),validation=stats)
            save_brain(model,OUT/(stem+".pt"),dict(meta,allocation=info))
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
