"""Train an item ranker from a local S19 guide snapshot. No game input."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import tft_runtime
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SEED = 192
MODEL_SHARE = .65


def labels(model, items):
    counts = Counter()
    for item in model.get("bis") or []:
        if item in items:
            counts[item] += 2
    for build in model.get("builds") or []:
        # Reduce the influence of small samples and low-ranked builds.
        n = max(1, build.get("n", 1))
        # Owner suggestions have rank -1 and no observed match count.
        w = math.log1p(n) / (1 + max(0,build["rank"]))**0.8
        w *= min(1.6, max(.4, 1 - build.get("chg", 0)*.4))
        for item in build.get("items", []):
            if item in items:
                counts[item] += w
    if not counts:
        for row in model.get("itemsOnly") or []:
            if row["key"] in items and row["rate"] > 0:
                counts[row["key"]] += row["rate"]
    total = sum(counts.values())
    return {k:v/total for k,v in counts.items()} if total else {}


def dataset(data):
    match = re.search(r"正式服\s*(19\.\d+)", data["times"]["dataStatus"])
    if not match or data["patch"]["set"] != 19:
        raise ValueError("需要 S19 正式服的原始攻略快照")
    patch = match[1]
    game = data["gamedata"]
    units = {c["key"]:c for c in game["champions"]}
    items = {i["key"]:i for i in game["items"] if len(i.get("recipe",[]))==2}
    primary, backfill = [], []
    for c in data["comps"]:
        if c.get("hidden") or c["status"]=="hidden":
            continue
        version = (c.get("statsMeta") or {}).get("version","")
        if not version.startswith("19."):
            continue
        for m in c.get("itemModel") or []:
            y = labels(m,items)
            if m["key"] in units and y:
                role = "tank" if "坦" in m["role"] else "carry"
                sample = (c["carrier"], c["id"], m["key"], role, y, version)
                (primary if version==patch else backfill).append(sample)
    covered = {r[2] for r in primary}
    rows = primary + [r for r in backfill if r[2] not in covered]
    # Identical recommendations copied into several variants count once.
    unique = {}
    for row in rows:
        signature = (row[2],row[3],tuple(sorted((k,round(v,6)) for k,v in row[4].items())))
        unique.setdefault(signature,row)
    if not unique:
        raise ValueError("找不到可用的配裝資料")
    return patch,units,items,list(unique.values())


def features(unit,role,keys,traits):
    return ([unit["cost"]/7, min(5,unit["range"])/5, float(unit["range"]>2),
             unit["slots"]-1, float(bool(unit.get("lock"))), float(role=="tank"),float(role=="carry")]
            + [float(t in unit["traits"]) for t in traits]
            + [2.*(k==unit["key"]) for k in keys])


def train(x,y,weight,device,epochs):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(x.shape[1],96),nn.ReLU(),nn.Dropout(.12),
                          nn.Linear(96,y.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.016,weight_decay=.01)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = -(weight*(y*model(x).log_softmax(1)).sum(1)).mean()
        loss.backward()
        opt.step()
    return model.eval(),float(loss.detach())


def metrics(pred,y):
    choice = pred.topk(3,dim=1).indices
    weights = y.new_tensor([1.,1/math.log2(3),.5])
    ndcg = (y.gather(1,choice)*weights).sum(1)/(y.topk(3,dim=1).values*weights).sum(1)
    hit = (choice==y.argmax(1,keepdim=True)).any(1).float()
    return {"ndcg3":round(ndcg.mean().item(),4),"hit3":round(hit.mean().item(),4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"choko_s19_source.json")
    parser.add_argument("--output",type=Path,default=ROOT/"models"/"items")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--epochs",type=int,default=90)
    args=parser.parse_args()
    if not args.source.is_file():
        parser.error("請先以 sync_choko_meta.py --save-source choko_s19_source.json 建立完整快照")
    if args.epochs<1:
        parser.error("epochs 必須為正數")
    raw=args.source.read_bytes()
    data=json.loads(raw)
    patch,units,items,rows=dataset(data)
    device=tft_runtime.resolve_device(args.device)
    torch.set_num_threads(2)
    gpu=torch.cuda.get_device_name(0) if device!="cpu" else "cpu"
    traits=sorted({t for u in units.values() for t in u["traits"]})
    def vector(key,role):
        return features(units[key],role,units,traits)
    x=torch.tensor([vector(k,r) for _,_,k,r,_,_ in rows],device=device)
    y=torch.tensor([[label.get(i,0.) for i in items] for *_,label,version in rows],device=device)
    def weights(subset):
        freq=Counter(r[2] for r in subset)
        w=torch.tensor([1/math.sqrt(freq[r[2]]) for r in subset],device=device)
        return w/w.mean()
    counts=Counter(row[2] for row in rows)
    groups=sorted({r[0] for r in rows})
    random.Random(SEED).shuffle(groups)
    holdout=set(groups[::5])
    val=torch.tensor([r[0] in holdout for r in rows],device=device)
    if not val.any() or val.all():
        raise ValueError("沒有獨立的驗證組")
    print(gpu,patch,"samples",len(rows),"units",len(counts),"holdout",int(val.sum()),flush=True)
    model,_=train(x[~val],y[~val],weights([r for r in rows if r[0] not in holdout]),device,args.epochs)
    with torch.no_grad():
        pred=model(x[val]).softmax(1)
        network=metrics(pred,y[val])
        baseline=metrics(y[~val].mean(0).expand_as(y[val]),y[val])
        train_indices=[i for i,r in enumerate(rows) if r[0] not in holdout]
        priors=[]
        blended=[]
        for p,row in zip(pred,[r for r in rows if r[0] in holdout]):
            ix=[i for i in train_indices if rows[i][2:4]==row[2:4]]
            blended.append(MODEL_SHARE*p+(1-MODEL_SHARE)*y[ix].mean(0) if ix else p)
            ix=ix or [i for i in train_indices if rows[i][3]==row[3]]
            priors.append(y[ix or train_indices].mean(0))
        simple=metrics(torch.stack(priors),y[val])
        score=metrics(torch.stack(blended),y[val])
    print("validation",score,"global",baseline,"unit/role",simple,flush=True)
    model,loss=train(x,y,weights(rows),device,args.epochs)
    if not math.isfinite(loss):
        raise ValueError("訓練損失異常")
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    report=dict(patch=patch,source_updated=data["times"]["dataUpdatedAt"],
                source_sha256=hashlib.sha256(raw).hexdigest(),device=gpu,seed=SEED,epochs=args.epochs,
                samples=len(rows),compositions=len({r[1] for r in rows}),champions=len(units),
                supported=len(counts),items=len(items),holdout_carriers=sorted(holdout),
                validation_rows=int(val.sum()),train_rows=int((~val).sum()),validation=score,
                global_baseline=baseline,unit_role_baseline=simple,network=network,
                model_share=MODEL_SHARE,final_loss=round(loss,6),
                unsupported=[u["zh"] for k,u in units.items() if not counts[k]],
                backfilled=sorted({units[r[2]]["zh"] for r in rows if r[5]!=patch}))
    np.savez_compressed(out/"weights.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()},
                        units=list(units),traits=traits,items=list(items))
    cards={}
    with (out/"champions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["棋子","費用","射程","人口","羈絆代號","樣本","資料版本","定位","推薦一","推薦二","推薦三"])
        for k,unit in units.items():
            samples=[r for r in rows if r[2]==k]
            roles=Counter(r[3] for r in samples)
            version="、".join(sorted({r[5] for r in samples}))
            scores={}
            for role in roles or ["unknown"]:
                with torch.no_grad():
                    p=model(torch.tensor([vector(k,role)],device=device)).softmax(1)[0].cpu().numpy()
                related=[r for r in samples if r[3]==role]
                if related:
                    empirical=np.mean([[r[4].get(i,0) for i in items] for r in related],axis=0)
                    p=MODEL_SHARE*p+(1-MODEL_SHARE)*empirical
                ranking=sorted(zip(items,p),key=lambda t:-t[1])
                scores[role]={i:round(float(v),6) for i,v in ranking}
                label={"carry":"輸出","tank":"坦克","unknown":"缺少直接資料，僅供參考"}[role]
                writer.writerow([unit["zh"],unit["cost"],unit["range"],unit["slots"],"、".join(unit["traits"]),
                                 len(related),version,label,*[items[i]["zh"] for i,_ in ranking[:3]]])
            cards[k]={"samples":len(samples),"roles":dict(roles),"versions":version,
                      "default":roles.most_common(1)[0][0] if roles else "unknown","scores":scores}
    for name,obj in [("report",report),("rankings",{"patch":patch,"updated":report["source_updated"],"cards":cards})]:
        temp=out/(name+".tmp")
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        temp.replace(out/(name+".json"))
    print("no direct data:",report["unsupported"],"older data:",report["backfilled"])


if __name__=="__main__":
    main()
