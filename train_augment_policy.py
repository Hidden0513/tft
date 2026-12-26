"""Fit a shared state/card/action value estimator from offline counterfactuals."""
import json
from collections import defaultdict, Counter
import numpy as np
import tft_runtime
import torch
from collect_augment_states import OUT
from tft_augment_policy import (FEATURES, CARDS, ADAPT, MODEL, Position, predict,
                                CLEAR,FULL,TWIN,BOX,HOLD)
from tft_ppo_env import Shared

SEED = 526
# Explicit test bundles, not probabilities of appearing in the real game.
OFFERS = (
    (CLEAR,FULL,"耐心學習"), (TWIN,BOX,"特性參天"), ("下載知識",TWIN,"特性參天"),
    ("私房錢","貪財","臨時戰甲"), ("玻璃大砲II","特性參天II","下載知識II"),
    ("避險基金",HOLD,"特性參天III"), ("銀湯匙",BOX,"臨時戰甲"),
    ("臨時戰甲II","玻璃大砲","貪財+"),
)


def variants(row, cat, rng):
    yield row
    # Only for training. Vary cash, pressure and proximity to a trigger.
    count = int(rng.choice([1,2,3,6,7,8,9]))
    choices = sorted(set(cat.champs)-set(row["core"])-{u[0] for u in row["board"]})
    bench = [[str(s),1,0] for s in rng.choice(choices,count,replace=False)]
    yield dict(row,bench=bench, gold=int(rng.integers(0,85)),hp=int(rng.integers(5,101)),
               opponent=row["opponent"]*rng.uniform(.85,1.65),sells=0,bought=[])


def targets(x):
    """Six-fight approximation. Return incremental utility, not a win probability.
    Combat stats and economic resources have no common in-game unit. Coefficients
    below are experimental, including opponent variance and conversion rates.
    """
    a = dict(zip(FEATURES,x.T))
    ratio = a["power_ratio"]
    boost = .55*a["offense"]+.45*a["defense"]-.40*a["exposure"]-a["move_cost"]
    life = a["hp"]*100
    gold = a["gold"]*60
    spent = 10*a["spent"]
    cash = a["cash"]*22
    room = a["room_xp"]*60
    base_interest = np.minimum(5,np.floor((gold+.001)/10))
    loss = a["interest_lost"]*2
    capacity = np.maximum(0,room-a["now_xp"]*30)
    fight_gold = a["no_interest"]*(3-base_interest)
    fight_gold += a["high_cap"]*np.maximum(0,np.minimum(10,np.floor((gold+cash)/10))-5)
    # Expected bench persistence decays with shop and deployment changes.
    ready = a["fired"]
    chance = np.clip(.5+1.5*(ratio-1),.05,.95)
    saved = np.minimum(room,a["now_xp"]*30)
    # Pay for lost optionality, tying gold up, and crossing interest thresholds.
    cost = (.75*a["sold"]*3 + .42*a["sale_value"]*10 + spent*.26
            +loss*.85-.4*a["core_bought"]*3)
    # Deferring a proposed unit gives up its option value. Credit only the
    # upcoming trigger here, since later purchases may still occupy the bench.
    cost += a["reserve_value"]*8
    total = -cost + a["free_units"]*2.3
    survival = np.ones_like(life)
    earned = np.zeros_like(life)
    for t in range(6):
        if t:
            cash = cash + fight_gold + (a["per_stage"]*7 if t==4 else 0)
        # Distribution of the enemy power relative to this board. In later
        # rounds the relative lead decays, including the current streak.
        lead = (ratio-1)*(.75**t)+a["streak"]*.025
        base = 1/(1+np.exp(-7*lead))
        resources = saved + cash*.85
        use = np.minimum(1.,t*.34+np.where(saved>=a["xp_left"]*68,.32,.08))
        delta = boost + resources*use/(55+18*a["level"]*10)
        win = 1/(1+np.exp(-7*(lead+delta)))
        damage = 1+2*a["stage"]*7
        total += survival*(win-base)*(damage+2)*(1+2.5*np.exp(-life/24))
        reward = a["recurring"]*(3-chance)+3*ready*(.82**t)*(1-a["prebuy"] if t else 1)
        reward = np.minimum(reward,np.maximum(0,capacity-earned))
        earned += reward
        saved += reward
        survival *= 1-(1-base)*np.clip((damage*(t+1)-life+damage)/damage,0,1)
    total += survival*(saved+cash*.85)*.28
    return total


def dataset(rows, cat):
    rng = np.random.default_rng(SEED)
    x,groups = [],[]
    for row in rows:
        test = row["seed"] >= 41048
        offer = row.get("offer",False)
        for variant in ([row] if test else variants(row,cat,rng)):
            pos = Position(variant,cat)
            if not pos.valid:
                continue
            for held in ((False,) if offer else (True,) if test else (False,True)):
                for card in ADAPT if held else CARDS:
                    start = len(x)
                    for p in pos.choices(card,held):
                        x.append(pos.features(p,held))
                    groups.append((row["seed"],row["stage"],held,card,start,len(x)))
    # Explore empty-bench alternatives on training boards only. Most original
    # trajectories have already filled the bench by the third stage.
    for row in rows:
        if row["seed"]>=41048:
            continue
        pos = Position(dict(row,bench=[],gold=max(5,row["gold"])),cat)
        for slot in range(len(row["shop"])):
            pair = pos.before_buy(slot)
            if pair:
                start = len(x)
                x.extend(pos.features(p,True) for p in pair)
                groups.append((row["seed"],row["stage"],True,"defer",start,len(x)))
    for row in json.loads((OUT/"shopping.json").read_text(encoding="utf8")):
        pos = Position(row,cat)
        pair = pos.before_buy(row["slot"])
        if pair:
            start = len(x)
            x.extend(pos.features(p,True) for p in pair)
            groups.append((row["seed"],row["stage"],True,"defer",start,len(x)))
    x = np.asarray(x,np.float32)
    assert x.shape[1]==len(FEATURES)
    return x,targets(x),groups


def fit(x,y,groups,device):
    torch.manual_seed(SEED)
    train = np.zeros(len(x),bool)
    pairs = []
    for seed,stage,held,card,i,j in groups:
        if seed<41048:
            train[i:j] = True
            pairs.extend((i,k) for k in range(i+1,j))
    mean = x[train].mean(0)
    scale = np.maximum(.03,x[train].std(0))
    z = torch.tensor((x-mean)/scale,device=device)
    labels = torch.tensor(y,device=device)
    idx = torch.tensor(np.flatnonzero(train),device=device)
    pair = torch.tensor(pairs,device=device)
    model = torch.nn.Sequential(torch.nn.Linear(z.size(1),96),torch.nn.ReLU(),
                                torch.nn.Linear(96,48),torch.nn.ReLU(),torch.nn.Linear(48,1)).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=70)
    for epoch in range(70):
        for batch in idx[torch.randperm(len(idx),device=device)].split(2048):
            both = pair[torch.randint(len(pair),(256,),device=device)]
            sample = torch.cat((batch,both.flatten()))
            errors = model(z[sample]).flatten()-labels[sample]
            diff = errors[len(batch):].reshape(-1,2)
            loss = errors[:len(batch)].square().mean() + (diff[:,0]-diff[:,1]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
    tensors = [v.detach().cpu().numpy().T for v in model.parameters()]
    return (mean,scale,*tensors),int(train.sum())


def evaluate(x,y,groups,weights):
    pred = predict(x,weights)
    means,tests,act = defaultdict(list),defaultdict(dict),[]
    for seed,s,held,c,i,j in groups:
        if seed<41048:
            if not held:
                means[c].append(float(y[i:j].max()))
        elif held and j>i+1:
            k = i+np.argmax(pred[i:j])
            act.append((float(y[k]-y[i]),float(y[i:j].max()-y[k]),c,k!=i))
        elif not held and s in ("2-1","3-2","4-2"):
            tests[seed,s][c] = (pred[i:j].max(),y[i:j].max(),y[i+np.argmax(pred[i:j])])
    priors = {c:np.mean(v) for c,v in means.items()}
    cases = []
    for (seed,s),opts in tests.items():
        for offer in OFFERS:
            pick = max(offer,key=lambda c:opts[c][0])
            fixed = max(offer,key=priors.get)
            best = max(opts[c][1] for c in offer)
            cases.append((pick,float(best-opts[pick][2]),float(best-opts[fixed][1])))
    return dict(offers=len(cases), choices=dict(Counter(c for c,d,f in cases)),
                within_01=round(float(np.mean([d<=.1 for c,d,f in cases])),4),
                mean_regret=round(float(np.mean([d for c,d,f in cases])),4),
                fixed_regret=round(float(np.mean([f for c,d,f in cases])),4),
                followup_opportunities=len(act), followup_changed=sum(int(a) for d,r,c,a in act),
                followup_gain=round(float(np.mean([d for d,r,c,a in act])),4),
                followup_harm=sum(d<-.1 for d,r,c,a in act))


def main():
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((OUT/"states.json").read_text(encoding="utf8"))
    offers = json.loads((OUT/"offers.json").read_text(encoding="utf8"))
    x,y,groups = dataset(rows+[dict(r,offer=True) for r in offers],Shared().catalog)
    weights,n = fit(x,y,groups,device)
    stats = evaluate(x,y,groups,weights)
    stats.update(train=n,test=len(y)-n,device=device,seed=SEED,states=len(rows),offer_states=len(offers))
    assert np.isfinite(list(stats[k] for k in ("mean_regret","followup_gain"))).all()
    tmp = MODEL.with_suffix(".tmp.npz")
    names = ("mean","scale","w1","b1","w2","b2","w3","b3")
    np.savez_compressed(tmp,features=list(FEATURES),**dict(zip(names,weights)))
    tmp.replace(MODEL)
    (OUT/"metrics.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    print(stats)


if __name__ == "__main__":
    main()
