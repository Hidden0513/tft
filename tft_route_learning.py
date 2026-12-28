"""Offline S19 pairwise imitation. Does not modify the PPO or combat estimator."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
BOOK = HERE/"five_routes_s19.json"
MODEL = HERE/"formation_s19.json"


def book_digest(data):
    # A Git checkout may convert LF to CRLF. Preserve every other byte.
    return hashlib.sha256(data.replace(b"\r\n",b"\n")).hexdigest()


def fit(route,cat,universe):
    """Learn which units survive the next transition, conditional on route and level."""
    lvboards=[]
    for lv,phase in route["levels"].items():
        for e in phase["examples"]:
            lvboards.append((int(lv),[name for name,_ in e["units"]],
                            np.sqrt(e["n"])*np.clip((6-e["avg"])/2,.35,1.6)))
    for lv,board in route["lineups"].items():
        lvboards.append((int(lv),board,8.))
    names=sorted(universe)
    traits=sorted({t for n in names for t in cat.get(n).traits})
    x=np.array([[int(n==other) for other in names]+
                [.4*int(t in cat.get(n).traits) for t in traits] for n in names],float)
    # Contrast the observed members with attainable alternatives. The repeated
    # observations at adjacent levels smooth sparse and missing transitions.
    result={}
    for level in range(2,11):
        diffs,weights=[],[]
        for lv,board,w in lvboards:
            influence=w*np.exp(-abs(level-lv))
            negatives=[i for i,n in enumerate(names) if n not in board and
                       cat.get(n).cost <= max(cat.get(m).cost for m in board)]
            if not negatives:
                continue
            for n in board:
                diffs.append(x[names.index(n)]-x[negatives])
                weights.extend([influence/len(negatives)]*len(negatives))
        a=np.vstack(diffs)
        mass=np.asarray(weights)
        coef=np.zeros(x.shape[1])
        for _ in range(50):
            g=a.T@(mass/(1+np.exp(np.clip(a@coef,-30,30))))
            coef+=.9*(g-.16*coef)/max(1.,mass.sum()/5)
        scores=x@coef
        result[str(level)]={n:round(float(max(0.,v)/max(.001,scores.max())),4)
                            for n,v in zip(names,scores) if v>0}
    return result


def train():
    from tft_evaluator import Catalog
    cat=Catalog.from_source_file()
    data=json.loads(BOOK.read_bytes())
    universe=set(cat.champs)
    model={r["name"]:fit(r,cat,universe) for r in data["routes"]}
    output={"source":book_digest(BOOK.read_bytes()),"profiles":model}
    MODEL.write_text(json.dumps(output,ensure_ascii=False,indent=1)+"\n","utf8")
    return model


@lru_cache(maxsize=1)
def profiles():
    if not MODEL.exists():
        return {}
    model=json.loads(MODEL.read_bytes())
    if model["source"]!=book_digest(BOOK.read_bytes()):
        return {}
    return model["profiles"]


def unlock_support(route,tracker,visible,owned):
    """Project only the prerequisites of missing, locked units. Never grant a lock."""
    from tft_unlocks import UNIQUE, STARS, SPEC
    helpers=Counter()
    missing=[]
    keys=tuple(dict.fromkeys((*route["core"],route["tank"])))
    for n in keys:
        key=tracker.lookup.get(n)
        if not key or key in tracker.opened or key in tracker.observed or n in visible:
            continue
        missing.append(n)
        traits=UNIQUE.get(key) or STARS.get(key)
        if key=="Thresh":
            traits={"Classical"}
        if not traits:
            continue
        pool={u.name for u in tracker.cat.champs.values()
              if tracker.allowed(u.name) and not traits.isdisjoint(u.traits)}
        # Give the last distinct prerequisite priority over a duplicate.
        need=2 if key=="Thresh" else SPEC[key][1]
        secured=len(pool.intersection(owned))
        for n in pool:
            helpers[n]+=1 + (key in UNIQUE and secured>=need-1) + (key=="Zac")
    return missing,helpers


if __name__=="__main__":
    for k,s in train().items():
        print(k,[sorted(s[str(i)],key=s[str(i)].get,reverse=True)[:4] for i in (4,6,8)])
