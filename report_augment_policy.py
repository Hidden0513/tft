"""Audit paired outcomes and bootstrap whole seeds (three offers per seed)."""
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "reports" / "augment_policy"


def paired(rows):
    groups = defaultdict(dict)
    for r in rows:
        if len(r["offer"]) != 3:
            continue
        k = r["seed"], tuple(r["stage"]), tuple(r["offer"])
        arm = "both" if r["adapt"] else ("selection" if r["dynamic"] else "first")
        assert arm not in groups[k]
        groups[k][arm] = r
    delta = defaultdict(list)
    selections = Counter()
    for (seed,stage,offer), group in groups.items():
        assert len(group)==3
        base,pick,both = (group[k] for k in ("first","selection","both"))
        assert base["choice"]==offer[0] and pick["choice"]==both["choice"]
        selections[both["choice"]] += 1
        delta[seed].append([base["rank"]-both["rank"],pick["rank"]-both["rank"],
                            int(both["rank"]<=4)-int(base["rank"]<=4)])
    data = np.asarray(list(delta.values()))
    rng = np.random.default_rng(9026)
    resampled = data.mean(axis=1)[rng.integers(len(data),size=(10000,len(data)))].mean(axis=1)
    results = dict(seeds=len(data),paired_offers=len(groups),choices=dict(selections))
    for i,metric in enumerate(("rank_gain","additional_gain_after_pick","top4_gain")):
        d = data[:,:,i]
        results[metric] = dict(mean=round(float(d.mean()),4),
                               interval=np.quantile(resampled[:,i],[.025,.975]).round(4).tolist(),
                               better=int((d>0).sum()),same=int((d==0).sum()),worse=int((d<0).sum()))
    return results


if __name__=="__main__":
    raw = json.loads((OUT/"games.json").read_text(encoding="utf8"))
    report = paired(raw["rows"])
    print(json.dumps(report,ensure_ascii=False,indent=2))
    (OUT/"paired.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
