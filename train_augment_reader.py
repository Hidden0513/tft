"""Train only on local Riot descriptions and reviewed multi-label annotations."""
import json
import re

import tft_runtime  # prepare embedded GPU libraries before torch
import torch
import numpy as np

from tft_augment_learning import DATA, LABELS, ROOT, MODEL, key, clean, tokens, vector

OUT = ROOT / "reports" / "augments"
RAW = OUT / ("riot_" + DATA["version"] + ".json")
SEED = 1951
CARDS = DATA["cards"]


def family(name):
    return re.sub(r"(?:i{1,3})?\+*$", "", key(name))


def samples(raw):
    assert raw["version"] == DATA["version"]
    assert set(raw["data"]) == {r["id"] for r in CARDS}
    bodies = []
    for row in CARDS:
        original = raw["data"][row["id"]]
        assert row["name"] == original["name"] and original["description"]
        bodies.append(clean(original["description"]))
    return bodies


# Short synthetic statements break correlations in the small catalog.
# These are language examples, never counted as held-out game cards.
PHRASES = {
    "G": ["獲得5金錢", "提高利息上限", "掉落2金錢"],
    "X": ["獲得經驗值", "每次增加3經驗值", "經驗值費用調整"],
    "R": ["免費重抽", "商店刷新", "額外獲得一次重抽"],
    "I": ["獲得組件", "隨機道具", "神器鐵砧"],
    "T": ["送徽章", "強化特性", "啟用特性"],
    "U": ["獲得1名英雄", "增加隊伍規模", "獲得英雄複製器"],
    "O": ["提升物攻", "提供攻速", "提升暴擊率"],
    "D": ["額外最大生命", "雙防提高", "獲得護盾"],
    "P": ["放在第一排", "站在後排", "同一排才觸發"],
    "C": ["無法進行操作", "失去部分資源", "暫時關閉功能"],
    "M": ["隨機獎勵", "擲骰決定", "隨機增幅裝置"],
}


def fit(ids, bodies, device):
    vocab = set()
    examples = []
    labels = []
    for i in ids:
        r = CARDS[i]
        for title, body in [(r["name"], ""), ("", bodies[i]), (r["name"], bodies[i])]:
            words = set(tokens(title, body))
            examples.append(words)
            vocab.update(words)
            labels.append([float(t in r["tags"]) for t in LABELS])
    rng = np.random.default_rng(SEED)
    # Mix new clauses into lengthy training cards so secondary effects survive
    # surrounding text. No validation body is used in these examples.
    for i in ids:
        for t in rng.choice(list(PHRASES), size=2, replace=False):
            words = set(tokens("", bodies[i] + "。" + rng.choice(PHRASES[t])))
            vocab.update(words)
            examples.append(words)
            labels.append([float(k in CARDS[i]["tags"] or k == t) for k in LABELS])
    for _ in range(512):
        tags = rng.choice(list(PHRASES), size=rng.integers(1,5), replace=False)
        body = "。".join(rng.choice(PHRASES[t]) for t in tags)
        words = set(tokens("", body))
        vocab.update(words)
        examples.append(words)
        labels.append([float(t in tags) for t in LABELS])
    vocab = {w:i for i,w in enumerate(sorted(vocab))}
    x = torch.tensor(np.stack([vector(s, vocab) for s in examples]), device=device)
    y = torch.tensor(labels, device=device)
    # Shared multi-label character n-gram classifier, with random OCR feature loss.
    net = torch.nn.Linear(len(vocab), len(LABELS), device=device)
    with torch.no_grad():
        net.bias.copy_(torch.logit(y.mean(0).clamp(.01, .99)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.09, weight_decay=.015)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=((1-y.mean(0))/y.mean(0)).sqrt())
    for _ in range(145):
        optimizer.zero_grad()
        loss = loss_fn(net(torch.where(x > 1, x, torch.nn.functional.dropout(x, .18))), y)
        loss.backward()
        optimizer.step()
    return vocab, net.weight.detach().cpu().numpy().T, net.bias.detach().cpu().numpy()


def evaluate(net, ids, bodies, mode):
    vocab, w, b = net
    x = []
    for i in ids:
        title = CARDS[i]["name"] if mode == "title" else ""
        body = "" if title else bodies[i]
        if mode == "noisy":
            body = "".join(c for j,c in enumerate(body) if j % 10 != 4)
        x.append(vector(tokens(title, body), vocab))
    return (np.stack(x) @ w + b) >= 0


def metrics(y, p):
    tp = (p & y).sum(axis=0)
    count = p.sum(axis=0) + y.sum(axis=0)
    return dict(micro_f1=round(float(2*tp.sum()/max(1,count.sum())),4),
                exact=int(np.all(p == y, axis=1).sum()), n=len(y),
                by_label={v:round(float(2*t/max(1,n)),4)
                          for v,t,n in zip(LABELS.values(), tp, count)})


def main():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not RAW.exists():
        raise FileNotFoundError(f"請將 {DATA['source']} 的離線快照放到 {RAW}")
    bodies = samples(json.loads(RAW.read_text(encoding="utf8")))
    y = np.array([[k in r["tags"] for k in LABELS] for r in CARDS])
    # Keep related ranks, aliases and duplicate descriptions in the same fold.
    groups = [family(r["name"]) for r in CARDS]
    for body in set(bodies):
        indices = [i for i,b in enumerate(bodies) if b == body]
        if len(indices) > 1:
            merged = {groups[i] for i in indices}
            groups = [min(merged) if g in merged else g for g in groups]
    unique = sorted(set(groups))
    np.random.default_rng(SEED).shuffle(unique)
    folds = np.array([unique.index(g) % 5 for g in groups])
    preds = {s: np.zeros_like(y) for s in ("description", "noisy")}
    for f in range(5):
        train, test = np.where(folds != f)[0], np.where(folds == f)[0]
        assert not set(np.array(groups)[train]) & set(np.array(groups)[test])
        net = fit(train, bodies, device)
        for mode,p in preds.items():
            p[test] = evaluate(net, test, bodies, mode)
    result = dict(version=DATA["version"], seed=SEED, families=len(unique), folds=5,
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                  validation={k:metrics(y,p) for k,p in preds.items()})
    net = fit(range(len(y)), bodies, device)
    result["training_title_recall"] = metrics(y,evaluate(net, range(len(y)), bodies,"title"))
    vocab, w, b = net
    temp = MODEL.with_suffix(".tmp.npz")
    np.savez_compressed(temp, labels="".join(LABELS), version=DATA["version"],
                        vocab=list(vocab), w=w, bias=b)
    temp.replace(MODEL)
    errors = [dict(id=r["id"], title=r["name"], fold=int(folds[i]), actual=r["tags"],
                   predicted="".join(k for k,t in zip(LABELS,preds["description"][i]) if t))
              for i,r in enumerate(CARDS) if not (preds["description"][i] == y[i]).all()]
    for name, obj in (("metrics", result),("validation_errors",errors)):
        (OUT / (name + ".json")).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
