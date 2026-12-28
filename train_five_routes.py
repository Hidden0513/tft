"""Compile the five requested S19 lines and fit level-dependent transition weights."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from sync_choko_meta import SOURCE_URL
from tft_board import KEY_TO_COMPONENT

NAMES = ("KDA姬亞娜", "葛汎", "古典", "迅捷凱爾", "兔牛")
OUTPUT = Path(__file__).with_name("five_routes_s19.json")


def fit(boards, prior):
    """Sample-weighted composition frequencies with a smoothed placement multiplier."""
    mass = Counter()
    total = 0.
    for row in boards:
        n = row["n"]
        # Shrink small groups toward neutral, never equate these data with causal lift.
        quality = max(.65, min(1.35, 1 + (4.5-row["avg"])*.2*n/(n+10)))
        w = n * quality
        total += w
        for name, star in row["units"]:
            mass[name] += w * (1 + .08*(star-1))
        for name, count in row["alt"]:
            mass[name] += .25 * w * min(1., count/n)
    if not total:
        return prior.copy()
    return {name: round(min(1., (mass[name]+5*prior.get(name, 0.))/(total+5)), 4)
            for name in sorted(set(mass) | set(prior))}


def compile_book(raw):
    d = json.loads(raw)
    if d["schema"] != "choko-lab/site@1" or d["patch"]["set"] != 19:
        raise ValueError("需要 S19 資料")
    game = d["gamedata"]
    zh = {x["key"]: x["zh"] for x in game["champions"] if x.get("nameStatus") == "verified"}
    costs = {x["key"]: x["cost"] for x in game["champions"]}
    recipes = {x["key"]: [KEY_TO_COMPONENT[k] for k in x["recipe"]]
               for x in game["items"] if len(x.get("recipe") or []) == 2
               and all(k in KEY_TO_COMPONENT for k in x["recipe"])}
    routes = []
    for name in NAMES:
        c, = [x for x in d["comps"] if x["name"] == name and not x.get("hidden")
              and x["status"] == "ready" and not x.get("conditional") and not x.get("required")]
        tr = c["trans"]
        if c["statsMeta"]["version"] != "19.2" or tr["borrowed"] or not tr["games"]:
            raise ValueError(f"需重新核對版本及過渡樣本 {name}")
        lv = c.get("rerollLevel") or 8
        if lv != (6 if name == NAMES[0] else 8) or costs[c["carrier"]] != (2 if lv == 6 else 4):
            raise ValueError(f"營運節奏已改變 {name}")
        carry, tank = c["carrier"], c["roles"]["tank"][0]
        boards = {}
        for key, b in c["boards"].items():
            if not b or b.get("status") != "ok" or not key.startswith("lv"):
                continue
            boards[key] = {"units": [{k: u[k] for k in ("key","pos","star","items") if k in u}
                                      for u in b["units"] if "key" in u]}
        lineups = {key[2:]: [zh[u["key"]] for u in b["units"]] for key,b in boards.items()}
        if not {zh[carry], zh[tank]} <= set(lineups[str(lv)]):
            raise ValueError(f"成型資料不完整 {name}")
        prior = {zh[x["k"]]: x["share"] for x in tr["units"]}
        levels = {}
        for phase in tr["levels"]:
            samples = [{"units": [[zh[k],star] for k,star in b["u"]],
                        "alt": [[zh[k],n] for k,n in b.get("alt",[])],
                        "n": b["n"], "avg": b["avg"]} for b in phase["boards"] if b["n"] > 0]
            levels[str(phase["lv"])] = dict(n=phase["n"], examples=samples,
                                              weights=fit(samples,prior), estimated=not bool(samples))
        if not all(str(i) in levels for i in range(3,7)):
            raise ValueError(f"缺過渡等級 {name}")
        top = [x["key"] for x in c["items"]["top"]]
        if not top or not all(k in recipes for k in top):
            raise ValueError(f"無法解析主輸出裝備 {name}")
        models = [{"key": x["key"], "bis": top if x["key"] == carry else x.get("bis", []),
                   "builds": [{"items": y["items"]} for y in x.get("builds",[])[:3]]}
                  for x in c["itemModel"]]
        routes.append(dict(name=name, id=c["id"], tier=c["tier"], target=lv, carry=zh[carry],
                           tank=zh[tank], core=[zh[k] for k in c["core"]],
                           games=tr["games"], stats=c["stats"], stats_games=c["statsMeta"]["games"],
                           levels=levels, prior=prior, lineups=lineups, recipes=[recipes[k] for k in top],
                           boards=boards, itemModel=models))
    return dict(schema=1, source=SOURCE_URL, updated=d["times"]["dataUpdatedAt"],
                sha256=hashlib.sha256(raw).hexdigest(), patch=tr["label"], routes=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=25) as response:
            raw = response.read()
    book = compile_book(raw)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(book,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    tmp.replace(args.output)
    print(book["updated"], [(r["name"],r["games"]) for r in book["routes"]])
