"""獨立版對局決策。只使用本機攻略、畫面讀值和已確認的操作。"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re


@lru_cache(maxsize=1)
def source():
    path = Path(__file__).with_name("choko_s19_source.json")
    if not path.exists():
        path = path.parent / "models" / "guide.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def clean(name):
    return re.sub(r"[\s·．.]", "", name).casefold()


def current_cards(data):
    path = Path(__file__).parent / "models" / "items" / "rankings.json"
    try:
        model = json.loads(path.read_text(encoding="utf8"))
        stamp, patch = model["updated"], model["patch"]
        if "times" in data:
            if stamp != data["times"]["dataUpdatedAt"] or "正式服 "+patch not in data["times"]["dataStatus"]:
                return {}
        elif not data.get("version","").startswith(f"choko-s19-{patch}-{stamp}-"):
            return {}
        return {k:v for k,v in model["cards"].items() if v["samples"] and v["versions"]==patch}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def reserve(stage, gold, hp, streak=0):
    """依可保留的十元級距與血量決定預算。連勝留補強彈性，連敗保本金。"""
    if gold is None or gold<0:
        return 0
    if stage.startswith("1-") or (hp is not None and hp<=25):
        return 0
    bank = min(gold//10*10,50)
    if hp is not None and hp<=40:
        return max(0,bank-20)
    if streak>=3:
        return max(0,bank-10)
    if streak<=-3:
        return bank
    return min(bank, 30 if stage.startswith("2-") else 50)


def merged_stars(stars):
    """一般棋子三合一，僅對已識別的相同棋子計算。"""
    n = Counter(stars)
    for star in (1,2):
        combined,n[star] = divmod(n[star],3)
        n[star+1] += combined
    return sorted(n.elements())


class Guide:
    def __init__(self):
        data = source()
        game = data.get("gamedata",{})
        self.champs = {c["zh"]:c for c in game.get("champions",[])}
        self.items = {clean(i["zh"]):i for group in ("components","items","extraItems")
                      for i in game.get(group,[]) if i.get("zh")}
        self.comps = {c["name"]:c for c in data.get("comps",[])}
        self.cards = current_cards(data)
        self.artifacts = {r["key"]:r["uses"] for r in data.get("artifacts19",{}).get("rows",[]) if r.get("uses")}
        self.comp = {}
        self.recommended = {}
        self.augments = {}

    def choose(self,name):
        if self.comp.get("name")==name:
            return
        self.comp = self.comps.get(name,{})
        self.recommended.clear()
        for model in self.comp.get("itemModel") or []:
            wanted = Counter(model.get("bis") or [])
            for build in (model.get("builds") or [])[:3]:
                wanted.update(build.get("items",[]))
            self.recommended[model["key"]] = wanted
        self.augments = {clean(a["name"]):a for a in (self.comp.get("augPicks") or {}).get("rows",[])}

    def position(self,name,level):
        key = self.champs.get(name,{}).get("key")
        if not key or not level:
            return
        options = []
        for tag,board in (self.comp.get("boards") or {}).items():
            if not board or not re.fullmatch(r"lv\d+",tag):
                continue
            for unit in board.get("units",[]):
                if unit.get("key")==key and len(unit.get("pos") or [])==2:
                    row,col = unit["pos"]
                    if row in range(4) and col in range(7):
                        options.append((abs(int(tag[2:])-level),row,col))
        if options:
            _,row,col = min(options)
            return row,col

    def fit(self,item,name=None):
        entry = self.items.get(clean(item))
        if not entry or not self.comp:
            return 0
        key = entry["key"]
        unit = self.champs.get(name,{}).get("key")
        if entry.get("kind")=="artifact":
            return max((4 for u in self.artifacts.get(key,[]) if u["c"]==self.comp["id"]
                        and (not unit or u["h"]==unit)),default=0)
        if entry.get("kind")=="radiant":
            base = self.items.get(clean(item.removeprefix("聖光")))
            key = base["key"] if base else key.removesuffix("Radiant").rstrip("_")
        wanted = [self.recommended.get(unit,{})] if unit else list(self.recommended.values())
        if entry.get("kind")=="component" or entry in source().get("gamedata",{}).get("components",[]):
            return max((prefs.get(i["key"],0) for i in self.items.values() if key in (i.get("recipe") or [])
                        for prefs in wanted),default=0)
        return max((prefs.get(key,0) for prefs in wanted),default=0)

    def learned_fit(self,item,name,label=""):
        """同陣容分數下，依相對於該棋子首選裝備的分數排序。"""
        key = self.champs.get(name,{}).get("key")
        card = self.cards.get(key)
        entry = self.items.get(clean(item))
        if not card or not entry:
            return 0.
        if not label:
            label = next((m.get("role","") for m in self.comp.get("itemModel") or []
                          if m["key"]==key),"")
        role = ("tank" if "坦" in label else "carry") if label else card["default"]
        scores = card["scores"].get(role,{})
        best = max(scores.values(),default=0)
        if not best:
            return 0.
        if entry.get("kind")=="radiant":
            entry = self.items.get(clean(item.removeprefix("聖光")),entry)
        item_key = entry["key"]
        if entry.get("kind")=="component" or entry in source()["gamedata"]["components"]:
            return max((scores.get(i["key"],0) for i in self.items.values()
                        if item_key in (i.get("recipe") or [])),default=0)/best
        return scores.get(item_key,0)/best

    def augment(self,stage,labels):
        hits = [(row.get("score",0),i) for i,t in enumerate(labels)
                if (row:=self.augments.get(clean(t))) and row.get("stage")==stage]
        return max(hits)[1] if hits else None
