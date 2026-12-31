"""獨立版對局決策。只使用本機攻略、畫面讀值和已確認的操作。"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re

MAX_LEVEL_KEYS_PER_BURST = 4


@lru_cache(maxsize=1)
def source():
    path = Path(__file__).with_name("choko_s19_source.json")
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def clean(name):
    return re.sub(r"[\s·．.]", "", name).casefold()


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
        self.artifacts = {r["key"]:r["uses"] for r in data.get("artifacts19",{}).get("rows",[]) if r.get("uses")}
        self.comp = {}
        self.recommended = {}
        self.augments = {}
        # The active comp may have no entry for a temporary holder. Keep
        # per-champion evidence separate from comp-wide item popularity.
        self.holder_builds = {}
        self.holder_roles = {}
        for comp in self.comps.values():
            for model in comp.get("itemModel") or ():
                unit = model["key"]
                prefs = self.holder_builds.setdefault(unit, Counter())
                prefs.update(model.get("bis") or ())
                for build in (model.get("builds") or ())[:3]:
                    prefs.update(build.get("items") or ())
                role = model.get("role", "")
                if "坦" in role or "C" in role:
                    self.holder_roles.setdefault(unit, Counter())["坦" if "坦" in role else "C"] += 1
        self.global_augments = {}
        for comp in data.get("comps", []):
            for row in (comp.get("augPicks") or {}).get("rows", []):
                key = clean(row.get("name", ""))
                if not key:
                    continue
                sc = float(row.get("score", 0) or 0)
                st = row.get("stage")
                for bucket in ((st, key), (None, key)):
                    if sc > self.global_augments.get(bucket, -1e9):
                        self.global_augments[bucket] = sc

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

    def holder_fit(self, item, name):
        unit = self.champs.get(name, {}).get("key")
        base = item.removeprefix("聖光").removeprefix("光明")
        key = self.items.get(clean(base), {}).get("key")
        if not unit or not key:
            return 0
        if self.recommended.get(unit, {}).get(key):
            return 2
        return int(bool(self.holder_builds.get(unit, {}).get(key)))

    def holder_role(self, name):
        unit = self.champs.get(name, {}).get("key")
        counts = self.holder_roles.get(unit)
        return counts.most_common(1)[0][0] if counts else None

    def traits_of(self, name):
        c = self.champs.get(name) or {}
        raw = c.get("traits") or c.get("traitKeys") or []
        return [str(t) for t in raw if t]

    @staticmethod
    def _fuzzy_key(q, keys):
        if not q or len(q) < 3:
            return None

    def augment_reroll_slots(self, stage, labels):
        """回傳值得免費重抽的海克斯索引清單（保留已命中陣容或高分通用卡）。"""
        reroll = []
        if self.augments:
            stage_keys = [k for k, r in self.augments.items() if r.get("stage") == stage]
            for i, t in enumerate(labels):
                q = clean(t)
                row = self.augments.get(q)
                hit = bool(row and row.get("stage") == stage)
                if not hit and q:
                    hit = bool(self._fuzzy_key(q, stage_keys))
                if not hit:
                    reroll.append(i)
            return reroll

        # 尚未鎖陣：以全域海克斯池該階段第 60 百分位為保留門檻
        pool = {k: sc for (st, k), sc in self.global_augments.items() if st == stage}
        if not pool:
            pool = {k: sc for (st, k), sc in self.global_augments.items() if st is None}
        if not pool:
            return []
        vals = sorted(pool.values())
        threshold = vals[int(0.60 * (len(vals) - 1))]
        for i, t in enumerate(labels):
            q = clean(t)
            sc = pool.get(q)
            if sc is None and q:
                fk = self._fuzzy_key(q, pool.keys())
                if fk:
                    sc = pool[fk]
            if sc is None or sc < threshold:
                reroll.append(i)
        return reroll
        matches = []
        for k in keys:
            if abs(len(q) - len(k)) > 1:
                continue
            if len(q) == len(k):
                if sum(a != b for a, b in zip(q, k)) <= 1:
                    matches.append(k)
            else:
                s, l = (q, k) if len(q) < len(k) else (k, q)
                i = j = diff = 0
                while i < len(s) and j < len(l):
                    if s[i] == l[j]:
                        i += 1
                        j += 1
                    else:
                        diff += 1
                        if diff > 1:
                            break
                        j += 1
                if diff <= 1:
                    matches.append(k)
        return matches[0] if len(matches) == 1 else None

    def augment(self, stage, labels, *, fallback=False):
        hits = [(row.get("score", 0), i) for i, t in enumerate(labels)
                if (row := self.augments.get(clean(t))) and row.get("stage") == stage]
        if hits or not fallback:
            return max(hits)[1] if hits else None
        stage_keys = [k for k, r in self.augments.items() if r.get("stage") == stage]
        for i, t in enumerate(labels):
            fk = self._fuzzy_key(clean(t), stage_keys)
            if fk:
                hits.append((self.augments[fk].get("score", 0), i))
        if hits:
            return max(hits)[1]
        for target_stage in (stage, None):
            pool = {k: sc for (st, k), sc in self.global_augments.items() if st == target_stage}
            for i, t in enumerate(labels):
                q = clean(t)
                if q in pool:
                    hits.append((pool[q], i))
                else:
                    fk = self._fuzzy_key(q, pool.keys())
                    if fk:
                        hits.append((pool[fk], i))
            if hits:
                return max(hits)[1]
        return None
