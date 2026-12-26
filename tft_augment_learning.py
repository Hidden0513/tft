"""Offline augment reader and event probes. No game, input or PPO dependencies."""
import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "augment_effects_s19.json"
MODEL = ROOT / "augment_reader_s19.npz"
DATA = json.loads(CATALOG.read_text(encoding="utf8"))
LABELS = DATA["labels"]


def clean(text):
    return re.sub(r"\s+|<[^>]+>", "", unicodedata.normalize("NFKC", text)).casefold()


def key(title):
    name = clean(title)
    name = re.sub(r"1i1$|i1i$", "iii", name)
    name = re.sub(r"1i$|i1$", "ii", name)
    return re.sub(r"(?<=[\u4e00-\u9fff])1\+$", "+", name)


INDEX = defaultdict(list)
for card in DATA["cards"]:
    INDEX[key(card["name"])].append(card)
for alias, target in DATA["aliases"].items():
    INDEX[key(alias)] = INDEX[key(target)]


def identify(title, body=""):
    candidates = INDEX.get(key(title), ())
    if len(candidates) == 1:
        return candidates[0]
    evidence = clean(body)
    hits = []
    for row in candidates:
        if row["id"] == "DA_Cloning":
            match = "英雄" in evidence and ("戰鬥" in evidence or "盤面" in evidence)
        elif row["id"] == "DA_Replication":
            match = "組件" in evidence
        elif row["id"].startswith("DA_VIPAccess"):
            cost = re.search(r"\d+", row["note"])[0]
            match = re.search(rf"(?<!\d){cost}金", evidence)
        elif row["id"].startswith("DA_TonsOfStats"):
            health = re.search(r"\d+", row["note"])[0]
            match = re.search(rf"(?<!\d){health}生命", evidence)
        else:
            match = False
        if match:
            hits.append(row)
    return hits[0] if len(hits) == 1 else None


# Shared phrases express related game mechanics, not a mapping from card IDs to labels.
# For example, buying XP and earning XP are both XP, but closing the shop is not a refresh.
CONCEPTS = (
    r"獲得(?:額外)?\d+金錢|掉落\d+金錢|偷取\d+金錢|產生金錢|及\d+金錢|[、與和]\d+金錢|利息|每回合.*金錢",
    r"經驗值",
    r"重抽|刷新",
    r"卸除器|道具|組件|神器|鐵砧|竊賊手套|格鬥手套|反曲弓|腰帶|暴風之劍|鎖子甲|女神之淚|巨型魔棒|鍋鏟|寶箱|重鑄器",
    r"徽章|特性|稜鏡任務|我方[a-z/]+英雄",
    r"\d[個位名](?:隨機)?(?:\d星)?\d費|複製體|複製裝置|複製器|獲得.*英雄|英雄變成|最強大|隊伍規模",
    r"物攻|魔攻|攻速|暴擊|傷害增幅|魔力回復|造成.*傷害|真實傷害",
    r"雙防提高|最大生命|增加\d+生命|獲得\d+生命|\d+雙防|續戰力|護盾|回復.*生命|吸血|治療|訓練假人|魔防|玩家生命",
    r"同一排|該排|第一排|前排|後排|後2排|相鄰友軍|格內|孤立|棋格|最靠近的英雄|位於衝撞區",
    r"降低一級|無法|不會獲得|失去|損失\d+金錢|雙倍玩家傷害|關閉|占用|但.*生命|永久變成|以\d+%生命開場|隊伍大小為1",
    r"隨機.*增幅裝置|下一件增幅裝置提高|擲.*骰|指令|作弊碼|隨機獎勵",
)


def tokens(title, body):
    # Keep title and description independent to test reading unseen descriptions.
    for prefix, text in (("t", key(title)), ("b", clean(body))):
        if not text:
            continue
        if prefix == "t":
            yield "=" + text
        if prefix == "b":
            for j, pattern in enumerate(CONCEPTS):
                if re.search(pattern, text):
                    yield "#" + str(j)
        chunks = re.findall(r"[a-z]+|[\u4e00-\u9fff]+", text)
        for chunk in chunks:
            for n in (1, 2, 3, 4):
                for i in range(len(chunk) - n + 1):
                    yield prefix + chunk[i:i+n]


def vector(words, vocab):
    x = np.zeros(len(vocab), np.float32)
    facts = []
    for word in words:
        if word in vocab:
            if word.startswith("#"):
                facts.append(vocab[word])
            else:
                x[vocab[word]] = 1
    x /= max(1., np.linalg.norm(x))
    x[facts] = 2
    return x


@lru_cache(maxsize=1)
def weights():
    with np.load(MODEL, allow_pickle=False) as m:
        if m["labels"].item() != "".join(LABELS) or m["version"].item() != DATA["version"]:
            raise ValueError("模型和效果表版本不符")
        return {s: i for i, s in enumerate(m["vocab"].tolist())}, m["w"], m["bias"]


def predict(title, body=""):
    vocab, w, bias = weights()
    x = vector(tokens(title, body), vocab)
    if not x.any():
        return {}
    logits = x @ w + bias
    return dict(zip(LABELS, (1 / (1 + np.exp(-logits))).tolist()))


def read_card(title, body=""):
    """Retain model predictions separately from manually checked effects."""
    row = identify(title, body)
    if row is None and key(title) in INDEX:
        return dict(card=None, predicted=[], verified=[])
    scores = predict(row["name"] if row else title, body)
    return dict(card=row, predicted=[LABELS[k] for k,v in scores.items() if v >= .5],
                verified=[LABELS[k] for k in row["tags"]] if row else [])


def dismantles_on_sale(title, kind, body=""):
    """The augment modifies dismantling, not whether a unit can be sold."""
    card = identify(title, body)
    if not card or kind not in ("成裝", "棋手道具", "徽章", "組件"):
        return None
    return card["name"] in ("回收再利用", "回收再利用+") and kind == "成裝"


# Incremental effects only, not a shop or combat simulator. A round, a player
# combat and a new stage are separate events. State is observed at that event.
GRANTS = {
    "思緒清晰": {}, "思緒雜亂": {"units": 4},
    "砸起來": {"gold": 3}, "砸起來+": {"gold": 4, "xp": 10},
    "耐心學習": {}, "大器晚成": {}, "升級！": {"xp": 8},
    "下載知識": {"xp": 20}, "下載知識II": {"xp": 30}, "銀湯匙": {"xp": 10},
    "時光跳躍": {}, "紀元": {"xp": 4, "rolls": 3}, "紀元+": {"xp": 8, "rolls": 3},
    "貿易核心": {"rolls": 16}, "抽好抽滿": {"rolls": 10},
    "交易之星": {"gold": 2}, "交易之星+": {"gold": 8},
    "耐心是美德": {"rolls": 5}, "掌握節拍": {}, "史詩重抽": {},
    "這次戰敗也在計算之中": {}, "精心製作": {},
    "投資+": {"gold": 26}, "投資++": {"gold": 45},
    "避險基金": {"gold": 22, "interest_cap": 10},
    "私房錢": {"gold": 3, "interest_cap": 0},
    "貪財": {"gold": 7}, "貪財+": {"gold": 13}, "天外橫財": {"gold": 7},
    "著眼未來": {"hp": -20}, "黃金蛋": {}, "詛咒之冠": {"capacity": 2},
    "雙生守衛": {}, "飛昇": {}, "不完全飛昇": {},
    "潛在火爐": {}, "活火爐": {"artifact_anvils": 1},
    "世界巡迴": {}, "回收再利用": {"items": 1}, "回收再利用+": {"items": 1},
    "地底寶藏III": {"components": 1}, "小型禮包": {"components": 2},
}
EVENTS = {"round", "stage", "combat_start", "combat_end", "buy_xp", "level", "craft", "formation", "time"}


def project(title, events=(), body=""):
    """Project selected mechanics on an explicitly supplied future trace.
    None means unsupported or missing observation. All rewards are conditional
    on surviving the trace. No passive income, defeat damage or auto-XP included.
    """
    row = identify(title, body)
    if row is None or row["name"] not in GRANTS:
        return None
    name = row["name"]
    out = defaultdict(int, GRANTS[name])
    rounds = battles = egg = 0
    if name == "時光跳躍":
        out["shop_locked"] = True
    if name == "詛咒之冠":
        out["loss_damage_multiplier"] = 2
    for event in events:
        e = event["event"]
        if e not in EVENTS:
            raise ValueError(e)
        if e == "combat_end":
            battles += 1
            if name in ("思緒清晰", "思緒雜亂"):
                if event.get("bench_count") is None:
                    return None
                if name == "思緒雜亂" and event.get("bench_capacity") is None:
                    return None
                target = 0 if name == "思緒清晰" else event["bench_capacity"]
                if event["bench_count"] == target:
                    out["xp"] += 3
            if name in ("砸起來", "砸起來+"):
                if event.get("non_consumables") is None:
                    return None
                if event["non_consumables"] == 0:
                    out["xp"] += 2
            if name in ("耐心學習", "掌握節拍", "這次戰敗也在計算之中", "黃金蛋"):
                if not isinstance(event.get("won"), bool):
                    return None
                won = event["won"]
                if name == "耐心學習":
                    out["xp"] += 2 if won else 3
                elif name == "掌握節拍" and won:
                    out["rolls"] += 1
                elif name == "這次戰敗也在計算之中" and not won:
                    out["rolls"] += 1
                    out["gold"] += 2
                elif name == "黃金蛋":
                    egg += int(won)
            if name == "著眼未來" and battles == 5:
                out["gold"] += 5
                out["four_cost_units"] += 3
            if ((name == "潛在火爐" and battles == 8) or
                    (name == "活火爐" and battles % 10 == 0)):
                out["artifact_anvils"] += 1
            if name == "世界巡迴" and battles % 7 == 0:
                out["item_anvils"] += 1
            if name in ("回收再利用", "回收再利用+") and battles == (4 if name.endswith("+") else 8):
                out["components"] += 1
        elif e == "round":
            rounds += 1
            if name == "貿易核心":
                out["rolls"] += 3
            if name in ("交易之星", "交易之星+"):
                out["rolls"] += 1
            if name == "耐心是美德":
                if not isinstance(event.get("bought_last_round"), bool):
                    return None
                out["rolls"] += int(not event["bought_last_round"])
            if name in ("投資+", "投資++"):
                if event.get("gold") is None:
                    return None
                out["rolls"] += min(3, max(0, (event["gold"] - 50) // 10))
            if name == "天外橫財":
                out["gold"] += 7
            if name == "時光跳躍" and rounds == 3:
                out.update(shop_locked=False, xp=32)
            if name == "地底寶藏III" and rounds <= 6:
                out["components"] += 1
            if name == "黃金蛋":
                egg += 1
        elif e == "stage":
            if name in ("紀元", "紀元+"):
                out["xp"] += GRANTS[name]["xp"]
                out["rolls"] += 3
            if name in ("貪財", "貪財+"):
                out["gold"] += 7
        elif e == "combat_start":
            if name == "私房錢":
                out["gold"] += 3
            if name == "大器晚成":
                out["xp"] += 2
        elif e == "buy_xp" and name == "升級！":
            out["xp"] += 2
        elif e == "level" and name == "史詩重抽":
            if event.get("level") is None:
                return None
            if event["level"] == 8:
                out["rolls"] = 20
        elif e == "craft" and name == "精心製作":
            out["rolls"] += 2
        elif e == "formation" and name == "雙生守衛":
            if event.get("front_count") is None:
                return None
            out["buffed_front"] = 2 if event["front_count"] == 2 else 0
        elif e == "time" and name in ("飛昇", "不完全飛昇"):
            if event.get("seconds") is None:
                return None
            out["amp_pct"] = (35 if name == "飛昇" else 20) if event["seconds"] >= 12 else 0
    if name == "黃金蛋":
        out["hatched"] = egg >= 11
    return dict(out)


def compare(cards, goal, events):
    """Offline single-objective experiment, not a valuation of an entire card.
    Require a comparable projection for all candidates and decline ties.
    """
    tag = {"xp": "X", "rolls": "R", "components": "I", "amp_pct": "O"}[goal]
    events = tuple(events)
    values = []
    for title, body in cards:
        effects = project(title, events, body)
        if effects is None:
            return None
        reading = read_card(title, body)
        value = effects.get(goal, 0)
        # Check learned category and independently annotated category before
        # using nonzero simulated payoffs. A model disagreement needs review.
        if value and (LABELS[tag] not in reading["predicted"] or LABELS[tag] not in reading["verified"]):
            return None
        values.append(value)
    if not values or values.count(max(values)) != 1 or max(values) <= 0:
        return None
    return cards[values.index(max(values))][0], values


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="離線查詢海克斯功能，不連接遊戲")
    parser.add_argument("title", help="海克斯名稱")
    parser.add_argument("--body", default="", help="卡片說明，用於分辨同名卡")
    args = parser.parse_args()
    reading = read_card(args.title, args.body)
    card = reading["card"]
    if card:
        print(card["name"], card["id"])
        print(card["note"])
        print("資料標籤", "、".join(reading["verified"]))
    else:
        print("同名卡需要說明文字才能確認" if key(args.title) in INDEX else "名稱未收錄")
    if reading["predicted"]:
        print("模型推測", "、".join(reading["predicted"]))
