"""核對隨專案發佈的配裝資料與離線決策。"""
import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import tft_runtime
import numpy as np
from tft_board import BoardPlan
from tft_strategy import Guide, current_cards
from train_tft_items import features, labels


ROOT = Path(__file__).parent / "models"
ITEMS = ROOT / "items"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class ItemTests(unittest.TestCase):
    def setUp(self):
        data = read(ROOT / "guide.json")
        self.data = data
        mocked = patch("tft_strategy.source",return_value=data)
        mocked.start()
        self.addCleanup(mocked.stop)

    def test_owner_recommendation(self):
        self.assertEqual(labels({"builds":[{"items":["a"],"rank":-1,"owner":True}]},["a"]),{"a":1})

    def test_version_and_coverage(self):
        guide = Guide()
        report = read(ITEMS / "report.json")
        self.assertEqual(len(guide.cards),report["supported"]-len(report["backfilled"]))
        for name in report["unsupported"]+report["backfilled"]:
            self.assertEqual(guide.learned_fit("反曲弓",name),0)
        self.assertFalse(current_cards(dict(self.data,version="old")))

    def test_csv_and_weights(self):
        cards = read(ITEMS / "rankings.json")["cards"]
        units = {c["key"]:c for c in self.data["gamedata"]["champions"]}
        items = {i["key"]:i["zh"] for i in self.data["gamedata"]["items"]}
        self.assertEqual(set(units),set(cards))
        with (ITEMS/"champions.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["棋子"] for r in rows},{u["zh"] for u in units.values()})
        with np.load(ITEMS/"weights.npz",allow_pickle=False) as w:
            keys,traits,order = w["units"],w["traits"],w["items"]
            self.assertEqual(set(keys),set(units))
            for k,card in cards.items():
                for role,scores in card["scores"].items():
                    self.assertEqual(set(scores),set(order))
                    self.assertAlmostEqual(sum(scores.values()),1,delta=.00003)
                    top = [items[i] for i in list(scores)[:3]]
                    self.assertTrue(any(r["棋子"]==units[k]["zh"] and
                                        [r["推薦"+n] for n in "一二三"]==top for r in rows))
                    if role=="unknown":  # No empirical blend, so weights reproduce the full row.
                        x = np.array(features(units[k],role,keys,traits),dtype=np.float32)
                        hidden = np.maximum(0,w["0.weight"]@x+w["0.bias"])
                        logits = w["3.weight"]@hidden+w["3.bias"]
                        p = np.exp(logits-logits.max())
                        np.testing.assert_allclose(p/p.sum(),[scores[i] for i in order],atol=2e-6)

    def test_role_and_recipe(self):
        fit = Guide().learned_fit
        self.assertGreater(fit("石像鬼磐核","伊莉絲","魔攻坦克"),fit("石像鬼磐核","伊莉絲","魔攻法師"))
        self.assertEqual(fit("反曲弓","吶兒"),1)
        self.assertEqual(fit("反曲弓",None),0)

    def test_equipment_tiebreaker(self):
        plan = BoardPlan(0)
        plan.roles = {(600,560):"凱爾",(800,560):"尤娜拉"}
        plan.components = lambda frame:[(1,(32,330)),(2,(32,383))]
        self.assertEqual(plan.equip(None,list(plan.roles))[2],(800,608))
        plan.guide.fit = lambda item,name=None:int(name=="凱爾")
        self.assertEqual(plan.equip(None,list(plan.roles))[2],(600,608))
