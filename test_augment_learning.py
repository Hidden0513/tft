"""Independent offline checks of title disambiguation, forecasts and goal comparisons."""
import unittest

from tft_augment_learning import (
    DATA, INDEX, GRANTS, compare, dismantles_on_sale, identify, key, predict, project, read_card,
)


def battle(**kwargs):
    return dict(event="combat_end", **kwargs)


def choices(*names):
    return [(s, "") for s in names]


class ReaderTests(unittest.TestCase):
    def test_data_integrity(self):
        self.assertEqual(len({c["id"] for c in DATA["cards"]}), 346)
        self.assertTrue(all(identify(s) for s in GRANTS))
        self.assertEqual(len(GRANTS), 42)
        self.assertEqual(sum(len(v)>1 for v in INDEX.values()), 4)

    def test_ambiguous(self):
        for title in ["複製", "盲盒", "盲盒II", "能力值大補包"]:
            self.assertIsNone(identify(title))
            self.assertFalse(read_card(title)["predicted"])
        self.assertEqual(identify("複製","戰鬥後獲得英雄的複製體")["id"], "DA_Cloning")
        self.assertEqual(identify("複製","選擇組件")["id"], "DA_Replication")
        self.assertIsNone(identify("複製","盤面英雄或組件"))
        self.assertIsNone(identify("盲盒","失去15金錢"))
        self.assertEqual(identify("盲盒Ⅱ","損失12金錢")["id"],"DA_VIPAccessIIPlus")
        self.assertEqual(identify("能力值大補包","88生命")["id"],"DA_TonsOfStatsII")

    def test_exact_names(self):
        self.assertEqual(identify("珠光蓮花I")["name"], "珠光蓮花")
        self.assertEqual(identify("珠光蓮花1I")["name"], "珠光蓮花II")
        self.assertIsNone(identify("珠光蓮花III"))
        self.assertIsNone(identify("獲得28金錢"))
        self.assertNotEqual(identify("投資+")["id"],identify("投資++")["id"])
        self.assertIsNone(identify("未讀到名稱","提供3經驗值"))

    def test_learned_text_features(self):
        for tag, text in [("X","若達標可得6經驗值"), ("R","額外獲得7次商店刷新"),
                          ("P","後排友軍獲得增益"), ("C","無法再出售單位")]:
            with self.subTest(text=text):
                self.assertGreaterEqual(predict("",text)[tag], .5)

    def test_learned_titles(self):
        bad = []
        for row in DATA["cards"]:
            if len(INDEX[key(row["name"])]) == 1:
                info = read_card(row["name"])
                if set(info["predicted"]) != set(info["verified"]):
                    bad.append(row["name"])
        self.assertEqual(bad, [])


class TraceTests(unittest.TestCase):
    def test_unknown_is_not_empty(self):
        self.assertIsNone(project("思緒清晰",[battle()]))
        self.assertIsNone(project("思緒雜亂",[battle(bench_count=8)]))
        self.assertIsNone(project("砸起來",[battle(bench_count=0)]))
        self.assertIsNone(project("耐心學習",[battle()]))
        self.assertIsNone(project("不存在"))
        self.assertIsNone(project("稜鏡票券"))  # no deterministic refund

    def test_bench_reversal(self):
        cards = choices("思緒清晰","思緒雜亂","耐心學習")
        for n, expected in [(0,("思緒清晰",[3,0,2])),(9,("思緒雜亂",[0,3,2])),
                            (3,("耐心學習",[0,0,2]))]:
            self.assertEqual(compare(cards,"xp",[battle(bench_count=n,bench_capacity=9,won=True)]),expected)
        self.assertIsNone(compare(cards,"xp",[battle(bench_count=0,bench_capacity=9,won=False)]))

    def test_items_separate_from_units(self):
        event = battle(bench_count=7,non_consumables=0)
        self.assertEqual(project("砸起來+",[event]), {"gold":4,"xp":12})
        self.assertEqual(project("砸起來+",[battle(bench_count=0,non_consumables=1)])["xp"],10)

    def test_interest_and_refresh_thresholds(self):
        self.assertEqual(project("私房錢",[{"event":"combat_start"}]*2),{"gold":9,"interest_cap":0})
        self.assertEqual(project("避險基金"),{"gold":22,"interest_cap":10})
        for gold, rolls in [(49,0),(50,0),(59,0),(60,1),(79,2),(80,3),(100,3)]:
            self.assertEqual(project("投資++",[dict(event="round",gold=gold)]),{"gold":45,"rolls":rolls})

    def test_change_goal_and_horizon(self):
        cards = choices("升級！","下載知識","貿易核心")
        buys = [dict(event="buy_xp")]*7
        self.assertEqual(compare(cards,"xp",[]),("下載知識",[8,20,0]))
        self.assertEqual(compare(cards,"xp",buys),("升級！",[22,20,0]))
        self.assertEqual(compare(cards,"rolls",buys+[dict(event="round")]*2),("貿易核心",[0,0,22]))
        self.assertIsNone(compare(choices("貿易核心","???"), "rolls",[]))

    def test_wins_and_losses(self):
        cards = choices("掌握節拍","這次戰敗也在計算之中","銀湯匙")
        self.assertEqual(compare(cards,"rolls",[battle(won=True)]),("掌握節拍",[1,0,0]))
        self.assertEqual(compare(cards,"rolls",[battle(won=False)]),("這次戰敗也在計算之中",[0,1,0]))
        self.assertEqual(project("耐心學習",[battle(won=False)])["xp"],3)

    def test_not_a_round_or_stage(self):
        self.assertEqual(project("紀元+",[battle(),dict(event="round")]),{"xp":8,"rolls":3})
        self.assertEqual(project("紀元+",[dict(event="stage")]),{"xp":16,"rolls":6})
        self.assertEqual(project("活火爐",[battle()]*20)["artifact_anvils"],3)
        self.assertNotIn("artifact_anvils",project("潛在火爐",[battle()]*7))
        self.assertEqual(project("潛在火爐",[battle()]*8)["artifact_anvils"],1)
        self.assertEqual(project("地底寶藏III",[dict(event="round")]*8)["components"],7)

    def test_delay_and_cost(self):
        self.assertEqual(project("著眼未來",[battle()]*4),{"hp":-20})
        self.assertEqual(project("著眼未來",[battle()]*5),{"hp":-20,"four_cost_units":3,"gold":5})
        self.assertEqual(project("詛咒之冠"),{"capacity":2,"loss_damage_multiplier":2})
        self.assertEqual(project("時光跳躍",[dict(event="round")]*2),{"shop_locked":True})
        self.assertEqual(project("時光跳躍",[dict(event="round")]*3),{"shop_locked":False,"xp":32})
        events = [dict(event="round"), battle(won=True)]*5
        self.assertFalse(project("黃金蛋",events)["hatched"])
        self.assertTrue(project("黃金蛋",events+[dict(event="round")])["hatched"])

    def test_formation_and_time(self):
        for n in (1,2,3):
            self.assertEqual(project("雙生守衛",[dict(event="formation",front_count=n)])["buffed_front"],
                             2 if n==2 else 0)
        self.assertEqual(project("飛昇",[dict(event="time",seconds=11.9)])["amp_pct"],0)
        self.assertEqual(project("飛昇",[dict(event="time",seconds=12)])["amp_pct"],35)

    def test_salvage_exceptions(self):
        for kind in ("組件","棋手道具","徽章"):
            self.assertFalse(dismantles_on_sale("回收再利用+",kind))
        self.assertTrue(dismantles_on_sale("回收再利用","成裝"))
        self.assertFalse(dismantles_on_sale("避險基金","成裝"))
        self.assertEqual(project("回收再利用+",[battle()]*4)["components"],1)
        self.assertNotIn("components",project("回收再利用",[battle()]*4))


if __name__ == "__main__":
    unittest.main()
