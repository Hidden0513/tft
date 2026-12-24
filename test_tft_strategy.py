import unittest
import tft_runtime
import numpy as np
from tft_board import BoardPlan
from tft_strategy import Guide,merged_stars,reserve


class StrategyTest(unittest.TestCase):
    def test_full_bench_shop_budget_from_stage_3_3(self):
        # 依 3-3 紀錄重建血條位置與商店，只模擬候補格和預算。
        points=[(410,696),(529,684),(649,708),(772,707),(890,690),
                (1011,685),(1128,693),(1258,712),(1370,685)]
        frame=np.zeros((1057,1920,3),np.uint8)
        for x,y in points+[(950,412)]:
            frame[y-2:y+3,x-31:x+31]=(0,228,0)
        plan=BoardPlan(0)
        plan.observe(frame,"3-3")
        self.assertEqual(plan.capacity,9)
        plan.known={410:"布郎姆",529:"斯溫",649:"卡特蓮娜",772:"古拉格斯",890:"卡桑帝"}
        plan.targets={"達瑞文","布郎姆","凱莎","古拉格斯","伊羅旖","吶兒","煞蜜拉"}
        shop=["古拉格斯","卡蜜兒","路西恩","睿娜妲．格萊斯克","凱莎"]
        def pick(gold):
            return plan.replaceable(frame,shop,gold-reserve("3-3",gold,63))
        self.assertIsNone(pick(51))
        self.assertEqual(pick(52),(649,756,"卡特蓮娜"))
        plan.roles[(950,412)]="卡特蓮娜"
        self.assertIsNone(pick(53))

    def test_economy(self):
        self.assertEqual(reserve("3-1",47,80),40)
        self.assertEqual(reserve("3-1",55,80,-4),50)
        self.assertEqual(reserve("3-1",55,80,4),40)
        self.assertEqual(reserve("4-3",55,11),0)

    def test_stars_and_slots(self):
        self.assertEqual(merged_stars([1]*9),[3])
        self.assertEqual(merged_stars([1,1,1,2,2]),[3])
        plan = BoardPlan(0)
        self.assertFalse(plan.can_fit("巴龍納什",3,[(1,1),(2,2)]))
        self.assertTrue(plan.can_fit("巴龍納什",4,[(1,1),(2,2)]))

    def test_guide(self):
        guide = Guide()
        guide.choose("婕莉菲艾")
        self.assertEqual(guide.position("婕莉",9),(3,0))
        self.assertGreater(guide.fit("聖光死神之刃","婕莉"),0)
        self.assertGreater(guide.fit("暴風之劍"),0)
        self.assertEqual(guide.augment("2-1",["其他","千刀萬剮"]),1)
        self.assertIsNone(guide.augment("4-2",["千刀萬剮"]))
        for name in guide.comps:
            guide.choose(name)
            guide.position("賈克斯",7)
            guide.fit("龍之爪")

    def test_obscured_shop(self):
        plan = BoardPlan(0)
        self.assertFalse(any(plan.shop(["C","P","B","1RIXZNKURO","T"])))
        self.assertEqual(plan.bad_shop,1)
        self.assertEqual(plan.shop(["妮可","","","",""])[0],"妮可")
        self.assertEqual(plan.bad_shop,0)

    def test_full_bench_and_orb(self):
        frame = np.zeros((1057,1920,3),np.uint8)
        frame[556:561,775:837]=(0,230,0)
        for x in range(375,1455,120):
            frame[705:710,x:x+62]=(0,220,0)
        plan = BoardPlan(0)
        plan.observe(frame)
        self.assertTrue(plan.blocked)
        plan.targets={"婕莉"}
        plan.known={406:"莉莉亞",526:"婕莉"}
        self.assertIsNone(plan.replaceable(frame,[],0))
        self.assertEqual(plan.replaceable(frame,[],0,True)[2],"莉莉亞")
        plan.known[646]="莉莉亞"
        self.assertIsNone(plan.replaceable(frame,[],0,True))
        frame[705:710,375:437]=0
        plan.observe(frame)
        self.assertTrue(plan.blocked)
        plan.observe(frame)
        self.assertFalse(plan.blocked)

    def test_sync_choko_meta_tier_sort_and_guard_tiebreak(self):
        import json
        import tempfile
        from pathlib import Path
        import sync_choko_meta
        import pc_tft_fly_v3_yolo as main

        mock_data = {
            "schema": "choko-lab/site@1",
            "patch": {"set": 19},
            "times": {"dataUpdatedAt": "2026-12-24T00:00:00Z", "dataStatus": "正式服 19.2"},
            "gamedata": {"champions": [
                {"key": "A", "zh": "伊莉絲", "nameStatus": "verified"},
                {"key": "B", "zh": "布郎姆", "nameStatus": "verified"},
                {"key": "C", "zh": "姬亞娜", "nameStatus": "verified"},
            ]},
            "comps": [
                {"id": "c1", "name": "C陣", "status": "ready", "tier": "C", "statsMeta": {"version": "19.2"},
                 "core": ["A", "B"], "boards": {"lv8": {"status": "ok", "units": [{"key": "A"}, {"key": "B"}]}}},
                {"id": "b1", "name": "B陣", "status": "ready", "tier": "B", "statsMeta": {"version": "19.2"},
                 "core": ["A", "B"], "boards": {"lv8": {"status": "ok", "units": [{"key": "A"}, {"key": "B"}]}}},
                {"id": "s1", "name": "S陣", "status": "ready", "tier": "S", "statsMeta": {"version": "19.2"},
                 "core": ["A", "B"], "boards": {"lv8": {"status": "ok", "units": [{"key": "A"}, {"key": "B"}]}}},
                {"id": "a1", "name": "A陣", "status": "ready", "tier": "A", "statsMeta": {"version": "19.2"},
                 "core": ["A", "B"], "boards": {"lv8": {"status": "ok", "units": [{"key": "A"}, {"key": "B"}]}}},
            ],
        }
        out, _ = sync_choko_meta.convert(mock_data)
        self.assertEqual([c["tier"] for c in out["comps"]], ["S", "A", "B", "C"])

        # 即使讀入未排序的外部 meta，ChokoMetaGuard 同分仍應鎖定較高階陣容
        unsorted_meta = {
            "meta_version": "test-unsorted",
            "comps": [
                {"name": "B陣", "tier": "B", "core": ["伊莉絲", "布郎姆"], "flex": []},
                {"name": "S陣", "tier": "S", "core": ["伊莉絲", "布郎姆"], "flex": []},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "meta.json"
            p.write_text(json.dumps(unsorted_meta, ensure_ascii=False), encoding="utf-8")
            guard = main.ChokoMetaGuard(p)
            guard.match_shop(["伊莉絲", "布郎姆", "", "", ""])
            self.assertEqual(guard.locked_idx, 1)
            self.assertIn("[S]", guard.active_comp_name)
