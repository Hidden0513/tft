import unittest
import numpy as np

from tft_board import BoardPlan


class TestAnvilProbe(unittest.TestCase):
    def setUp(self):
        self.bp = BoardPlan(0)

    def test_probe_finds_occupied_non_champion_slot(self):
        frame = np.full((1057, 1920, 3), 42, dtype=np.uint8)
        # 在備戰第 4 格（slot=3, cx=408+121*3=771）放一顆明顯的鐵砧物件
        cx = 408 + 121 * 3
        frame[710:770, cx - 22:cx + 22] = (40, 185, 230)
        # 第 0 格當成已知英雄（有血條），應被排除
        bench = [(408, 700)]
        slots = self.bp.anvil_probe_slots(frame, bench, "4-1")
        self.assertTrue(slots)
        self.assertEqual(slots[0][0], 3)
        self.assertEqual(slots[0][1], cx)

    def test_is_anvil_tooltip_accepts_all_anvils_and_rejects_champs(self):
        for sample in ("組件鐵砧", "成裝鐵砧", "神器鐵砧", "輔助鐵砧", "出售以開啟軍械庫"):
            ok, _ = self.bp.is_anvil_tooltip([(sample, None, 0.92)])
            self.assertTrue(ok, f"應辨識為鐵砧：{sample}")

        # 英雄詳情絕不可誤判為鐵砧
        ok_champ, _ = self.bp.is_anvil_tooltip([("安妮", None, 0.95), ("出售", None, 0.90)])
        self.assertFalse(ok_champ)

        # 空白或無關文字應為 False
        ok_empty, _ = self.bp.is_anvil_tooltip([("戰鬥開始", None, 0.90)])
        self.assertFalse(ok_empty)


if __name__ == "__main__":
    unittest.main()