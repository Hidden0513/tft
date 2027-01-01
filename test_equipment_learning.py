from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import tft_equipment_learning as eq
from tft_board import BoardPlan
from tft_strategy import clean


class TestEquipmentLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.base = eq.initialize(Path(folder) / "test.bin").original

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.bin"
        self.path.write_bytes(self.base)
        self.board = b = BoardPlan(0)
        b.roles = {(700, 400): "伊莉絲", (850, 540): "吶兒"}
        b.observed_stage = "2-1"
        self.parts = [(k, (32, 277+i*53)) for i, k in enumerate([1, 2, 3, 4, 5, 6, 7, 8])]
        b.components = lambda frame: self.parts
        self.policy = b.equipment_learner = eq.EquipmentPolicy(self.path, np.random.default_rng(7))

    def choose(self):
        return self.board.equip(None, list(self.board.roles))

    def test_classical_substitutes_use_their_own_builds_before_row_or_policy(self):
        b = self.board
        b.guide.choose("古典")
        graves, tank, renata = (1145,335), (903,353), (565,561)
        b.roles = {graves:"葛雷夫", tank:"卡桑帝", renata:"睿娜妲．格萊斯克"}
        b.formation_coach = SimpleNamespace(primary={"carry":"燼", "tank":"瑟雷西"}, gear_impact=False)
        for pair, name, holder in [((6,2),"適性神盔",tank), ((4,7),"史特拉克手套",graves),
                                   ((4,8),"無盡之刃",graves), ((1,8),"最後耳語",graves)]:
            self.parts = [(pair[0],(32,330)),(pair[1],(32,383))]
            plan = self.choose()
            self.assertEqual((plan[2],plan[3][3]), ((holder[0],holder[1]+48),name))
            self.assertEqual(b.pick_special_target(dict(kind="equip", name=name),list(b.roles)), holder)
        self.assertEqual(b.gear_holders("適性神盔", [graves]), [])
        b.guide.choose("葛汎")
        for item in ("龍之爪","日炎斗篷","適性神盔"):
            self.assertEqual(b.gear_holders(item, [graves]), [])
        self.assertEqual(b.guide.holder_fit("史特拉克手套","葛雷夫"), 2)
        self.assertEqual(b.guide.holder_fit("適性神盔","葛雷夫"), 0)

    def test_defensive_fallback_does_not_force_items_onto_backliners(self):
        b = self.board
        b.guide.choose("古典")
        p, q = b.roles
        tank = (903,353)
        b.roles = {p:"睿娜妲．格萊斯克", q:"伊澤瑞爾", tank:"卡桑帝"}
        for item in ("石像鬼磐核", "保衛者之誓"):
            self.assertEqual(b.gear_holders(item,[p,q]), [])
            self.assertIsNone(b.pick_special_target(dict(kind="equip",name=item),[p,q]))
            self.assertEqual(b.gear_holders(item,[p,q,tank]), [tank])
        self.parts = [(3,(32,330)),(2,(32,383))]
        self.assertFalse(b.equip(None,[p,q]))

    def test_special_title_must_confirm_clipped_item(self):
        b = self.board
        def rows(name, prob=.96):
            return [(name,None,prob)]
        for fragment, title in (("賊手套","竊賊手套"),("無之力","無盡之力")):
            first = b.classify_special_tooltip(rows(fragment)+rows("攻擊速度"))
            self.assertEqual(first["kind"],"unknown")
            self.assertIs(b.special_from_title(first,rows(title,.7)),first)
            self.assertIs(b.special_from_title(first,rows("虛空之門")),first)
            self.assertEqual(b.special_from_title(first,rows(title))["kind"],"equip")
        for fragment, title in (("重器","重鑄器"),("平底","平底鍋")):
            first = b.classify_special_tooltip(rows(fragment))
            self.assertEqual(b.special_from_title(first,rows(title))["kind"],"ignore")
        self.assertEqual(b.classify_special_tooltip(rows("2")+rows("攻擊速度"))["kind"],"unknown")
        utility = b.classify_special_tooltip(rows("5")+rows("裝備拆卸器"))
        self.assertEqual((utility["kind"],utility["name"]),("ignore","裝備拆卸器"))

    def test_glove_retry_needs_complete_title_and_empty_holder(self):
        b = self.board
        clipped = b.classify_special_tooltip([("賊手套",None,.9)])
        retry = b.classify_special_tooltip([("竊賊手套",None,.91)])
        self.assertEqual(b.resolve_special_retry(clipped,retry)["kind"],"equip")
        for rows in ([("竊賊手套",None,.7)],[("說明",None,.9),("竊賊手套",None,.95)]):
            self.assertEqual(b.resolve_special_retry(clipped,b.classify_special_tooltip(rows))["kind"],"unknown")
        self.assertEqual(b.resolve_special_retry(dict(clipped,name="手套"),retry)["kind"],"unknown")
        p,q = b.roles
        b.equipment_slots[p] = 1
        self.assertEqual(b.pick_special_target(retry,[p,q]),q)

    def test_early_equipment_window_has_a_budget_and_rechecks_partner(self):
        from pc_tft_fly_v3_yolo import equipment_window
        b = self.board
        field = list(b.roles)
        self.assertTrue(equipment_window(b,None,field,[]))
        self.assertFalse(equipment_window(b,None,field,["EQUIP_WINDOW"]))
        self.parts = [(5,(32,330)),(3,(32,383))]
        self.assertFalse(equipment_window(b,None,field,[]))
        self.assertTrue(equipment_window(b,None,field,[],urgent=True))
        self.assertFalse(equipment_window(b,None,field,["EQUIP_WINDOW"],urgent=True))
        self.parts = [(8,(32,330))]
        self.assertFalse(equipment_window(b,None,field,[]))
        b.pending_pair = (8,field[0],"無盡之刃")
        self.assertTrue(equipment_window(b,None,field,["EQUIP_WINDOW","EQUIP"]))
        self.assertFalse(equipment_window(b,None,field,["EQUIP_WINDOW"]*2))
        self.assertFalse(equipment_window(b,None,field,["EQUIP"]*4))

    def test_pair_after_shop_can_start_before_slow_swap_without_selecting_holder(self):
        from pc_tft_fly_v3_yolo import equipment_window
        b = self.board
        field = list(b.roles)
        self.parts = [(1, (32,330)), (2, (32,383))]
        def ready(used=(), seconds=8):
            return equipment_window(b, None, field, used, shop_checked=True, seconds=seconds)
        self.assertFalse(equipment_window(b, None, field, []))
        self.assertTrue(ready())
        self.assertIsNone(b.pending_pair)
        self.assertIsNone(self.policy.pending)
        self.assertFalse(ready(seconds=5))
        self.assertFalse(ready(["EQUIP_WINDOW"]))
        self.assertFalse(ready(["EQUIP"]))
        self.parts = [(4, (32,330))]
        self.assertFalse(ready())
        self.parts.append((4, (32,383)))
        self.assertTrue(ready())
        b.equipment_slots = dict.fromkeys(field, 3)
        self.assertFalse(ready())
        b.equipment_slots.clear()
        b.pending_pair = (4, field[0], "死神之刃")
        self.assertTrue(ready(["EQUIP_WINDOW", "EQUIP"], seconds=3))

    def test_pandora_missing_piece_allows_other_holder_and_resumes_exact_pair(self):
        b = self.board
        a, tank = (700,400),(850,540)
        b.roles = {a:"葛雷夫", tank:"卡桑帝"}
        b.guide.choose("古典")
        b.record_component(a,4,True)
        b.pending_pair = (8,a,"無盡之刃")
        self.parts = [(3,(32,330)),(7,(32,383))]
        self.assertEqual(self.choose()[2], (850,588))
        self.assertIsNone(b.pending_pair)
        self.parts = [(8,(32,330))]
        b.roles[a] = "納瑟斯"
        self.assertIsNone(self.choose())
        b.roles[a] = "葛雷夫"
        self.assertEqual(self.choose()[3], (8,None,1,"無盡之刃"))
        self.assertEqual(b.pending_pair, (8,a,"無盡之刃"))

    def test_sunfire_waits_for_identified_melee_even_when_draven_is_in_front(self):
        b = self.board
        b.roles = {(1096, 380): "達瑞文", (850, 540): "柔依"}
        board = [*b.roles, (700, 390), (600, 415)]
        self.parts = [(3,(32,330)), (7,(32,383))]
        for learner in (self.policy, None):
            b.equipment_learner = learner
            self.assertIsNone(b.equip(None, board))
            b.roles[(700,390)] = "卡桑帝"
            plan = b.equip(None, board)
            self.assertEqual((plan[2],plan[3][3]), ((700,438),"日炎斗篷"))
            del b.roles[(700,390)]

    def test_completed_items_also_check_range_and_occupied_slots(self):
        b = self.board
        back, front = (1096, 380), (850, 540)
        b.roles = {back: "達瑞文", front: "卡桑帝"}
        for item in ("日炎斗篷","聖光日炎斗篷","均等法衣","離子星火"):
            info = dict(kind="equip",name=item,role="front")
            self.assertIsNone(b.pick_special_target(info,[back]))
            self.assertEqual(b.pick_special_target(info,[back,front]),front)
        b.equipment_slots[front] = 1
        self.assertIsNone(b.pick_special_target(dict(kind="equip",name="竊賊手套"),[front]))

    def verify_both(self):
        b = self.board
        first = self.choose()
        rng = np.random.default_rng(2)
        for i in range(2):
            plan = self.choose()
            self.assertEqual(plan[3][3], first[3][3])
            self.assertEqual(plan[2], first[2])
            before = rng.integers(0, 256, (800, 60, 3), dtype=np.uint8)
            after = before.copy()
            x, y = plan[1]
            after[y-15:y+15, x-15:x+15] = 0
            remaining = [part for part in self.parts if part[1] != plan[1]]
            def components(frame):
                return self.parts if frame is before else remaining
            with patch.object(b, "components", components), patch(
                    "tft_board.roster", return_value=(list(b.roles), [(900, 700)])):
                self.assertTrue(b.verify_equip_frames(plan, [after, after], before=before))
            self.parts = remaining
            self.assertEqual(len(self.policy.confirmed), i)
        self.assertIsNone(b.pending_pair)

    def test_export_and_recipes(self):
        b, p = self.board, self.policy
        self.assertEqual(len(p.defaults), 88)
        self.assertTrue(set(p.defaults) <= {v["key"] for v in b.stats.values()})
        self.assertEqual({b.guide.items[clean(t[3])]["key"] for t in b.recipes}, set(p.items))
        np.testing.assert_array_equal(p.state["student"].argmax(axis=1), p.state["teacher"].argmax(axis=1))
        with self.assertRaises(ValueError):
            eq.initial_state(b"unverified")
        with self.assertRaises(FileExistsError):
            eq.initialize(self.path)
        self.assertEqual(self.path.read_bytes(), self.base)

    def test_only_ranked_full_matches_update_the_student(self):
        bridge = SimpleNamespace(autonomous=True, active_brain="ppo",
                                 ppo_brain=SimpleNamespace(total_neurons=24576), ppo_learner=object())
        self.assertIsNotNone(eq.begin_match(bridge, True, False, self.path))
        self.assertIsNone(eq.begin_match(bridge, True, True, self.path))
        for path in (self.path, self.path.with_name("new.bin")):
            normal = eq.begin_match(bridge, False, False, path)
            self.assertTrue(normal.inference_only)
            normal.confirmed.append(None)
            self.assertFalse(normal.finish(1, .5))
        self.assertFalse(path.exists())
        self.assertEqual(self.path.read_bytes(), self.base)
        self.assertFalse(eq.begin_match(bridge, True, False, path).inference_only)
        self.assertTrue(path.exists())
        bridge.ppo_brain.total_neurons = 8192
        self.assertIsNone(eq.begin_match(bridge, True, False, self.path))
        bridge.ppo_brain.total_neurons = 24576
        bridge.autonomous = False
        self.assertIsNone(eq.begin_match(bridge, True, False, self.path))
        bridge.autonomous = True
        self.path.write_bytes(self.base[:-1])
        self.assertIsNone(eq.begin_match(bridge, True, False, self.path))
        self.path.write_bytes(self.base)
        with patch.object(eq, "SOURCE", "new patch"):
            self.assertIsNone(eq.begin_match(bridge, True, False, self.path))

    def test_recheck_reuses_sample_and_respects_exclusions(self):
        b, p = self.board, self.policy
        first = self.choose()
        pending = p.pending
        self.assertEqual(first, self.choose())
        self.assertIs(pending, p.pending)
        self.assertEqual(len(pending["sample"][3]), 28)
        b.record_equip_failure(first[2])
        self.assertNotEqual(first[2], self.choose()[2])
        b.equipment_slots = {pos: 3 for pos in b.roles}
        self.assertIsNone(self.choose())

    def test_unrecognized_and_no_samples_keep_original(self):
        b = self.board
        for name in ("法洛士", "未知"):
            b.roles = {(700, 400): name, (800, 540): "吶兒"}
            with patch.object(b, "equipment_learner", None):
                expected = self.choose()
            self.assertEqual(self.choose(), expected)
            self.assertIsNone(self.policy.pending)

    def test_no_alternatives_no_sample(self):
        self.parts = self.parts[:2]
        self.assertIsNotNone(self.choose())
        self.assertIsNone(self.policy.pending)
        self.assertFalse(self.policy.finish(1, .1))
        self.assertEqual(self.path.read_bytes(), self.base)

    def test_same_component_needs_two_and_strict_filters_still_apply(self):
        b = self.board
        self.parts = [(8, (32, 277))]
        self.assertIsNone(self.choose())
        self.parts.append((8, (32, 330)))
        self.assertEqual(self.choose()[3][:3], (8, 8, 2))
        with patch.object(b.guide, "fit", return_value=0), patch.object(b.guide, "comp", "test"):
            self.assertIsNone(b.equip(None, list(b.roles), strict=True))

    def test_failed_write_preserves_both_snapshots(self):
        self.verify_both()
        replace = eq.os.replace
        def disk_full(src, dst):
            if dst == self.path:
                raise OSError("disk full")
            replace(src, dst)
        with patch.object(eq.os, "replace", disk_full), self.assertRaises(OSError):
            self.policy.finish(1, .1)
        self.assertEqual(self.path.read_bytes(), self.base)
        self.assertEqual(self.path.with_suffix(".prev").read_bytes(), self.base)
        self.assertFalse(self.path.with_suffix(".lock").exists())

    def test_first_only_or_identity_change_is_not_credit(self):
        b, p = self.board, self.policy
        first = self.choose()
        pos = first[2][0], first[2][1]-48
        p.confirm(b, first, pos, False)
        self.assertFalse(p.confirmed)
        b.roles[pos] = "卡特蓮娜"
        _, need, _, item = first[3]
        p.confirm(b, ("EQUIP", (32, 330), first[2], (need, None, 1, item)), pos, True)
        self.assertFalse(p.finish(1, .2))
        self.assertEqual(self.path.read_bytes(), self.base)

    def test_clean_match_updates_once_and_preserves_previous(self):
        p = self.policy
        self.verify_both()
        rows, items, _, _, pick = p.confirmed[0]
        idx = rows[pick], items[pick]
        self.assertTrue(p.finish(1, 0.))
        self.assertFalse(p.finish(1, .1))
        new = eq.EquipmentPolicy(self.path)
        self.assertGreater(new.state["student"][idx], p.state["student"][idx])
        self.assertTrue(np.any(new.state["context"]))
        self.assertEqual((int(new.state["games"]), int(new.state["samples"])), (1, 1))
        self.assertLess(new.alpha, p.alpha)
        self.assertEqual(self.path.with_suffix(".prev").read_bytes(), self.base)

    def test_bad_placement_reduces_selected_weight(self):
        self.verify_both()
        rows, items, _, _, pick = self.policy.confirmed[0]
        idx = rows[pick], items[pick]
        self.assertTrue(self.policy.finish(8, .1))
        self.assertLess(eq.EquipmentPolicy(self.path).state["student"][idx], self.policy.state["student"][idx])

    def test_dirty_or_unsettled_no_update(self):
        self.verify_both()
        for rank, loss in ((3, None), (0, .1), (8, float("nan"))):
            p = eq.EquipmentPolicy(self.path)
            p.confirmed = self.policy.confirmed
            self.assertFalse(p.finish(rank, loss))
            self.assertFalse(p.finish(1, .1))
        self.assertEqual(self.path.read_bytes(), self.base)

    def test_stale_update_rejected(self):
        self.verify_both()
        self.path.write_bytes(b"other version")
        with self.assertRaises(RuntimeError):
            self.policy.finish(1, .1)
        self.assertEqual(self.path.read_bytes(), b"other version")
        self.assertFalse(self.path.with_suffix(".lock").exists())

    def test_zero_teacher_influence_after_fade(self):
        state = dict(self.policy.state, games=eq.FADE_GAMES, samples=eq.FADE_GAMES)
        distributions = []
        for teacher in (state["teacher"], -state["teacher"]):
            self.path.write_bytes(eq._encode(dict(state, teacher=teacher)))
            p = self.board.equipment_learner = eq.EquipmentPolicy(self.path)
            self.assertEqual(p.alpha, 0.)
            self.choose()
            distributions.append(p.pending["sample"][3])
        np.testing.assert_array_equal(*distributions)
