"""Offline regression tests for loot, identity verification and read-only diagnostics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import pc_tft_fly_v3_yolo as game
from tft_board import BoardPlan, bench_slot
from tft_orbs import OrbDetector, crossing


class SwapDigestTests(unittest.TestCase):
    def test_unknown_swaps_are_separate_for_both_log_formats(self):
        from sre_digest import analyze_agent_log
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "swap.txt"
            log.write_text("\n".join(f"[棋盤] 2-7 ('SWAP', 642) 變化符合={result}" for result in (
                "True", "False", "None", "False 原因=兩格位置或棋名無法確認")), encoding="utf-8")
            report = analyze_agent_log(log)
        self.assertEqual(report["board_fails"], {"SWAP": 1})
        self.assertEqual(report["board_unknown"], {"SWAP": 2})


class OrbScaleTests(unittest.TestCase):
    def setUp(self):
        self.detector = OrbDetector()
        self.frame = np.full((1057, 1920, 3), 48, np.uint8)

    def test_large_and_regular_sizes_and_no_duplicate_centres(self):
        with np.load(Path(__file__).with_name("orb_model.npz")) as archive:
            refs = archive["refs"]
        for size in (76, 120, 160, 208):
            for im in refs:
                with self.subTest(size=size):
                    frame = self.frame.copy()
                    frame[400:400+size, 850:850+size] = cv2.resize(im, (size, size))
                    points = self.detector.find(frame)
                    self.assertEqual(len(points), 1)
                    x, y, corr = points[0]
                    self.assertGreaterEqual(corr, .62)
                    self.assertLess(abs(x*1920-850-size/2), 10)
                    self.assertLess(abs(y*1057-400-size/2), 10)
                    self.assertLess(abs(self.detector.sizes[points[0]]-size), 18)

    def test_hue_gradient_large_question_mark(self):
        with np.load(Path(__file__).with_name("orb_model.npz")) as archive:
            refs = archive["refs"]
        for size in (124, 160, 208):
            for sample in refs:
                frame = self.frame.copy()
                hsv = cv2.cvtColor(cv2.resize(sample, (size,size)), cv2.COLOR_BGR2HSV)
                hsv[:,:,0] = (hsv[:,:,0].astype(np.int32) + np.arange(size)*180//size) % 180
                frame[400:400+size,850:850+size] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                found = self.detector.find(frame)
                self.assertEqual(len(found), 1)
                x,y,score = found[0]
                self.assertLess(abs(x*1920-850-size/2), 12)
                self.assertLess(abs(y*1057-400-size/2), 12)
                self.assertGreaterEqual(score, .62)

    def test_reject_plain_ring_and_outside_arena(self):
        with np.load(Path(__file__).with_name("orb_model.npz")) as archive:
            self.frame[400:560, 50:210] = cv2.resize(archive["refs"][0], (160,160))
        cv2.circle(self.frame, (950, 500), 76, (200, 200, 200), 5)
        self.assertFalse(self.detector.find(self.frame))
        self.assertFalse(self.detector.sizes)

    def test_tilted_white_question_mark_at_right_edge(self):
        with np.load(Path(__file__).with_name("orb_model.npz")) as archive:
            ref = cv2.resize(archive["refs"][2],(72,72),interpolation=cv2.INTER_AREA)
        self.detector.w = np.zeros_like(self.detector.w)
        self.detector.b = -100.
        for angle in (-18,19):
            patch = cv2.warpAffine(ref,cv2.getRotationMatrix2D((35.5,35.5),angle,1.),(72,72))
            yy,xx = np.ogrid[-36:36,-36:36]
            patch[xx**2+yy**2 > 24**2] = (48,105,72)
            self.frame[478:550,1362:1434] = patch
            points = self.detector.find(self.frame)
            self.assertTrue(any(abs(x*1920-1398)<5 and abs(y*1057-514)<5 and score>=.75
                                for x,y,score in points))

    def test_two_translucent_white_orbs_survive_a_rejected_full_tile(self):
        with np.load(Path(__file__).with_name("orb_model.npz")) as archive:
            white = archive["refs"][2]
        targets = [(568,228,64),(920,466,72)]
        for x,y,size in targets:
            r = size//2
            patch = cv2.resize(white,(size,size),interpolation=cv2.INTER_AREA)
            yy,xx = np.ogrid[-r:r,-r:r]
            patch[xx**2+yy**2 > (.33*size)**2] = (48,105,72)
            self.frame[y-r:y+r,x-r:x+r] = patch
        self.detector.w = np.zeros_like(self.detector.w)
        self.detector.b = -100.
        points = self.detector.find(self.frame)
        self.assertEqual(len(points),2)
        for x,y,size in targets:
            self.assertTrue(any(abs(1920*u-x)<4 and abs(1057*v-y)<4 and score>=.75
                                for u,v,score in points))

    def test_retry_can_change_axis_and_respects_both_frames(self):
        target = (950/1920, 500/1057, .88)
        first = crossing(self.frame, target)
        initial = self.frame.copy()
        x,y = first[0]
        initial[y-62:y-57,x-30:x+30] = (0,220,0)
        self.assertTrue(game.orb_point_blocked(initial, (x, y)))
        for frame in (initial, self.frame):
            route = game.orb_route(frame, self.frame, target, True, crossing,
                                   alternatives=game.orb_crossings(frame, crossing, first))
            self.assertTrue(game.orb_segment_reaches(route, (950,500)))
            self.assertNotEqual(route, first)
            for point in route:
                self.assertFalse(game.orb_point_blocked(frame, point))

    def test_occupied_endpoints_do_not_allow_direct_click(self):
        ball = (950/1920, 500/1057, .88)
        with patch.object(game, "orb_point_blocked", return_value=True):
            result = game.orb_route(self.frame, self.frame, ball, True, crossing,
                                    alternatives=game.orb_crossings(self.frame, crossing))
        self.assertEqual(result, ())


class BoardActionTests(unittest.TestCase):
    def setUp(self):
        self.b = BoardPlan(0)
        self.source = (1238,572)
        self.dest = (1234,335)
        self.plan = ("POSITION", (1238,620), (1195,410), 0)
        self.b.roles[self.source] = "布郎姆"
        self.b.itemized.add(self.source)
        self.b.equipment_slots[self.source] = 2
        self.b.pending_pair = (6,self.source,"振奮盔甲")
        scenes = {"old":[self.source], "obscured":[], "new":[self.dest],
                  "occupied":[self.source,self.dest], "shifted":[(1238,585)]}
        self.enterContext(patch("tft_board.roster",side_effect=lambda f: (scenes[f],[(405,698)])))

    def test_bench_conflict_invalidates_old_identity_even_without_space(self):
        plan = ("BENCH", (405, 746), (1080, 635), 1)
        retry = Mock()
        for final, name in ((None, None), ("occupied", None), ("old", "卡爾瑟斯")):
            self.b.remember_unit((405, 698), "希格斯")
            with patch("tft_board.has_space", return_value=False):
                self.assertIsNone(self.b.verify_bench_frames(
                    plan, "old", ["old", "old"], inspect_slot=Mock(return_value="卡爾瑟斯"),
                    current=lambda: final, retry_drag=retry))
            self.assertEqual(self.b.known.get(405), name)
            self.assertEqual(self.b.roles, {self.source: "布郎姆"})
        retry.assert_not_called()

    def test_position_preflight_rejects_drift_or_occupied_destination(self):
        self.assertFalse(self.b.drag_ready(self.plan,"old","old"))
        self.assertTrue(self.b.drag_ready(self.plan,"old","shifted"))
        self.assertTrue(self.b.drag_ready(self.plan,"occupied","occupied"))

    def test_late_position_moves_all_caches_with_verified_final_frame(self):
        retry = Mock()
        ok = self.b.verify_position_frames(self.plan, "old", ["obscured"]*8+["new"]*2,
                                           current=lambda:"new", retry_drag=retry)
        self.assertTrue(ok)
        retry.assert_not_called()
        self.assertEqual(self.b.roles, {self.dest:"布郎姆"})
        self.assertEqual(self.b.itemized, {self.dest})
        self.assertEqual(self.b.equipment_slots, {self.dest:2})
        self.assertEqual(self.b.pending_pair[1], self.dest)

    def test_position_changed_stage_or_unstable_target_never_moves_cache(self):
        retry = Mock()
        for final in (None, "old", "obscured"):
            self.assertIsNone(self.b.verify_position_frames(
                self.plan,"old",["new","new"],current=lambda:final,retry_drag=retry))
        self.assertIsNone(self.b.verify_position_frames(
            self.plan,"old",["new","old","old"],current=lambda:"old",retry_drag=retry))
        self.assertEqual(self.b.roles, {self.source:"布郎姆"})
        self.assertEqual(self.b.equipment_slots, {self.source:2})
        retry.assert_not_called()

    def test_board_reader_shared_budget_and_short_stage_strip_only(self):
        reader = game.AugmentReader()
        tile = np.zeros((90,280,3),np.uint8)
        with patch.object(game.time,"monotonic",return_value=10.), \
                patch.object(reader,"_run",side_effect=[[],[],None]) as run:
            engine = reader.board_engine("3-2","cpu",lambda:True,25.)
            engine.stage_reader(tile)
            engine(tile)
            with self.assertRaises(game.MatchFrameExpired):
                engine.stage_reader(tile)
        first, shop, _ = run.call_args_list
        self.assertIs(first.args[0],game._read_isolated_ocr)
        self.assertIs(first.args[1][1],True)
        self.assertIs(shop.args[0],game._read_match_tile)
        self.assertEqual(first.args[4],16.)
        self.assertEqual(shop.args[4],16.)

    def test_failed_second_piece_cannot_start_a_different_pair_on_same_holder(self):
        b, p = self.b, self.source
        b.equipment_slots.clear()
        b.record_completed_item(p, "精進之矛")
        b.record_completed_item(p, "精進之矛")
        b.record_component(p, 1, True)
        b.pending_pair = (5, p, "鬼索的狂暴之刃")
        with patch.object(b, "components", return_value=[(8, (32,436)), (5, (32,489))]):
            plan = b.equip(None, [p])
            self.assertEqual(plan[3], (5, None, 1, "鬼索的狂暴之刃"))
            b.record_equip_failure(plan[2])
            b.equip_failed_targets.clear()
            b.recipes = [(8, 5, False, "寶石手套")]
            self.assertIsNone(b.equip(None, [p]))
            self.assertEqual(b.memory.lookup(p, True, "布郎姆").slots, 3)

    def test_equipment_cursor_mismatch_cancels_before_mouse_down(self):
        with patch.object(game,"user32") as user, patch.object(game.time,"sleep"):
            user.GetCursorPos.return_value = False
            self.assertFalse(game.drag_unit(32,436,964,634,check_cursor=True))
            user.mouse_event.assert_not_called()

    def test_equipment_interrupted_mid_drag_releases_mouse(self):
        with patch.object(game,"user32") as user, patch.object(game.time,"sleep"):
            user.GetCursorPos.return_value = True
            guard = Mock(side_effect=[True, True, True, False])
            self.assertFalse(game.drag_unit(0,0,964,634,guard=guard,check_cursor=True))
            self.assertEqual([call.args[0] for call in user.mouse_event.call_args_list],
                             [game.MOUSEEVENTF_LEFTDOWN, game.MOUSEEVENTF_LEFTUP])


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.b = BoardPlan(0)
        self.src = (642,684)
        self.dst = (672,384)
        self.slot = bench_slot(642)
        self.tile = (17,10)
        self.plan = ("SWAP", (642,731), (672,432), (self.dst,642,"納瑟斯","歐拉夫"))
        self.b.known[642] = "納瑟斯"
        self.b.roles[self.dst] = "歐拉夫"
        mock = patch("tft_board.roster", return_value=([self.dst],[self.src]))
        self.roster = mock.start()
        self.addCleanup(mock.stop)

    def test_slot_reuse_and_ghost_recovery(self):
        self.b.ghost_bench_slots.add(self.slot)
        self.b.bench_unknown_misses[self.slot] = 2
        self.b.inspected[self.slot] = "3-5"
        self.roster.return_value = ([self.dst],[(408,690)])
        self.b.observe(1, "3-5")
        self.assertNotIn(self.slot, self.b.ghost_bench_slots)
        self.assertFalse(self.b.known)
        self.assertEqual(self.b.next_inspection([self.src], "3-5"), self.src)

    def test_ocr_cooldown_does_not_follow_next_round(self):
        self.b.observe(1,"3-5")
        self.b.roles.clear()
        self.b.known.clear()
        self.b.board_unknown_misses[self.tile] = 2
        self.b.bench_unknown_misses[self.slot] = 2
        self.assertIsNone(self.b.next_inspection([self.src],"3-5"))
        self.assertIsNone(self.b.next_board_inspection([self.dst],"3-5"))
        self.b.observe(1,"3-6")
        self.assertEqual(self.b.next_inspection([self.src],"3-6"), self.src)
        self.assertEqual(self.b.next_board_inspection([self.dst],"3-6"), self.dst)

    def test_ambiguous_identity_is_not_copied(self):
        self.b.roles[(674,386)] = "希格斯"
        self.b.known[643] = "伊莉絲"
        self.b.observe(1,"3-5")
        self.assertEqual(self.b.roles, {})
        self.assertEqual(self.b.known, {})

    def test_verified_identity_replaces_drift_and_ghost(self):
        self.b.ghost_bench_slots.add(self.slot)
        self.b.bench_unknown_misses[self.slot] = 2
        self.b.remember_unit((645,690),"伊莉絲")
        self.assertEqual(self.b.known, {645:"伊莉絲"})
        self.assertNotIn(self.slot, self.b.ghost_bench_slots)
        self.assertNotIn(self.slot, self.b.bench_unknown_misses)

    def test_coloured_title_requires_complete_name_and_independent_mask_agreement(self):
        # 014937 4-5: the colour pass reads 贾克斯 at .76, grey drops the first glyph.
        panel = np.full((780,530,3),30,np.uint8)
        panel[339:354,303:379] = (0,170,0)
        panel[310:332,300:365:3] = (135,65,135)
        old = np.zeros_like(panel)
        lookup = {"賈克斯":"賈克斯","蓋倫":"蓋倫"}
        for name, score, expected in [("贾克斯",.93,"賈克斯"),("克斯",1,None),
                                      ("蓋倫",.99,None),("賈克斯",.85,None)]:
            with patch("tft_board.read_ocr",side_effect=[
                    [("贾克斯",None,.76)],[(name,None,score)]]) as read:
                self.assertEqual(self.b.inspect_title_strip(old,panel,None,lookup),expected)
                self.assertEqual(read.call_count,2)
                self.assertGreater(read.call_args.args[1].max(),200)
        with patch("tft_board.read_ocr") as read:
            self.assertIsNone(self.b.inspect_title_strip(panel,panel,None,lookup))
            read.assert_not_called()

    def test_swap_reads_both_fresh_titles_without_full_panel_ocr(self):
        before = np.zeros((1057, 1920, 3), np.uint8)
        detail = before.copy()
        panel = detail[32:812, 1390:]
        panel[:] = 35
        panel[339:354, 303:379] = (0, 170, 0)
        panel[307:336, 291:466] = 180
        engine = Mock(return_value=([], None))
        def title(name, score=.99):
            return [([[0, 0]] * 4, name, score)], None
        engine.unit_title_reader.side_effect = [title("納瑟斯"), title("歐拉夫"),
                                                title("希格斯"), title("歐拉夫")]
        def inspect(*args, **kwargs):
            return self.b.inspect_name(before, detail, engine, for_sale=True, swap_title=True)
        with patch("tft_board.visible_item_border", return_value=False):
            pair, reason = self.b.confirm_swap_pair(self.plan, 1, inspect, lambda: 2)
            self.assertEqual(pair, (self.dst, self.src), reason)
            pair, reason = self.b.confirm_swap_pair(self.plan, 1, inspect, lambda: 2)
            self.assertIsNone(pair)
            self.assertIn("希格斯", reason)
        self.assertEqual(engine.unit_title_reader.call_count, 4)
        engine.assert_not_called()
        engine.unit_title_reader.side_effect = [title("歐拉夫", .75)]
        self.assertIsNone(inspect())
        engine.assert_called_once()
        self.assertIsNone(self.b.inspect_name(detail, detail, engine, for_sale=True, swap_title=True))
        self.assertIsNone(self.b.inspect_name(before, detail, engine, for_sale=True))
        self.assertEqual(engine.unit_title_reader.call_count, 5)

    def test_missing_reserve_cancels_before_opening_field_panel(self):
        self.b.observed_stage = "2-2"
        read = Mock(return_value=None)
        pair,reason = self.b.confirm_swap_pair(self.plan,1,read,lambda:2)
        self.assertIsNone(pair)
        self.assertIn("場上未開啟",reason)
        read.assert_called_once()
        self.assertEqual(self.b.roles[self.dst],"歐拉夫")
        self.assertNotIn(642,self.b.known)
        self.assertEqual(self.b.swap_review,("2-2",self.dst,self.slot))

    def test_stale_target_cancels_and_repairs_identity(self):
        read = Mock(side_effect=["納瑟斯","希格斯"])
        pair, reason = self.b.confirm_swap_pair(self.plan, 1, read, lambda: 2)
        self.assertIsNone(pair)
        self.assertIn("希格斯",reason)
        self.assertEqual(self.b.roles, {self.dst:"希格斯"})

    def test_only_one_read_is_not_a_swap(self):
        retry = Mock()
        ok = self.b.verify_swap_frames(self.plan,[1,2],Mock(side_effect=["歐拉夫",None]),lambda: 3,
                                       retry_drag=retry, before=0)
        self.assertIsNone(ok)
        retry.assert_not_called()
        self.assertFalse(self.b.roles or self.b.known)

    def test_cancelled_preflight_recovers_unknown_without_replaying_swap(self):
        self.b.observed_stage="4-5"
        pair,_=self.b.confirm_swap_pair(self.plan,1,Mock(side_effect=["納瑟斯",None]),lambda:2)
        self.assertIsNone(pair)
        self.assertNotIn(self.dst,self.b.roles)
        self.assertEqual(self.b.swap_review,("4-5",self.dst,self.slot))
        read=Mock(return_value="歐拉夫")
        self.assertTrue(self.b.review_swap_slots(3,"4-5",read,lambda:4,[],1))
        self.assertEqual(self.b.roles[self.dst],"歐拉夫")
        self.assertIsNone(self.b.swap_review)
        self.assertTrue(self.b.swap_failed)
        read.assert_called_once()

    def test_lost_swap_only_refreshes_current_occupants_within_budget(self):
        self.b.swap_review = ("2-6",self.dst,self.slot)
        self.b.known.clear()
        self.b.roles.clear()
        used = []
        reader = Mock(side_effect=["納瑟斯","歐拉夫"])
        self.assertTrue(self.b.review_swap_slots(1,"2-7",reader,lambda:2,used,2))
        self.assertEqual(used,["FIELD_INFO","INSPECT"])
        self.assertEqual(self.b.known[642],"歐拉夫")
        self.assertEqual(self.b.roles[self.dst],"納瑟斯")
        self.assertFalse(self.b.review_swap_slots(1,"2-7",reader,lambda:2,used,2))
        self.assertEqual(reader.call_count,2)

    def test_visible_item_protects_unknown_gear_without_fabricating_an_item(self):
        frame=np.full((1057,1920,3),140,np.uint8)
        x,y=self.dst
        tile=frame[y+10:y+32,x-42:x-16]
        tile[:,:13]=60
        tile[:,[0,-1]]=0
        self.b.observe(frame,"4-6")
        self.assertIn(self.dst,self.b.visible_items)
        self.assertFalse(self.b.memory.lookup(self.dst,True,"歐拉夫").gear)
        tile[:]=140
        self.b.observe(frame,"4-6")
        self.assertNotIn(self.dst,self.b.visible_items)

    def test_lost_holder_cannot_be_swapped_as_naked_on_reidentification(self):
        self.b.observed_stage = "5-1"
        self.b.record_completed_item(self.dst,"史特拉克手套")
        self.b.record_completed_item(self.dst,"水銀兜帽")
        self.roster.return_value = ([(940,390)],[self.src])
        self.b.observe(1,"5-1")
        self.roster.return_value = ([self.dst],[self.src])
        self.b.observe(2,"5-2")
        pair,reason = self.b.confirm_swap_pair(
            self.plan,2,Mock(side_effect=["納瑟斯","歐拉夫"]),lambda:3)
        self.assertIsNone(pair)
        self.assertIn("持裝",reason)
        self.assertTrue(self.b._is_equip_blacklisted(self.dst))
        self.assertFalse(self.b.memory.lookup(self.dst,True,"歐拉夫").gear)
        self.b.remember_unit(self.dst,"剎雅",field=True)
        self.assertFalse(self.b._is_equip_blacklisted(self.dst))

    def test_lost_holder_guard_expires_after_recovery_round(self):
        self.b.gear_caution[self.dst] = ("歐拉夫","5-1")
        self.b.observed_stage = "5-1"
        self.b.observe(2,"5-2")
        self.assertTrue(self.b.missing_gear_evidence(self.dst,"歐拉夫"))
        self.b.observe(3,"5-3")
        self.assertFalse(self.b.missing_gear_evidence(self.dst,"歐拉夫"))

    def test_lost_swap_does_not_guess_or_replay_after_transition(self):
        self.b.swap_review = ("2-6",self.dst,self.slot)
        self.b.known.clear()
        self.b.roles.clear()
        reader = Mock(return_value="納瑟斯")
        self.assertTrue(self.b.review_swap_slots(1,"2-6",reader,lambda:None,[],1))
        self.assertEqual(reader.call_count,1)
        self.assertFalse(self.b.known or self.b.roles)
        self.assertIn((self.slot,*self.tile),self.b.swap_failed)

    def test_reopen_only_the_missing_label_after_verified_exchange(self):
        read = Mock(side_effect=["歐拉夫",None,"納瑟斯"])
        retry = Mock()
        self.assertTrue(self.b.verify_swap_frames(
            self.plan,[1,2],read,lambda: 3,retry_drag=retry,before=0,recheck_missing=True))
        self.assertEqual(read.call_count,3)
        self.assertTrue(read.call_args.kwargs["field"])
        self.assertEqual(self.b.roles[self.dst],"納瑟斯")
        self.assertEqual(self.b.known[642],"歐拉夫")
        retry.assert_not_called()

    def test_missing_swap_label_does_not_reopen_after_stage_change(self):
        read = Mock(side_effect=["歐拉夫",None])
        self.assertIsNone(self.b.verify_swap_frames(
            self.plan,[1,2],read,lambda: None,before=0,recheck_missing=True))
        self.assertEqual(read.call_count,2)
        self.assertFalse(self.b.roles or self.b.known)

    def test_recycled_slots_cannot_starve_the_last_slot(self):
        self.b.known.clear()
        bars = [(408+121*i,690) for i in range(9)]
        for i in range(9):
            pos = self.b.next_inspection(bars,str(i))
            self.assertEqual(pos,bars[i])
            self.b.remember_unit(pos,None)
        self.assertEqual(self.b.next_inspection(bars,"next"),bars[0])

    def test_item_visible_on_recovered_frame_vetoes_swap(self):
        self.roster.side_effect = lambda i: ([], []) if i == 2 else ([self.dst], [self.src])
        with patch("tft_board.visible_item_border",side_effect=lambda image,pos:image==4):
            pair,why=self.b.confirm_swap_pair(self.plan,1,Mock(side_effect=["納瑟斯","歐拉夫"]),
                                              iter([2,3,4]).__next__)
        self.assertIsNone(pair)
        self.assertIn("持裝",why)
        self.assertIn(self.dst,self.b.visible_items)

    def test_panel_closing_needs_two_recovered_frames(self):
        self.roster.side_effect = lambda i: ([], []) if i == 2 else ([self.dst], [self.src])
        for frames, allowed in [([2,3,4],True), ([2,None],False), ([2,3,None],False)]:
            read = Mock(side_effect=["納瑟斯", "歐拉夫"])
            result,_ = self.b.confirm_swap_pair(self.plan,1,read,iter(frames).__next__)
            self.assertEqual(result is not None, allowed)
            self.assertEqual(read.call_count, 2)

    def test_post_swap_recovery_cannot_cross_stage_or_change_slots(self):
        self.roster.side_effect = lambda i: (([], []) if i == 3 else
                                             ([self.dst], [(408,690)]) if i == 6 else
                                             ([self.dst], [self.src]))
        for last, expected in [(None,None),(6,None),(7,True)]:
            retry = Mock()
            result = self.b.verify_swap_frames(
                self.plan, [1,2,4,5], Mock(side_effect=["歐拉夫","納瑟斯"]),
                iter([3,last]).__next__, retry_drag=retry, before=0)
            self.assertIs(result, expected)
            retry.assert_not_called()

    def test_recorded_swap_drift_does_not_lose_identity(self):
        source, field = (401,673), (831,589)
        moved = (830,563), (407,699)
        self.b.roles = {field:"妮可"}
        self.b.known = {401:"馬爾札哈"}
        plan = ("SWAP",(401,720),(831,637),(field,401,"馬爾札哈","妮可"))
        self.roster.side_effect = lambda i: ([field],[source]) if not i else ([moved[0]],[moved[1]])
        read = Mock(side_effect=["妮可","馬爾札哈"])
        retry = Mock()
        self.assertTrue(self.b.verify_swap_frames(plan,[1,2],read,lambda:3,retry_drag=retry,before=0))
        self.assertEqual(self.b.roles,{moved[0]:"馬爾札哈"})
        self.assertEqual(self.b.known,{407:"妮可"})
        retry.assert_not_called()

    def test_logged_back_row_retry_keeps_both_units_and_adjusts_drop(self):
        for src,dst in [((768,690),(700,602)),((523,690),(964,606))]:
            a,b = game.swap_drag_points(src,dst)
            c,d = game.swap_drag_points(src,dst,retry=True)
            self.assertEqual(a,c)
            self.assertEqual(d,(dst[0],dst[1]+48))
            self.assertLess(d[1],b[1])
            self.assertLess(abs(b[1]-d[1]),32)

    def test_unchanged_hud_skips_reads_but_changed_regions_need_ocr(self):
        a = np.zeros((1057,1920,3),np.uint8)
        b = a.copy()
        with patch.object(game,"match_stage",return_value="2-7") as stage, \
                patch.object(game,"shop_visible",return_value=False) as shop:
            self.assertTrue(game.board_hud_matches(a,b,"2-7",None))
            stage.assert_not_called()
            shop.assert_not_called()
            b[10,800] = 255
            self.assertFalse(game.board_hud_matches(a,b,"3-1",None))
            b[900,320] = 255
            self.assertFalse(game.board_hud_matches(a,b,"2-7",None))
            shop.assert_called_once()

    def test_shop_not_confirmed_at_round_start_requires_live_read(self):
        a = np.zeros((1057,1920,3),np.uint8)
        with patch.object(game, "shop_visible", side_effect=[False, True]) as shop:
            self.assertFalse(game.board_hud_matches(a,a,"2-7",None,shop_confirmed=False))
            self.assertTrue(game.board_hud_matches(a,a,"2-7",None,shop_confirmed=False))
            self.assertEqual(shop.call_count, 2)

    def test_late_stability_and_both_names(self):
        self.roster.side_effect = lambda i: ([],[]) if 1 <= i <= 8 else ([self.dst],[self.src])
        ok = self.b.verify_swap_frames(self.plan,range(1,11),Mock(side_effect=["歐拉夫","納瑟斯"]),
                                       lambda: 11,before=0)
        self.assertTrue(ok)
        self.assertEqual(self.b.roles, {self.dst:"納瑟斯"})
        self.assertEqual(self.b.known, {642:"歐拉夫"})

    def test_interruption_stops_sampling_and_retry(self):
        read, retry = Mock(), Mock()
        self.assertIsNone(self.b.verify_swap_frames(self.plan,[1,None,2,3],read,lambda: 4,
                                                   retry_drag=retry,before=0))
        read.assert_not_called()
        retry.assert_not_called()

    def test_no_time_for_second_drag_keeps_confirmed_pair_for_one_round(self):
        self.b.observe(0,"4-7")
        read = Mock(side_effect=["納瑟斯","歐拉夫"])
        ok = self.b.verify_swap_frames(self.plan,[1,2],read,lambda:5,
                                       retry_drag=Mock(return_value=False),before=0)
        self.assertIs(ok,False)
        self.assertEqual(self.b.known[642],"納瑟斯")
        self.assertEqual(self.b.roles[self.dst],"歐拉夫")
        key=((self.slot,*self.tile),"納瑟斯","歐拉夫")
        self.b.observe(1,"5-1")
        self.assertIn(key,self.b.unchanged_swaps)
        self.b.observe(1,"5-2")
        self.assertNotIn(key,self.b.unchanged_swaps)

    def test_only_original_pair_can_retry_once(self):
        retry = Mock(return_value=[3,4])
        read = Mock(side_effect=["納瑟斯","歐拉夫","歐拉夫","納瑟斯"])
        ok = self.b.verify_swap_frames(self.plan,[1,2],read,lambda: 5,retry_drag=retry,before=0)
        self.assertTrue(ok)
        retry.assert_called_once_with(self.src,self.dst)

    def test_lock_source_clears_only_after_two_free_reads(self):
        bench = [(408+i*121,690) for i in range(9)]
        self.roster.return_value = ([self.dst],bench)
        self.b.observe(1,"3-5")
        self.assertIn("9格",self.b.blocked_reason)
        self.roster.return_value = ([self.dst],bench[:-1])
        self.b.observe(1,"3-5")
        self.assertTrue(self.b.blocked)
        self.b.observe(1,"3-5")
        self.assertFalse(self.b.blocked)
        self.assertFalse(self.b.blocked_reason)


class EconomyTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tft_live_bridge import LiveCommanderBridge
        from tft_ppo_brain import PPOBrain
        from tft_ppo_env import Shared, N_ACTIONS
        shared = Shared()
        with tempfile.TemporaryDirectory() as directory:
            cls.bridge = LiveCommanderBridge(ppo_brain=PPOBrain(shared.obs_dim, N_ACTIONS),
                                             ppo_path=Path(directory)/"isolated.pt",
                                             autonomous=True, device="cpu", think_mode=True)

    def decide(self, count, locked, *, gold=81, prep=True, allow_sell=True):
        b = BoardPlan(0)
        names = list(b.stats)
        b.known = {408+121*i:names[i] for i in range(count)}
        b.roles = {(500+100*i,420):names[10+i] for i in range(5)}
        b.blocked = locked
        self.bridge.on_stage_change("3-5", 47)
        result = self.bridge.decide_economy(
            b, np.zeros((4,4,3), np.uint8), names[20:25], gold, 5, [],
            board_positions=list(b.roles), bench_positions=[(x,690) for x in b.known],
            stage="3-5", hp=47, allow_sell=allow_sell, in_prep=prep)
        return result, self.bridge.economy_trace

    def test_observed_eight_and_logical_full_are_distinct(self):
        decision, trace = self.decide(8,True)
        self.assertIn("推演席位=8/9 判滿=True",trace)
        self.assertIn("滿席且不合星",trace)
        self.assertIn("刷新推演=",trace)
        self.assertIn("最高="+decision.act_code,trace)
        self.assertIn("WAIT=",trace)

    def test_full_and_sell_guard(self):
        _, trace = self.decide(9,True,allow_sell=False)
        self.assertIn("模擬無位",trace)
        self.assertIn("未允許賣出",trace)
        self.assertIn("可賣=0",trace)

    def test_no_stale_trace_for_combat_or_missing_gold(self):
        self.assertIn("候選分數",self.decide(5,False)[1])
        for kwargs in (dict(prep=False),dict(gold=None)):
            decision, trace = self.decide(5,False,**kwargs)
            self.assertEqual(trace,"")
            self.assertEqual(decision.act_code,"WAIT")
            self.assertIn("WAIT",decision.summary)
