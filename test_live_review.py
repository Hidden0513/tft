"""離線測試，不擷取桌面、不送出鍵鼠。"""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import pc_tft_fly_v3_yolo as game
from sre_digest import analyze_agent_log
from tft_board import BoardPlan


class LiveReviewTests(unittest.TestCase):
    def test_record_contract_requires_mundo_prioritizes_distinct_carries_and_uses_no_slot(self):
        p=BoardPlan(0)
        info=p.classify_special_tooltip([("蒙多醫生的唱片合約",None,.95)])
        self.assertEqual(info["kind"],"contract")
        a,b,c=(1092,412),(1098,542),(1223,582)
        p.roles={b:"馬爾札哈",c:"希格斯"}
        self.assertIsNone(p.pick_special_target(info,[b,c]))
        p.roles[a]="蒙多醫生"
        for g in ("藍Buff","死亡之帽","鬼索的狂暴之刃"):
            p.record_completed_item(b,g)
        self.assertEqual(p.pick_special_target(info,[a,b,c]),b)
        p.recording_artists["馬爾札哈"]=b
        self.assertEqual(p.pick_special_target(info,[a,b,c]),c)
        self.assertIsNone(p.pick_special_target(info,[a,b]))
        self.assertEqual(p.equipment_slots[b],3)

    def test_contract_stack_requires_two_stable_decrements(self):
        p=BoardPlan(0)
        pos=(1098,542)
        p.roles={(1092,412):"蒙多醫生",pos:"馬爾札哈"}
        before,after,other=(np.zeros((1057,1920,3),np.uint8) for _ in range(3))
        def slots(frame):
            return [(277,(32,277),np.zeros(108)),(542,(32,542),
                    np.full(108,2 if frame is before else 1 if frame is after else 0))]
        with patch.object(p,"special_item_slots",side_effect=slots), \
             patch.object(p,"contract_count",side_effect=lambda sig:int(sig[0])), \
             patch.object(p,"components",return_value=[]), \
             patch("tft_board.roster",return_value=([pos],[(402,690)])):
            self.assertEqual(next(p.special_candidates(before,False))[3]["kind"],"contract")
            def check(frames):
                return p.verify_emblem_frames(pos,"蒙多醫生的唱片合約",542,before,frames,record_item=False)
            self.assertIsNone(check([after,None]))
            self.assertIsNone(check([after,other]))
            self.assertIs(check([after,after]),True)
            self.assertFalse(p.equipment_slots)

    def test_portal_is_permanent_equipment_for_identified_frontline(self):
        p = BoardPlan(0)
        def tooltip(title, score):
            return p.classify_special_tooltip([(title,None,score),("+150",None,.99),
                ("召喚1隻巨型虛空蟲，強度會隨階段提升。",None,.96)])
        info = tooltip("虛空之門",.96)
        self.assertEqual(info,dict(kind="equip",name="虛空之門",role="front"))
        weak = tooltip("虛空之門",.56)
        self.assertEqual(weak["kind"],"unknown")
        self.assertEqual(p.resolve_special_retry(weak,info),info)
        self.assertNotEqual(tooltip("獲得一道虛空之門",.99)["kind"],"equip")
        self.assertEqual(tooltip("重鑄器",.99)["kind"],"ignore")
        a,b,c,d = (600,430),(730,555),(850,380),(1050,410)
        p.roles = {a:"蓋倫",b:"悠咪",d:"納瑟斯"}
        p.equipment_slots[d] = 3
        self.assertEqual(p.pick_special_target(info,[b,c,d,a]),a)
        self.assertIsNone(p.pick_special_target(info,[b,c,d,a],exclude=[a]))
        p.record_completed_item(a,"虛空之門")
        self.assertIsNone(p.pick_special_target(info,[b,c,d,a]))

    def test_second_swap_leaves_time_for_both_postflight_names(self):
        self.assertTrue(game.swap_retry_fits(8.9,6))
        self.assertFalse(game.swap_retry_fits(9,None))
        self.assertFalse(game.swap_retry_fits(7,5))

    def test_clock_filters_late_starts_and_allows_finishing_recipe(self):
        frame = np.zeros((1057,1920,3),np.uint8)
        self.assertIsNone(game.short_countdown(frame,"4-1"))
        # Canonical 2-6 countdown, sampled as a binary mask.
        glyph = np.array([[int(c) for c in row] for row in (
            "01111111111","11111111110","11000001110","00000001110","00000001100",
            "00000011100","00000011000","00000111000","00000110000","00001110000",
            "00001110000","00001100000","00011100000","00011100000","00111100000"
        )],np.uint8)
        frame[10:25,1142:1153] = glyph[:,:,None]*210
        self.assertEqual(game.short_countdown(frame,"3-5"),7)
        self.assertIsNone(game.short_countdown(frame,"1-3"))
        frame[10:25,1135:1140] = 210
        self.assertIsNone(game.short_countdown(frame,"3-5"))
        self.assertFalse(game.board_time_short(("SWAP",),None))
        self.assertFalse(game.board_time_short(("SWAP",),9))
        self.assertTrue(game.board_time_short(("SWAP",),7))
        self.assertFalse(game.board_time_short(("SWAP",),5,pair_checked=True))
        self.assertTrue(game.board_time_short(("SWAP",),4,pair_checked=True))
        self.assertFalse(game.board_time_short(("BENCH",),3))
        self.assertTrue(game.board_time_short(("POSITION",),2))
        self.assertTrue(game.board_time_short(("EQUIP",None,None,(4,2)),4))
        self.assertFalse(game.board_time_short(("EQUIP",None,None,(2,None)),4))

    def test_clock_recognizes_white_zero_at_round_boundary(self):
        frame = np.zeros((1057,1920,3),np.uint8)
        rows = ("0000010000","0001111100","0011001110","0110000111","0110000111",
                "1110000011","1110000011","1110000011","1110000011","1110000011",
                "0110000011","0110000111","0111000110","0011111100","0001111000")
        frame[10:25,1143:1153] = np.array([[int(c) for c in row] for row in rows])[:,:,None]*225
        self.assertEqual(game.short_countdown(frame,"3-4"),0)
        self.assertTrue(game.board_time_short(("EQUIP",None,None,(2,None)),0))

    def test_swap_identity_matching_tolerates_vertical_bar_drift(self):
        from pc_tft_fly_v3_yolo import match_roster_slot
        self.assertEqual(match_roster_slot(963, 562, [(964, 590)], field=True), (964, 590))
        self.assertIsNone(match_roster_slot(963, 562, [(1030, 590)], field=True))

    def test_swap_verification_survives_one_transient_missing_frame(self):
        import tft_board
        plan = BoardPlan(0)
        plan.remember_unit((963, 562), "舊棋", field=True)
        plan.remember_unit((408, 690), "新棋")
        before = "before"
        after = "after"
        states = iter([
            ([(963, 562)], [(408, 690)]),
            None,
            ([(963, 562)], [(408, 690)]),
            ([(963, 562)], [(408, 690)]),
            ([(963, 562)], [(408, 690)]),
        ])
        def read(frame):
            if frame == before:
                return [(963, 562)], [(408, 690)]
            state = next(states)
            if state is None:
                return [], []
            return state
        with patch.object(tft_board, "roster", side_effect=read):
            result = plan.verify_swap_frames(
                ("SWAP", (408, 737), (963, 610), ((963, 562), 408, "新棋", "舊棋")),
                [after, after, after, after],
                inspect_slot=Mock(side_effect=["舊棋", "新棋"]),
                current=lambda: after,
                before=before,
            )
        self.assertTrue(result)

    def test_portal_over_slash_does_not_signal_an_open_slot(self):
        from tft_board import has_space
        f = np.zeros((1057,1920,3),np.uint8)
        f[235:300,900:1058] = (245,145,60)
        self.assertFalse(has_space(f))
        f[235:300,1080:1100] = (245,145,60)
        self.assertTrue(has_space(f))

    def test_counter_on_blood_bar_requires_rank_at_nominal_center(self):
        from tft_board import roster
        f = np.zeros((1057,1920,3),np.uint8)
        f[695:700,377:440] = (0,204,0)
        f[556:561,937:1006] = (0,220,0)
        f[543:557,1001:1006] = (0,210,0)
        self.assertEqual(roster(f)[0], [])
        for dx in (14,20):
            f[558:561,912+dx:914+dx] = (52,100,240)
        self.assertEqual(roster(f)[0], [(968,558)])
        f[552:556,937:1000] = 255
        self.assertEqual(roster(f)[0], [])

    def test_occupied_source_does_not_prove_deployment(self):
        import tft_board
        for seats,blue in ((8,False),(9,True)):
            plan = BoardPlan(0)
            plan.known[408] = "艾克"
            bench = [(408+i*121,690) for i in range(seats)]
            board = [(575,360)]
            after = (board+[(957,585)],bench)
            inspect = Mock(side_effect=["艾克","逆命"])
            with patch.object(tft_board,"roster",side_effect=[(board,bench),after,after]), \
                    patch.object(tft_board,"has_space",return_value=blue):
                result = plan.verify_bench_frames(
                    ("BENCH",(408,738),(957,635),1),object(),[1,2], inspect_slot=inspect)
            self.assertIsNone(result)
            inspect.assert_not_called()

    def test_wait_for_clear_release_and_ignore_static_target(self):
        self.assertFalse(game.carousel_entered(None,(.496,.614)))
        self.assertTrue(game.carousel_entered(None,(.554,.468)))
        def at(a):
            return (.5+.111*math.cos(a),.397+.132*math.sin(a),.8)
        old,now = [at(-.8),at(.5)], [at(-.8),at(.65)]
        self.assertEqual(game.rotating_candidates(old,now,.2),[now[1]])

    def test_report_only_one_consistent_inventory_addition(self):
        self.assertEqual(game.draft_inventory_gain([8,1],[[1,8,8],[8,1,8]]),8)
        self.assertIsNone(game.draft_inventory_gain([1],[[1,7],[1,8]]))
        self.assertIsNone(game.draft_inventory_gain([1],[[8,7],[8,7]]))
        self.assertIsNone(game.draft_inventory_gain([],[[7,8],[7,8]]))

    def test_full_bench_overflow_with_one_hidden_old_unit(self):
        slots = set(range(9))
        bench = [(408+i*121,690) for i in range(9)]
        old = [(563,580),(696,580)]
        prev = ("3-3",(slots,old,[]))
        data = game.draft_departure(prev,"3-3",slots,old[1:],[1],BoardPlan.same_tile)
        frames = [(old+[(832,580)],bench,None)]*2
        self.assertEqual(game.draft_new_unit(data[1],frames,BoardPlan.same_tile),(True,(832,580)))
        for stage,field in (("4-3",old[1:]),("3-3",[(900,580)])):
            next_data = game.draft_departure(prev,stage,slots,field,[1],BoardPlan.same_tile)
            self.assertEqual(next_data[1][1],tuple(field))
        self.assertIn("[1, 3]",game.carousel_receipt(slots-{0,2},slots,slots))

    def test_chest_relocated_in_tray_without_scanning_trait_names(self):
        plan = BoardPlan(0)
        luma = np.array([[80,45,55,46,112,129],[171,117,139,87,128,61],
                         [93,182,209,232,216,134],[33,68,86,162,211,163],
                         [46,38,44,106,82,112],[107,74,55,111,39,62]])
        tile = np.clip(luma[:,:,None] + [-49,-4,29],0,255).astype(np.uint8)
        image = np.zeros((1057,1920,3),np.uint8)
        icon = game.cv2.resize(tile,(30,30),interpolation=game.cv2.INTER_NEAREST)
        for y in (700,489):
            image.fill(0)
            image[y-15:y+15,17:47] = icon
            entry = next(plan.special_candidates(image, False))
            self.assertEqual((entry[0],entry[-1]["kind"]), (y,"chest"))
            image[y-15:y+15,17:47] = icon[::-1]
            self.assertFalse(plan.special_icon_at(image,y,entry[2]))
            self.assertFalse(any(plan.special_candidates(image,False)))

    def test_adaptive_chest_needs_specific_text_and_identified_recipient_with_room(self):
        p = BoardPlan(0)
        def label(text):
            return p.classify_special_tooltip([(text,None,.95)])
        info = label("裝備寶箱 賦予英雄一件最適合的道具")
        self.assertEqual(info["kind"],"chest")
        self.assertEqual(label("上鎖寶箱 生命值")["kind"],"unknown")
        self.assertEqual(label("裝備寶箱 重鑄器")["kind"],"ignore")
        self.assertEqual(label("情緒搖滾")["kind"],"unknown")
        a,b,c = (600,430),(730,555),(850,560)
        p.roles = {a:"蓋倫", b:"悠咪"}
        p.equipment_slots[a] = 3
        self.assertEqual(p.pick_special_target(info,[a,b,c]),b)
        p.equipment_slots[b] = 2
        p.reserve_chest_slot(b)
        self.assertIsNone(p.pick_special_target(info,[a,b,c]))
        self.assertEqual(p.memory.lookup(b,True,"悠咪").gear,())
        self.assertFalse(p.adaptive_chest(np.zeros(108)))

    def test_reroll_skips_unrelated_hp_strip_but_requires_changed_portraits_names_and_gold(self):
        before = np.zeros((720,1280,3),np.uint8)
        after = before.copy()
        after[620:680] = 150
        names = ["a"]*5
        def read(engine, tile):
            self.assertLess(tile.shape[0], 200)
            return "18" if tile.shape[1] < 90 else "b"
        with patch.object(game,"match_stage",return_value="2-3"), patch.object(game,"shop_visible",return_value=True), \
             patch.object(game,"extract_ocr_text",side_effect=read):
            self.assertEqual(game.verify_reroll_frames(before,[after,after],object(),"2-3",names,20),(True,18,1))
            self.assertEqual(game.verify_reroll_frames(before,[after,after],object(),"2-3",names,18),(True,18,3))
            self.assertFalse(game.verify_reroll_frames(before,[after,after],object(),"2-3",["a","a","b","b","b"],18)[0])
            self.assertFalse(game.verify_reroll_frames(before,[after],object(),"2-3",names,20)[0])
            self.assertFalse(game.verify_reroll_frames(before,[after,after],object(),"2-3",["b"]*5,20)[0])

    def test_two_stable_receipts_require_unchanged_old_units(self):
        board = [(600, 400), (800, 420)]
        bench = [(408, 690)]
        base = ({0}, board, [])
        def detect(a,b):
            return game.draft_new_unit(base, [a,b], BoardPlan.same_tile)
        new = board, bench + [(529, 690)], None
        overflow = board + [(960, 450)], bench, None
        self.assertEqual(detect(new, new), (False, (529,690)))
        self.assertEqual(detect(overflow, overflow), (True, (960,450)))
        self.assertIsNone(detect(new, overflow))
        self.assertIsNone(detect(new, (board[1:], new[1], None)))
        self.assertIsNone(detect(new, (board, bench + [(770,690)], None)))

    def test_reached_glove_is_not_overwritten_by_retarget_or_failed_read(self):
        track = game.DraftEvidence()
        target = (.397,.367,.6)
        track.clicked(target, .10, (8,True))
        self.assertFalse(track.arrive((.6,.4),.5,-2.8,[]))
        self.assertTrue(track.arrive((.409,.371),.9,-2.8,[]))
        track.clicked((.59,.33,.6),1.2,(2,True))
        self.assertFalse(track.arrive((.59,.33),2.,-.38,[]))
        track.clicked((.58,.48,.6),2.2,(None,False))
        self.assertEqual(track.reference(),(8,True))
        self.assertEqual(game.DraftEvidence().reference(),(None,False))

    def test_steel_anvil_at_third_slot_between_previous_sample_points(self):
        from tft_board import steel_anvil, _STEEL_PROFILE
        im = np.zeros((1057,1920,3),np.uint8)
        im[713:797,634:682] = game.cv2.resize(_STEEL_PROFILE, (48,84), interpolation=game.cv2.INTER_NEAREST)
        bars = [(408+121*i,689) for i in range(9) if i != 2]
        self.assertEqual(steel_anvil(im,bars),(656,750))
        self.assertIsNone(steel_anvil(im,bars+[(647,700)]))
        self.assertIsNone(steel_anvil(im,bars+bars[:1]))

    def test_field_bar_joined_to_grass_requires_border_and_star(self):
        import tft_board
        im = np.zeros((1057,1920,3), np.uint8)
        im[690:696,378:439] = (0,204,0)
        im[344:348,1233:1296] = (0,204,0)
        im[297:344,1233:1238] = (30,112,30)
        with patch.object(tft_board, "badge",return_value=1):
            self.assertEqual(tft_board.roster(im)[0],[(1264,346)])
            im[340:344,1240:1289] = 200
            self.assertFalse(tft_board.roster(im)[0])
        im[340:344,1240:1289] = 0
        self.assertFalse(tft_board.roster(im)[0])

    def test_low_memory_session_only_offloads_parent_ocr(self):
        with patch.object(game.torch.cuda,'get_device_properties',return_value=Mock(total_memory=8*1024**3)), \
             patch.object(game,'_augment_cpu_engine',return_value="parent") as cpu, \
             patch.object(game,'load_ocr_engine',return_value="independent"):
            self.assertEqual(game.session_parent_ocr("cuda:0","cuda",True),"parent")
            self.assertEqual(game.session_parent_ocr("cuda:0","cuda",False),"independent")
            cpu.assert_called_once()

    def test_trait_overlapping_special_tooltip_is_not_a_boost(self):
        p = BoardPlan(0)
        old = np.full((100,320,3),50,np.uint8)
        new = old.copy()
        new[10:30,180:275] = 190
        for scale in (1,1.5):
            static = [("情搖滾",np.array([[0,10],[90,30]])*scale,.94),
                      ("攻擊速度",np.array([[0,60],[90,80]])*scale,.95)]
            dynamic = [("裝備寶箱 賦予英雄一件最適合的道具",np.array([[180,10],[275,30]])*scale,.98)]
            self.assertEqual(p.new_tooltip_rows(old,new,static,scale),[])
            keep = p.new_tooltip_rows(old,new,static+dynamic,scale)
            self.assertEqual(p.classify_special_tooltip(keep)["kind"], "chest")


    def test_level_review_keeps_pending_shop_and_does_not_starve_loot(self):
        turns = game.ShopTurns()
        turns.pending = turns.after_level = True
        used = []
        self.assertFalse(turns.check_deploy(used, False, False))
        self.assertTrue(turns.check_deploy(used, False, True))
        self.assertTrue(turns.pending)
        self.assertFalse(turns.check_deploy(used, True, True))

    def test_crossing_reuses_mask_only_within_same_capture(self):
        import tft_orbs
        frame = np.zeros((1057,1920,3), np.uint8)
        prepare = Mock(wraps=tft_orbs.crossing_scene)
        route = game.orb_crossings(frame, tft_orbs.crossing, prepare=prepare)
        for img in (frame, frame, frame.copy()):
            self.assertEqual(route(img, (.5, .4, .9), (960,423)), tft_orbs.crossing(img, (.5, .4, .9)))
        self.assertEqual(prepare.call_count, 2)

    def test_hud_reuses_only_exact_same_round_pixels_until_expiry(self):
        reader = game.AugmentReader()
        safe = Mock(return_value=True)
        a = np.zeros((88,314,3),np.uint8)
        with patch.object(game.time,"monotonic",return_value=10.) as clock, \
                patch.object(game,"extract_ocr_text",side_effect=["妮可","路西恩","希格斯","拉克絲","","巴德"]) as ocr:
            engine = reader.match_engine("3-1","cuda",safe,25)
            self.assertEqual(engine.shop_title(3,a),"妮可")
            self.assertEqual(engine.shop_title(3,a.copy()),"妮可")
            self.assertEqual(ocr.call_count,1)
            a[0,0,0] = 1
            self.assertEqual(engine.shop_title(3,a),"路西恩")
            engine = reader.match_engine("3-2","cuda",safe,25)
            self.assertEqual(engine.shop_title(3,a),"希格斯")
            clock.return_value = 16.
            self.assertEqual(engine.shop_title(3,a),"拉克絲")
            self.assertEqual(engine.shop_title(2,a),"")
            self.assertEqual(engine.shop_title(2,a),"巴德")
            safe.return_value = False
            with self.assertRaises(game.MatchFrameExpired):
                engine.shop_title(2,a)
            safe.return_value = True
            clock.return_value = 25.
            with self.assertRaises(game.MatchFrameExpired):
                engine.shop_title(2,a)
            reader.close()
            self.assertFalse(reader.shop_titles)

    def test_own_green_bar_not_teal_opponent(self):
        frame = np.zeros((720,1280,3),np.uint8)
        frame[125:133,578:645] = (154,180,53)
        self.assertIsNone(game.tactician(frame))
        frame[401:409,574:642] = (55,180,71)
        player = game.tactician(frame)
        self.assertEqual(player, (608/1280,461/720))
        self.assertFalse(game.carousel_entered(None,player))
        frame[215:223,648:671] = (55,180,71)
        self.assertIsNone(game.tactician(frame))
        frame[401:409,574:642] = 0
        self.assertTrue(game.carousel_entered(None,game.tactician(frame)))

    def test_badge_fallback_requires_item_match_and_two_frames(self):
        def frame(x, flip=False):
            a = np.full((720,1280,3),150,np.uint8)
            tile = a[295:316,x:x+21]
            game.cv2.fillConvexPoly(tile,np.array([(0,0),(20,0),(20,15),(10,20),(0,15)],np.int32),(10,10,10))
            game.cv2.ellipse(tile,(10,9),(5,3),0,0,360,(88,90,60),-1)
            game.cv2.circle(tile,(10,9),2,(10,10,10),-1)
            a[320:341,x:x+21] = (30,40,240) if flip else (230,55,20)
            return a
        a,b = frame(626),frame(633)
        self.assertEqual(game.carousel_badge_pairs(a,a,.16),([],[]))
        old,new = game.carousel_badge_pairs(a,b,.16)
        self.assertEqual((len(old),len(new)),(1,1))
        self.assertIsNotNone(game.intercept(old,new,.16))
        self.assertEqual(game.carousel_badge_pairs(a,frame(633,True),.16),([],[]))
        self.assertEqual(game.carousel_badge_pairs(a,np.zeros_like(a),.16),([],[]))

    def test_return_ignores_blackout_and_waits_for_stable_field(self):
        frames = iter([9,10,10])
        bars = [(408+121*i,690) for i in range(1,9)]
        with patch.object(game.time,"sleep"):
            first,second,count = game.carousel_return_frames(
                0, frames.__next__, lambda:True, lambda n:([1]*n,bars), bool)
            self.assertEqual((first,second,count),(set(range(1,9)),set(range(1,9)),10))
            self.assertEqual(game.carousel_return_frames(
                0, frames.__next__, lambda:False, lambda n:([1]*n,bars), bool),(None,None,None))

    def test_tooltip_needs_bright_text_and_visible_bench_edge(self):
        frame = np.full((1057,1920,3),110,np.uint8)
        frame[660:800,635:1260] = 12
        self.assertFalse(game.bench_tooltip(frame))
        frame[690:765:7,690:1200:4] = 200
        self.assertTrue(game.bench_tooltip(frame))
        frame[680:800,380:560] = 0
        self.assertFalse(game.bench_tooltip(frame))

    def test_gold_anvil_requires_empty_slot_and_all_color_regions(self):
        frame = np.zeros((1057,1920,3),np.uint8)
        tile = frame[675:795,359:457]
        tile[25:53,18:32] = tile[25:53,64:79] = tile[66:84,30:54] = (95,177,230)
        tile[24:56,33:58] = (211,188,208)
        bars = [(408+121*i,690) for i in range(1,9)]
        self.assertIsNone(game.gold_anvil(frame,bars))
        tile[67:116,50:78] = (115,69,119)
        self.assertEqual(game.gold_anvil(frame,bars),(408,738))
        self.assertIsNone(game.gold_anvil(frame,bars+[(404,690)]))
        self.assertIsNone(game.gold_anvil(frame,bars+bars[:1]))
        tile[25:53,18:32] = 0
        self.assertIsNone(game.gold_anvil(frame,bars))

    def pair(self, cost, visible=(True, True)):
        frame = np.zeros((64, 64, 3), np.uint8)
        order = []
        now = [100.]
        def capture():
            order.append("capture")
            return frame
        def sleep(dt):
            now[0] += dt
        def predict(images):
            self.assertEqual(len(images), 2)
            order.append("predict")
            sleep(cost)
            return [[(.5,.529,.9)], [(.502,.529,.9)]]
        with patch.object(game, "time") as clock, patch.object(game, "carousel_visible", side_effect=visible), \
                patch.object(game, "ring_units", side_effect=lambda r, _: r):
            clock.monotonic.side_effect = lambda: now[0]
            clock.sleep.side_effect = sleep
            result = game.carousel_pair(capture, predict, lambda: True, None)
        return result, order

    def test_take_both_frames_before_inference(self):
        pair, order = self.pair(.20)
        self.assertEqual(order, ["capture", "capture", "predict"])
        self.assertAlmostEqual(pair[3], .16)
        self.assertIsNotNone(pair[7])

    def test_slow_inference_never_uses_expired_target(self):
        pair, _ = self.pair(1.73)
        self.assertAlmostEqual(pair[3], .16)
        self.assertIsNone(pair[7])

    def test_first_frame_ring_presence_does_not_fake_contact(self):
        with patch.object(game, "tactician", side_effect=[(.5,.53), None]):
            pair, _ = self.pair(.1)
        self.assertTrue(game.carousel_entered(pair[-1], pair[6]))
        self.assertIsNone(pair[6])
        self.assertFalse(game.carousel_contact_result((0., 0.), pair[6], pair[1], 1.1))
        self.assertFalse(game.carousel_entered(pair[-1], (.5,.72)))
        self.assertFalse(game.carousel_entered(None, None))

    def test_transition_cancels_before_inference(self):
        pair, order = self.pair(.1, (True, False))
        self.assertIsNone(pair)
        self.assertNotIn("predict", order)

    def test_contact_requires_recent_target_and_surviving_detections(self):
        track = (7., math.pi/2)
        outside = (.5,.7)
        others = [(.61,.397,.9)]
        self.assertTrue(game.carousel_contact_result(track, outside, others, 8.2))
        for player, units, stamp in [(None, others, 8.2), (outside, [], 8.2),
                                     (outside, others, 10.), (outside, others, 7.3),
                                     (outside, [(.5,.529,.9)], 8.2), ((.5,.5), others, 8.2)]:
            self.assertFalse(game.carousel_contact_result(track, player, units, stamp))
        self.assertIn("未確認", game.carousel_wait(["PICK_ABORT"]))
        self.assertNotIn("已完成", game.carousel_wait(["PICK_ABORT"]))
        self.assertEqual(game.carousel_wait(["CAROUSEL"]), "")

    def test_economy_stall_aborts_instead_of_returning_empty_ocr(self):
        reader = game.AugmentReader()
        reader.pool = Mock()
        pool = reader.pool
        job = pool.apply_async.return_value
        job.ready.return_value = False
        image = np.zeros((30,90,3), np.uint8)
        for remaining in (25., .35):
            reader.pool = pool
            now = [100.]
            with patch.object(game, "time") as clock:
                clock.monotonic.side_effect = lambda: now[0]
                job.wait.side_effect = lambda dt: now.__setitem__(0, now[0] + dt)
                engine = reader.economy_engine("4-3", "F_LEVEL", lambda: True, now[0]+remaining)
                with self.assertRaises(game.MatchFrameExpired):
                    game.read_ocr(engine, image)
            self.assertAlmostEqual(now[0], 100. + min(remaining,4.))
            self.assertIsNone(reader.pool)
            self.assertFalse(job.get.called)

    def test_economy_preserves_ocr_boxes_and_checks_control(self):
        reader = game.AugmentReader()
        box = np.array([[1,2],[5,8]])
        image = np.zeros((30,90,3), np.uint8)
        with patch.object(reader, "_run", return_value=[("42", box, .99)]):
            for safe in (True, False):
                engine = reader.economy_engine("3-2", "SHOP_3", lambda: safe, game.time.monotonic()+25)
                if not safe:
                    with self.assertRaises(game.MatchFrameExpired):
                        game.read_ocr(engine, image)
                    continue
                text, points, conf = game.read_ocr(engine, image)[0]
                self.assertEqual((text, conf), ("42", .99))
                np.testing.assert_array_equal(points, box)

    def test_level_strip_never_changes_subsequent_button_or_title_scale(self):
        engine = Mock()
        detector = engine.text_det
        detector.limit_type = "min"
        detector.limit_side_len = 736
        def read(ocr, image):
            self.assertIs(ocr, engine)
            self.assertEqual(detector.limit_side_len, 224)
            raise RuntimeError("OCR error")
        with patch.object(game, "_augment_cpu_engine", return_value=engine), \
                patch.object(game, "read_ocr", side_effect=read):
            with self.assertRaises(RuntimeError):
                game._read_level_tile(None)
        self.assertEqual(detector.limit_side_len, 736)

    def test_population_must_be_stable_and_account_for_double_slots(self):
        plan = BoardPlan(0)
        board = [(600,441), (720,441)]
        def gap(check):
            return game.verified_population_gap(plan, 3, board, check, [(408,690)])
        self.assertTrue(gap([(598,441), (721,441)]))
        self.assertFalse(gap([(600,441), (915,441)]))
        self.assertFalse(gap(board[:1]))
        plan.capacity = 9
        self.assertFalse(gap(board))
        plan.capacity = 1
        plan.stats = {"double": {"slots":2}}
        plan.roles = {board[0]: "double"}
        self.assertFalse(gap(board))

    def test_combat_survivor_does_not_trigger_buy_with_hidden_small_bench(self):
        plan = BoardPlan(0)
        survivor = [(960,440)]
        for level in (3,4):
            plan.capacity = 2
            self.assertFalse(game.verified_population_gap(plan,level,survivor,survivor,[]))
            self.assertFalse(game.economy_preparation(plan,level,survivor,[],False))
            self.assertTrue(game.economy_preparation(plan,level,survivor,[(406,690)],False))
        plan.capacity = 0
        self.assertTrue(game.economy_preparation(plan,3,survivor,[],True))
        self.assertTrue(game.economy_preparation(plan,1,survivor,[],False))
        self.assertFalse(game.economy_preparation(plan,3,survivor,[],False))

    def test_shop_read_consumes_burst_budget(self):
        self.assertFalse(game.burst_expired(0,8.69))
        self.assertFalse(game.burst_expired(2,6.9))
        self.assertTrue(game.burst_expired(2,8.69))

    def test_unconfirmed_orb_only_yields_after_retry_or_full_bench(self):
        for confirmed, attempts, blocked, pending in (
                (False,1,False,False), (True,1,False,True),
                (False,2,False,True), (False,1,True,True)):
            turns = game.ShopTurns()
            turns.picked_up("晶球", confirmed, attempts, blocked)
            self.assertEqual(turns.pending, pending)

    def test_digest_separates_clicks_from_candidate_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"sample.txt"
            sample = ("[選秀] 2-4 追蹤候選=4/3 間隔=1.17s\n"*2
                      + "[升等覆核] 3-6 結果=畫面已過期\n[海克斯覆核] 2-1 結果=通過\n")
            path.write_text(sample, encoding="utf8")
            res = analyze_agent_log(path)
            self.assertEqual(res["carousel"]["間隔超限"], 2)
            self.assertIn("無右鍵", res["issues"][0][1])
            self.assertEqual(res["checks"], {"升等覆核 畫面已過期":1})
            path.write_text(sample+"[選秀] 2-4 執行=CAROUSEL 右鍵=(480,501)\n", encoding="utf8")
            self.assertFalse(analyze_agent_log(path)["issues"])
