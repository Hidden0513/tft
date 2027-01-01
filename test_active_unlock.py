import unittest

from tft_evaluator import GameState, UnitState as U
from tft_five_routes import FiveCoach
from tft_ppo_env import Shared
from tft_unlock_hud import (progress, LiveObjectives, locked_portraits, champion_panel,
                            read_portrait, confirm_portraits)
from unittest.mock import Mock, patch
import numpy as np
from tft_unlocks import UnlockTracker


class ActiveUnlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Shared().catalog

    def setUp(self):
        self.t = UnlockTracker(self.cat)

    def panel(self, label, lines, title_score=.99):
        rows = [(s,None,.99 if i else title_score) for i,s in enumerate(lines)]
        with patch("tft_unlock_hud.read_ocr",return_value=rows):
            return read_portrait(None,None,label,diagnostic=True)

    def test_overnight_weak_title_needs_exact_objective_and_agreement(self):
        # 032601 lines 746 and 3709. The 014937 2-3 portrait pair reads 凱爾 at .75.
        kayle = ["凱爾","魔攻射手","殺五社","迅捷先鋒","門中：","需達等級：7",
                 "4名不同的殺五社或迅捷先鋒英雄。","2/4"]
        vayne = ["物攻射手","搖滾樂","炫技射手","門中：","需達等級：7",
                 "5個不重複星等的搖滾樂或炫技射","手。","1/5"]
        for label, lines, score, expected in [("迅捷先鋒",kayle,.75,{"Kayle":2}),
                                                ("搖滾",vayne,.99,{"Vayne":1})]:
            a = self.panel(label,lines,score)
            self.assertEqual(confirm_portraits(self.t,7,"3-2",a,a),(expected,"not_met"))
            for bad in (lines[:-1],lines[:4]+lines[-1:],["其他棋子",*lines],lines[:-1]+["6/1"]):
                self.assertFalse(self.panel(label,bad,score)[0])
            b = self.panel(label,[*lines[:-1],"0/"+lines[-1][-1]],score)
            self.assertEqual(confirm_portraits(self.t,7,"3-3",a,b),({},"frame_disagree"))
            self.assertEqual(self.t.hud_field[next(iter(expected))][0],"3-2")
        self.assertFalse(self.t.opened)

    def test_overnight_alternative_portraits_and_panel_only_conditions(self):
        for label, lines, expected in [
                ("主唱",["柯布柯","裝備1件道具的2星希格斯","0/1"],{"Kobuko_condition":0}),
                ("編舞者",["銳空","男團","在等級8以上時連贏4場門","0/4",
                         "在等級8以上時連輸3場門","0/3"],{"Rakan_wins":0,"Rakan_losses":0}),
                ("不世之才",["亞虛妮","心鋼之聲","4名不同的心鋼之聲或不世之才英","雄。","1/4"],{"Alune":1}),
                ("不世之才",["珍娜","部署剎雅時獲得25利息。","0/25"],{"xayah_interest":0}),
                ("TrueDamage",["宿","TrueDamage","殺戮者","6位不重複星等的×TrueDamage或",
                                 "殺戮者英雄。","1/6"],{"Yasuo":1}),
                ("迅捷先鋒",["艾希","0/2"],{"Ashe":0}),
                ("古典樂",["煞蜜拉","0/2"],{"Samira":0}),
                ("殺五社",["魔門凱薩","殺五社","9個不重複星等的殺五社單位。","2/9"],{"Mordekaiser":2}),
                ("K/DA",["阿卡莉","1/12"],{"AkaliKDA":1}),
                ("殺五社",["索娜","0/20"],{"pvp_inspirations":0})]:
            a = self.panel(label,lines)
            self.assertEqual(confirm_portraits(self.t,7,"3-2",a,a),(expected,"not_met"))
        self.assertNotIn("Kobuko",self.t.hud_field)
        self.assertNotIn("Rakan",self.t.hud_field)
        self.assertFalse(self.t.opened)

    def test_distinguish_missing_fraction_wrong_panel_and_unsupported(self):
        for label, lines, why in [
                ("殺五社",["索娜","舞。"],"ocr_missing_or_invalid"),
                ("殺五社",["魔門凱薩","殺五社","9個不重複星等的殺五社單位。","6/1"],"ocr_missing_or_invalid"),
                ("迅捷先鋒",["珍娜","0/25"],"region_or_trait_mismatch"),
                ("TrueDamage",["亞菲利歐","2星亞虛妮或凝。","0/1"],"unsupported")]:
            a = self.panel(label,lines)
            self.assertEqual(confirm_portraits(self.t,7,"3-2",a,a),({},why))
        self.assertFalse(self.t.hud_field)
        self.assertFalse(self.t.hud_totals)

    def test_qualified_counter_evidence(self):
        for label,text,key,value in [
            ("古風","友軍造成傷害 12,345／25,000點","xayah_team_damage",12345),
            ("超流行","擊殺 3/5","hyper_kills",3),
            ("超流行","施放技能 6/10","hyper_casts",6),
            ("古典樂","迷倒 135/275","captivated_seconds",135)]:
            self.assertEqual(progress([(text,None,.9)],label),{key:value})
            self.assertFalse(progress([(text,None,.7)],label))
        for lines in [("3/5",),("擊殺6/5",),("擊殺1/5","擊殺2/5"),("施放3/5",)]:
            self.assertFalse(progress([(s,None,.99) for s in lines],"超流行"))

    def test_absolute_totals_no_double_count_or_reset(self):
        a={"hyper_casts":6,"hyper_kills":3,"xayah_team_damage":12450}
        b={"hyper_casts":10,"hyper_kills":5,"xayah_team_damage":25000}
        self.assertFalse(self.t.confirm_objectives(7,a,b))
        for _ in range(3):
            self.assertEqual(self.t.confirm_objectives(7,a,a),a)
        self.assertEqual(self.t.hud_totals,a)
        self.assertFalse(self.t.opened)
        self.assertEqual(self.t.confirm_objectives(7,b,b),b)
        self.assertFalse(self.t.confirm_objectives(7,a,a))
        self.assertEqual(self.t.opened,{"Wukong","Lulu","Tristana"})
        self.assertFalse(self.t.observed)
        self.assertEqual(self.t.totals,b)
        self.assertFalse(UnlockTracker(self.cat).hud_totals)

    def test_tooltip_needs_correct_champion_and_target(self):
        for label,name,footer,observed in [
                ("超流行","崔絲塔娜","0/5",{"hyper_kills":0}),
                ("超流行","露璐","7/10",{"hyper_casts":7}),
                ("古風","悟空","18,420/25,000",{"xayah_team_damage":18420}),
                ("作曲","巴龍納什","41,100/60,000",{"malz_damage":41100}),
                ("作曲","馬爾札哈","41,100/60,000",{}),
                ("古風","李星","8/40",{"xayah_player_damage":8}),
                ("超流行","提摩","3/5",{})]:
            rows=[(s,None,.99) for s in (name,"魔攻法師",label,"戰鬥中","技能傷害","次技能。",footer)]
            self.assertEqual(progress(rows,label,portrait=True),observed)

    def test_nested_tooltip_geometry(self):
        f=np.full((1057,1920,3),160,np.uint8)
        self.assertIsNone(champion_panel(f))
        f[239:665,243:567]=12
        f[605:831,579:931]=13
        y,x=np.indices((21,21))
        ring=np.hypot(y-10.5,x-9.5)
        f[597:618,350:371][((ring>7.6)&(ring<10.5))|((abs(x-9.5)<3.6)&(abs(y-10.5)<5.6))]=170
        self.assertEqual(locked_portraits(f),[(345,624)])
        self.assertEqual(champion_panel(f).shape,(226,352,3))
        move=Mock()
        obj=LiveObjectives()
        with patch("tft_unlock_hud.time.sleep"):
            self.assertFalse(obj.inspect("超流行",536,lambda:f,move,lambda:True,lambda f:True))
            move.assert_not_called()
            tiles=obj.inspect("超流行",536,lambda:f,move,lambda:True,lambda f:False)
            self.assertEqual(len(tiles),1)
            self.assertIsNot(tiles[0][0],tiles[0][1])
            move.assert_called_with(955,235)

    def test_two_condition_gate(self):
        a={"malz_damage":60000}
        self.t.confirm_objectives(7,a,a)
        self.assertNotIn("BaronNashor",self.t.opened)
        self.t.event("3-5",7,members=range(5))
        self.assertIn("BaronNashor",self.t.opened)

    def test_field_tooltip_is_not_a_monotonic_counter(self):
        for stage,foot in [("3-2","2/4"),("3-3","1/4"),("3-5","4/4")]:
            rows=[(s,None,.99) for s in ("凱爾","魔攻射手","需達等級：7",foot)]
            a=progress(rows,"迅捷先鋒",portrait=True)
            self.t.confirm_objectives(6,a,a,stage)
            self.assertEqual(self.t.hud_field["Kayle"],(stage,6,int(foot[0])))
        self.assertFalse(self.t.opened)
        self.assertFalse(self.t.hud_totals)

    def test_round_three_entry_without_losing_interest(self):
        from tft_think_engine import ThinkEngine
        from tft_ppo_env import A_BUY,A_END,A_REROLL,A_LEVEL,N_ACTIONS
        e=ThinkEngine(self.cat,autonomous=True)
        e.power_search=True
        e.enable_five_routes()
        e.shop_tracker=self.t
        field=(U("卡桑帝",1,2),U("伊莉絲"),U("斯溫"),U("加里歐"),U("賈克斯"),U("希格斯",2))
        bench=(U("凱莎"),U(None),U("賽特"),U("賈克斯"))
        m=np.zeros(N_ACTIONS,dtype=bool)
        m[A_BUY:A_BUY+5]=True
        m[[A_END,A_REROLL,A_LEVEL]]=True
        for cash in (35,30):
            s=GameState(6,cash,board=field,bench=bench,stage="3-3",hp=91,
                        shop=("尤娜拉","姬亞娜","伊羅旖","星朵拉","歐拉夫"))
            e.update_comp_routes(s)
            rec,_=e.deliberate_economy(s,(),m)
            self.assertEqual(rec.act_code=="SHOP_5",cash==35)
            self.assertEqual("首核歐拉夫不破息" in e.economy_trace,cash==35)

    def test_vest_role_and_level(self):
        for level,name,source in [(7,"歐拉夫","component"),(6,"希格斯","component"),
                                  (7,"希格斯","icon"),(7,"希格斯","component")]:
            self.t.board([U(name,component="鎖子甲",gear_source=source)],level,partial=True)
            self.assertEqual("Alistar" in self.t.opened,level==7 and name=="希格斯" and source=="component")

    def test_one_anchor_and_two_locks(self):
        c=FiveCoach(self.cat)
        c.tracker=self.t
        c.primary=c.routes[1]
        field=tuple(U(n,2) for n in ("葛雷夫","塔里克","歐拉夫","吶兒","古拉格斯"))
        c.rank(GameState(7,40,board=field,bench=(U("約瑞科"),),stage="4-2",hp=60),())
        self.assertTrue({"札克","汎"}<=set(c.missing))
        self.assertIn("約瑞科",c.unlock_finishers)
        self.assertTrue(c.completes(field,field+(U("約瑞科"),)))
        self.assertFalse(c.completes(field,field[1:]+(U("約瑞科"),)))
        self.assertFalse(self.t.opened)

    def test_pyke_budget_and_combat_evidence(self):
        c=FiveCoach(self.cat)
        c.primary=c.routes[-1]
        c.learning=True
        c.missing=["派克"]
        state=GameState(9,58,board=(U("歐羅拉"),U("洛克")),stage="6-2",hp=80)
        self.assertFalse(c.xp_allowed(state,8))
        self.assertFalse(c.can_roll(state,0,()))
        for args in [("5-7",9,85),("6-1",9,85),("6-1",9,84),("6-1",9,85)]:
            self.assertFalse(self.t.observe_balance(*args))
        self.assertEqual(self.t.observe_balance("6-1",9,85),{"Pyke"})
        self.assertFalse(self.t.observed)

    def test_three_of_four_needs_a_distinct_finisher(self):
        c=FiveCoach(self.cat)
        c.tracker=self.t
        field=tuple(U(n) for n in "卡桑帝 伊莉絲 斯溫 加里歐 巴德 賈克斯 希格斯".split())
        for n in ("歐拉夫","維爾戈","約瑞科","巴德"):
            c.rank(GameState(7,44,board=field,bench=(U(n),),stage="4-1",hp=91),())
            self.assertEqual(n in c.unlock_finishers,n!="巴德")
            self.assertNotIn("Kayle",self.t.opened)

    def test_locked_route_is_considered_after_reset(self):
        c=FiveCoach(self.cat)
        c.tracker=self.t
        # Four unique Swiftstriker/Pentakill partners are already deployed.
        # Kayle itself is locked, but Viego is visible in the shop as the
        # fourth distinct Pentakill/Swiftstriker candidate.
        field=tuple(U(n) for n in "巴德 賈克斯 吶兒".split())
        state=GameState(7,50,board=field,bench=(),shop=("維爾戈",None,None,None,None),
                        stage="4-2",hp=70)
        c.rank(state,())
        self.assertEqual(c.primary["name"],"迅捷凱爾")
        self.assertTrue(c.learning)
        self.assertIn("凱爾",c.missing)

    def test_unknown_and_duplicate_stars(self):
        spec=({"歐拉夫","吶兒"},5,True)
        self.assertEqual(FiveCoach.measure((U("歐拉夫",2),U("歐拉夫",2),
            U("吶兒",3,star_source="unknown")),spec),2)
