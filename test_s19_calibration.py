"""Regression tests use synthetic teams and HP observations. No user log dependency."""
from dataclasses import replace
import random
import unittest
from calibrate_s19 import losses
from tft_combat import fight, tile, unit_damage, PROFILES, SPELLS, _team
from tft_s19_spells import EXTRA, HERO
from tft_combat_augments import Context, BY_ID, HERO_CARDS, resolve, category, bonuses
from tft_evaluator import UnitState, Catalog
from tft_sim_trainer import objective_combat_power


def log(*entries):
    for stage,hp in entries:
        yield f"[對局] {stage} HP={hp} 金幣=30"
        yield f"[對局] {stage} HP={hp} 金幣=30"


class Calibration(unittest.TestCase):
    def test_hp_skip_and_reset(self):
        self.assertEqual(list(losses(log(("2-1",90),("2-3",75),("2-5",71),("2-6",90)))),[(2,4)])
        sequence = [*log(("2-1",100)),"[學習] 第 1 場結算",*log(("2-2",94))]
        self.assertEqual(list(losses(sequence)),[])

    def test_hp_requires_stable_opening_and_decrease(self):
        self.assertEqual(list(losses(log(("2-1",97),("2-2",97)))),[])
        self.assertEqual(list(losses(["[對局] 2-1 HP=98","[對局] 2-1 HP=75",*log(("2-2",70))])),[])
        self.assertEqual(list(losses(log(("4-5",40),("4-6",29),("4-7",17)))),[(4,11),(4,12)])

    def test_geometry_and_damage(self):
        for i,y in enumerate((361,417,498,564)):
            self.assertEqual(tile(UnitState("汎",slot_key=(696,y)),0,5)[1],i)
        self.assertEqual(tile(UnitState("汎",slot_key=(3,3)),0,5),(3,3))
        for stage,median in [(2,3),(3,5),(4,4),(5,4)]:
            self.assertEqual(unit_damage(stage,.5),median)
            curve = [unit_damage(stage,x/100) for x in range(101)]
            self.assertEqual(curve,sorted(curve))
            self.assertEqual((min(curve),max(curve)),(1,8))


class Duels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=Catalog.from_source_file()
        cls.index={i.key:i.name for i in cls.c.champs.values()}
        cls.foe=(UnitState("札克",3),)

    def test_all_stars_have_profiles(self):
        self.assertEqual(set(self.index),set(SPELLS)|set(EXTRA))
        self.assertFalse(set(SPELLS)&set(EXTRA))
        self.assertEqual(sum(bool(v.get("hp_estimated")) for v in PROFILES.values()),4)
        for key,name in self.index.items():
            for rank in (1,2,3):
                report=fight((UnitState(name,rank),),self.foe,self.c).left[0]
                self.assertEqual(report.key,key)
                self.assertGreater(report.survived,0)
                self.assertGreaterEqual(report.damage,0)

    def test_hero_changes_apply_only_to_strongest(self):
        self.assertEqual(set(HERO_CARDS.values()),set(HERO))
        for card,key in HERO_CARDS.items():
            ctx=Context(card)
            roster=(UnitState(self.index[key]),UnitState(self.index[key],2))
            first,second=_team(roster,1,self.c,ctx)
            self.assertFalse(first.form)
            self.assertTrue(second.form)
            self.assertGreater(fight(roster[1:],self.foe,self.c,left_context=ctx).left[0].casts,0)

    def test_shield_passive_and_attack_replacement(self):
        for key in ("Taric","Braum","Vi"):
            x=fight([UnitState(self.index[key],2)],self.foe,self.c).left[0]
            self.assertGreater(x.absorbed,0,key)
        for key in ("Gnar","TwistedFate","Ashe"):
            x=fight([UnitState(self.index[key],2)],self.foe,self.c).left[0]
            self.assertGreater(x.casts,0,key)
        k=fight([UnitState(self.index["Kennen"])],self.foe,self.c).left[0]
        self.assertEqual(k.casts,0)
        self.assertGreater(k.damage,0)

    def test_no_ambiguous_ocr_or_duplicate(self):
        self.assertIsNone(resolve("能力值大補包"))
        with self.assertRaises(ValueError):
            Context("珠光蓮")
        self.assertEqual(Context(("飛昇","飛昇")).cards,("DA_Ascension",))
        self.assertEqual(resolve("珠光蓮花I"),resolve("珠光蓮花"))
        self.assertEqual(bonuses(self.foe,self.c,Context("DA_TonsOfStatsII"))[0].hp,88)

    def test_conditional_defense_and_position(self):
        a=UnitState("汎",slot_key=(2,0))
        b=UnitState("札克",slot_key=(3,0),items=1)
        ctx=Context(("臨時戰甲II","雙生守衛","玻璃大砲"))
        x,y=bonuses((a,b),self.c,ctx)
        self.assertEqual((x.res,y.res),(90,35))
        self.assertEqual(x.start,1)
        back=replace(a,slot_key=(2,3))
        x,y=bonuses((back,b),self.c,ctx)
        self.assertEqual((x.start,x.amp,y.res),(.8,.16,0))

    def test_time_gates_and_enemy_isolation(self):
        team=(UnitState("汎",2),UnitState("札克",2))
        for duration in (8,12,18):
            plain=fight(team,self.foe,self.c,duration)
            boosted=fight(team,self.foe,self.c,duration,left_context=Context("飛昇"))
            if duration<=12:
                self.assertEqual(plain.left,boosted.left)
            else:
                self.assertGreater(sum(u.damage for u in boosted.left),sum(u.damage for u in plain.left))

    def test_summons_and_solo(self):
        ctx=Context("獻祭假人")
        self.assertTrue(fight(self.foe,self.foe,self.c,left_context=ctx).skipped[0])
        duel=fight(self.foe,self.foe,self.c,4,left_context=replace(ctx,summon_hp=2000))
        self.assertEqual(len(duel.left),2)
        self.assertLess(duel.left[1].hp,2000)
        with self.assertRaises(ValueError):
            fight(self.foe*2,self.foe,self.c,left_context=Context("獨自升等"))
        fight(self.foe*2,self.foe,self.c,left_context=Context("獨自升等",solo_combats=5))

    def test_all_ids_mirror_teams(self):
        rng=random.Random(123)
        for uid in BY_ID:
            self.assertNotEqual(category(uid),"unmodeled")
            ctx=Context(uid,summon_hp=900)
            left=tuple(UnitState(n) for n in rng.sample(list(self.c.champs),6))
            right=tuple(UnitState(n) for n in rng.sample(list(self.c.champs),6))
            if ctx.solo:
                left=left[:1]
            a=fight(left,right,self.c,left_context=ctx)
            b=fight(right,left,self.c,right_context=ctx)
            self.assertEqual((a.left,a.right,a.winner),(b.right,b.left,-b.winner),uid)

    def test_live_verified_context_boosts_quick_score(self):
        from tft_live_bridge import LiveCommanderBridge
        bridge=LiveCommanderBridge.__new__(LiveCommanderBridge)
        c=bridge.catalog=Catalog.from_source_file()
        c.combat_v2=True
        old=objective_combat_power(self.foe,c)
        self.assertFalse(bridge.confirm_augment("天賜聖典川?"))
        self.assertEqual(old,objective_combat_power(self.foe,c))
        self.assertTrue(bridge.confirm_augment("巨大強悍"))
        self.assertGreater(objective_combat_power(self.foe,c),old)


class Events(unittest.TestCase):
    def test_portal_needs_fielded_holder_and_scales_with_stage(self):
        from tft_ppo_env import Shared,TFTEnv
        env=TFTEnv(Shared(),seed=1,combat_v2=True)
        self.assertTrue(env.acquire_augment("虛空之門"))
        ctx=replace(env.cat.combat_context,stage=3)
        before=_team(env.board,-1,env.cat,ctx)
        from tft_combat_augments import quick_multiplier
        self.assertEqual(quick_multiplier(env.board,env.cat,ctx),1.)
        self.assertEqual(len(before),len(env.board))
        self.assertEqual(len(_team(env.board,-1,env.cat,replace(ctx,summon_hp=900))),len(before))
        self.assertTrue(env.equip_augment_reward(0,"虛空之門"))
        self.assertFalse(env.equip_augment_reward(0,"虛空之門"))
        after=_team(env.board,-1,env.cat,ctx)
        self.assertEqual(len(after),len(before)+1)
        self.assertEqual(after[0].s.hp,before[0].s.hp+150)
        self.assertEqual((after[-1].summon,after[-1].hp,after[-1].s.ad),("虛空之門",1850,90))
        self.assertEqual(_team(env.board,-1,env.cat,replace(ctx,stage=6))[-1].hp,3250)
        self.assertGreater(quick_multiplier(env.board,env.cat,replace(ctx,stage=6)),
                           quick_multiplier(env.board,env.cat,ctx))
        fight(env.board,env.board,env.cat,4,left_context=ctx,right_context=ctx)

    def test_grants_and_equipment_require_an_explicit_holder(self):
        from tft_ppo_env import Shared,TFTEnv
        env=TFTEnv(Shared(),seed=1,combat_v2=True)
        env.acquire_augment("叛徒之環")
        self.assertIn("格鬥手套",env.augment_inventory)
        self.assertIn(UnitState("姬亞娜",2),env.bench)
        env.acquire_augment("更致命之刃")
        self.assertFalse(env.equip_augment_reward(-1,"死神之刃"))
        self.assertTrue(env.equip_augment_reward(0,"死神之刃"))
        self.assertEqual(env.board[0].item_names,("死神之刃",))
        self.assertFalse(env.equip_augment_reward(0,"死神之刃"))
        env.reset(1)
        self.assertFalse(env.augment_inventory)

    def test_all_cards_round_trip_and_no_reward_reissue(self):
        from tft_ppo_env import Shared,TFTEnv,A_END
        env=TFTEnv(Shared(),seed=1,combat_v2=True)
        for uid in BY_ID:
            env.reset(1)
            self.assertTrue(env.acquire_augment(uid))
            self.assertFalse(env.acquire_augment(uid))
            self.assertFalse(env.pending_units)
            for _ in range(5):
                env.step(A_END)

    def test_economy_and_reset(self):
        from tft_ppo_env import Shared,TFTEnv,A_REROLL,A_LEVEL
        shared=Shared()
        env=TFTEnv(shared,seed=13,combat_v2=True)
        old=env.gold
        self.assertTrue(env.acquire_augment("4/4拍"))
        self.assertFalse(env.acquire_augment("4/4拍"))
        self.assertEqual((env.gold,env.hp,env.free_rolls),(old+4,104,4))
        env.gold=0
        self.assertTrue(env.mask()[A_REROLL])
        env.step(A_REROLL)
        self.assertEqual((env.gold,env.free_rolls),(0,3))
        env.acquire_augment("向上流動")
        env.gold=3
        self.assertTrue(env.mask()[A_LEVEL])
        env.step(A_LEVEL)
        self.assertEqual(env.gold,0)
        env.reset(13)
        self.assertEqual((env.free_rolls,env.cat.combat_context.cards),(0,()))
        self.assertIsNone(shared.catalog.combat_context)
        self.assertFalse(shared.catalog.combat_v2)


if __name__=="__main__":
    unittest.main()
