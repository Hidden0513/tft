import random
import unittest
from collections import Counter
from types import SimpleNamespace

from tft_evaluator import UnitState
from tft_ppo_env import A_BUY, A_REROLL, A_SELL_BENCH, Shared, TFTEnv
from tft_unlocks import SPEC, UnlockTracker, fit


class TestS19Unlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()
        cls.cat = cls.shared.catalog
        cls.names = {c.key: c.name for c in cls.cat.champs.values()}

    def setUp(self):
        self.t = UnlockTracker(self.cat)

    def row(self, keys, star=1, items=0):
        return [UnitState(self.names[k], star, items) for k in keys.split()]

    def test_positive_field_conditions_and_next_shop(self):
        cases = {
            "Kobuko": ("Ziggs", 2, 1), "Tibbers": ("Annie", 2, 1),
            "Ashe": ("Taric", 1, 2), "Samira": ("Katarina", 1, 2),
            "Jinx": ("Elise", 1, 3), "Evelynn": ("Lillia Neeko Qiyana", 1, 0),
            "Alune": ("Kayn Sett Ezreal Lux", 1, 0),
            "Kayle": ("Olaf Karthus Bard Ziggs", 1, 0),
            "Vayne": ("Gnar Varus Olaf Camille Swain", 1, 0),
            "Yasuo": ("Kennen Kayn Ekko", 2, 0),
            "Zac": ("Taric Zoe Annie Gragas Graves", 1, 0),
            "AkaliKDA": ("Lillia Neeko Gragas Leona KaiSa Ahri", 2, 0),
            "Mordekaiser": ("Olaf Karthus Viego", 3, 0),
            "Aphelios": ("Yone", 2, 0),
            "Smeech": ("Bard Galio DrMundo Ekko Vi Jax Leona Swain Mel", 1, 0),
        }
        for k, args in cases.items():
            with self.subTest(k=k):
                tracker = UnlockTracker(self.cat)
                self.assertIn(k, tracker.board(self.row(*args), 9))
                self.assertFalse(tracker.board(self.row(*args), 9))
                while tracker.pending:
                    first = tracker.pending[0]
                    self.assertEqual(tracker.shop(9, Counter(), random.Random(4))[-1], first)

    def test_equipment_must_be_on_same_copy(self):
        for key, target in (("Kobuko", "Ziggs"), ("Tibbers", "Annie")):
            self.t.board(self.row(target, 2) + self.row(target, 1, 1), 9)
            self.assertNotIn(key, self.t.opened)
        self.t.board(self.row("Taric Zoe", 1, 1), 7)
        self.assertNotIn("Ashe", self.t.opened)

    def test_unknown_ocr_is_not_a_star_or_item_count(self):
        self.t.board(self.row("Ziggs Yone", 2, 2), 8, partial=True)
        self.assertTrue({"Kobuko", "Aphelios"} <= set(self.t.summary()["unknown"]))
        self.assertFalse(self.t.opened)

    def test_unique_unit_and_level(self):
        self.t.board(self.row("Kennen Kennen Kayn", 2), 7)
        self.assertNotIn("Yasuo", self.t.opened)
        self.t.board(self.row("Kennen Kayn Ekko", 2), 6)
        self.assertNotIn("Yasuo", self.t.opened)
        self.t.board(self.row("Kennen Kayn Ekko", 2), 7)
        self.assertIn("Yasuo", self.t.opened)
        self.t.board(self.row("Taric Taric Zoe Annie Gragas"), 7)
        self.assertNotIn("Zac", self.t.opened)

    def test_equipment_role_hexes_and_frontline(self):
        self.t.board([], 7, vest_on_caster_or_marksman=False, front=1, beach_costs=range(1,6))
        self.assertFalse(self.t.opened)
        self.t.board([], 8, combat=True, front=2, beach_costs=[1,2,3,4,4],
                     vest_on_caster_or_marksman=True)
        self.assertEqual(self.t.opened, {"Alistar"})
        self.t.board([], 8, combat=True, front=1, beach_costs=range(1,6))
        self.assertEqual(self.t.opened, {"Alistar", "Taliyah", "Vladimir"})

    def test_event_scope_and_deduplication(self):
        values = {"hyper_casts": 10, "hyper_kills": 5, "captivated_seconds": 275,
                  "xayah_team_damage": 25000, "bling": 320, "cheers": 250,
                  "xayah_interest": 25, "xayah_player_damage": 40, "hype": 900,
                  "pvp_inspirations": 20}
        self.t.event(1, 10, hyper=True, xayah=True, pvp=True, gold=84,
                     **{k: v-1 for k,v in values.items()})
        self.t.event(1, 10, hyper=True, xayah=True, pvp=True, gold=85, **values)
        self.assertFalse(self.t.opened)
        self.t.event(2, 10, xayah_interest=1, xayah_player_damage=1, xayah_team_damage=1,
                     hyper_casts=1, hyper_kills=1, pvp_inspirations=1)
        self.assertFalse(self.t.opened)
        self.t.event(3, 10, hyper=True, xayah=True, pvp=True, gold=85, **dict.fromkeys(values,1))
        self.assertEqual(self.t.opened, {"Lulu", "Tristana", "Thresh", "Wukong",
            "AkaliTrueDamage", "Gwen", "Janna", "LeeSin", "Teemo", "Sona", "Pyke"})

    def test_rakan_separate_streaks_and_baron_requires_both(self):
        for won, threshold in ((True, 4), (False, 3)):
            t = UnlockTracker(self.cat)
            t.event(0, 7, pvp=True, won=won)
            for i in range(1,threshold):
                t.event(i, 8, pvp=True, won=won)
            self.assertNotIn("Rakan", t.opened)
            t.event(threshold, 8, pvp=True, won=won)
            self.assertNotIn("Rakan", t.opened)
            for i in range(threshold+1, 8):
                t.event(i, 9, pvp=True, won=not won)
            self.assertIn("Rakan", t.opened)
        self.t.event(1, 8, members=[1,1,2,3,4], malz_damage=60000)
        self.assertFalse(self.t.opened)
        self.t.event(2, 8, members=range(5))
        self.assertIn("BaronNashor", self.t.opened)

    def test_akali_exclusivity(self):
        board = self.row("Lillia Neeko Gragas Leona KaiSa Ahri", 2)
        for first in (True, False):
            t = UnlockTracker(self.cat)
            if first:
                t.board(board, 9)
            t.event(1, 9, bling=320)
            t.board(board, 9)
            self.assertEqual(t.opened & {"AkaliKDA","AkaliTrueDamage"},
                             {"AkaliKDA" if first else "AkaliTrueDamage"})

    def test_rakan_excludes_all_runs_before_eight(self):
        for i, won in enumerate([True]*4 + [False]*3):
            self.t.event(i, 7, pvp=True, won=won)
        self.assertNotIn("Rakan", self.t.progress)
        for i, won in enumerate([False, False, True, True, True, False, False, False]):
            self.t.event(10+i, 8, pvp=True, won=won)
        self.assertEqual(self.t.progress["Rakan"], (8, 3, 3))
        self.assertNotIn("Rakan", self.t.opened)
        for i in range(4):
            self.t.event(20+i, 9, pvp=True, won=True)
            self.t.event(20+i, 9, pvp=True, won=True)
            self.assertEqual("Rakan" in self.t.opened, i == 3)

    def test_live_rakan_uses_combat_level_and_drops_gaps(self):
        self.t.prep = ("4-1", 7, 50)
        self.t.stage_transition("4-1", "4-2", 50)
        self.assertEqual(self.t.streak, 0)
        self.t.prep = ("4-2", 8, 50)
        self.t.stage_transition("4-2", "4-3", 50)
        self.assertEqual(self.t.streak, 1)
        self.t.stage_transition("4-3", "4-5", 50)
        self.assertEqual(self.t.streak, 0)
        self.assertTrue(self.t.summary()["rakan_hp_estimate"])

    def test_confirmed_slots_must_match_holder(self):
        u = UnitState(self.names["Taric"], slot_key=(400, 450))
        self.t.board([u], 7, partial=True, equipment={(400, 455): 2})
        self.assertNotIn("Ashe", self.t.opened)
        self.t.board([u], 7, partial=True, equipment={u.slot_key: 2})
        self.assertIn("Ashe", self.t.opened)
        self.assertIn("Ashe", self.t.summary()["lower_bounds"])

    def test_deadline_reset_and_free_shop(self):
        for s in ("2-1","2-2","2-3","2-4","3-1"):
            self.t.reroll(s)
        self.assertFalse(self.t.opened)
        env = TFTEnv(self.shared, seed=48, hide_guide=True)
        env.gold = 20
        for _ in range(4):
            env.step(A_REROLL)
        self.assertEqual(env.shop[-1], self.names["Seraphine"])
        env.reset(48)
        self.assertFalse(env.unlocks.opened or env.unlocks.progress or env.unlocks.pending)

    def test_seven_gold_transactions(self):
        env = TFTEnv(self.shared, seed=8, hide_guide=True)
        for k in ("Sona", "Rakan", "Smeech", "BaronNashor"):
            env.reset(8)
            name = self.names[k]
            env.unlocks.opened.add(k)
            env.shop = (name, None, None, None, None)
            env.gold = 6
            self.assertFalse(env.mask()[A_BUY])
            env.gold = 7
            self.assertTrue(env.mask()[A_BUY])
            env.step(A_BUY)
            self.assertEqual(env.gold, 0)
            env.just_bought_names.clear()
            index = next(i for i, u in enumerate(env.bench) if u.name == name)
            env.step(A_SELL_BENCH + index)
            self.assertEqual(env.gold, 7)

    def test_stock_and_lock_filter(self):
        self.assertEqual(len(self.t.lookup), 32)
        self.assertEqual(len(SPEC), 32)
        rng = random.Random(46)
        for _ in range(200):
            shop = self.t.shop(10, Counter(), rng)
            self.assertTrue(set(shop).isdisjoint(self.t.lookup))
        self.t.opened.add("Sona")
        name = self.names["Sona"]
        self.t.pending.append(name)
        self.assertEqual(self.t.shop(10, Counter({name:8}), rng).count(name), 1)

    def test_live_shop_is_observed_separately(self):
        from tft_live_bridge import LiveCommanderBridge
        bridge = SimpleNamespace(unlocks=self.t)
        state = SimpleNamespace(board=(), stage="2-1")
        for _ in range(2):
            LiveCommanderBridge.observe_unlocks(bridge, state, [self.names["Ashe"]], 4)
        self.assertEqual(self.t.observed, {"Ashe"})
        self.assertFalse(self.t.opened)
        self.assertNotIn("Ashe", self.t.summary()["unknown"])

    def test_repeated_combat_shop_never_credits_surviving_champions(self):
        from tft_live_bridge import LiveCommanderBridge
        bridge = SimpleNamespace(unlocks=self.t)
        state = SimpleNamespace(board=self.row("Olaf Yorick Viego Ziggs"),stage="4-6")
        self.t.prep=("4-6",7,85)
        for i in range(2):
            LiveCommanderBridge.observe_unlocks(bridge,state,[None,None,None,None,"派克"],None)
            self.assertEqual("Pyke" in self.t.observed,i==1)
        self.assertEqual(self.t.prep,("4-6",7,85))
        self.assertFalse(self.t.opened)
        self.assertNotIn("Kayle",self.t.progress)
        state.hp=85
        LiveCommanderBridge.observe_unlocks(bridge,state,[],7)
        self.assertIn("Kayle",self.t.opened)

    def test_contradictory_samples_rejected(self):
        with self.assertRaises(ValueError):
            fit([((1, 2, 0), True), ((2, 3, 0), False)])
