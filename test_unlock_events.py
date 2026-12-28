import unittest
from types import SimpleNamespace

from tft_evaluator import UnitState
from tft_ppo_env import Shared, TFTEnv, A_END
from tft_unlock_events import Combatant, EventSimulation, duration, GROUPS, VEST_ROLES
from tft_unlocks import UnlockTracker


class TestCombatEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Shared()

    def setUp(self):
        self.cat = self.shared.catalog
        self.sim = EventSimulation(self.cat, 109)
        self.t = UnlockTracker(self.cat)

    def play(self, n, units, *, pvp=True, level=10, **kw):
        return self.sim.apply(self.t, n, level, units, pvp=pvp, won=True, gold=20, **kw)

    def test_combat_source_and_replay(self):
        board = [Combatant("Ziggs", (2,1), 3, casts=6, takedowns=4),
                 Combatant("Kobuko",(0,0),2, casts=4, takedowns=2)]
        self.play(0, board[:1], kills=5)
        self.assertFalse(self.t.opened & {"Lulu","Tristana"})
        self.play(1, board, pvp=False, kills=4)
        self.assertIn("Lulu",self.t.opened)
        self.assertNotIn("Tristana", self.t.opened)
        self.assertEqual(self.t.totals["hype"], 0)
        self.play(2, board, kills=1)
        self.assertIn("Tristana",self.t.opened)
        self.assertEqual(self.t.totals["hype"],24)
        self.assertFalse(self.play(2, board, kills=1))
        self.assertEqual(self.t.totals["hype"],24)

    def test_hype_accumulates(self):
        team=[Combatant(k,(2,i),2, takedowns=4) for i,k in enumerate(
            ("Ziggs","Kobuko","Lulu","Tristana"))]
        for i in range(8):
            self.play(i,team,kills=4)
        self.assertNotIn("Teemo",self.t.opened)
        self.play(8,team,kills=4)
        self.assertIn("Teemo",self.t.opened)

    def test_equipment_and_exact_front(self):
        tank=Combatant("Taric",(1,0),2,("ChainVest",))
        caster=Combatant("Ziggs",(2,4),1,("ChainVest",))
        self.play(1,[tank],level=8)
        self.assertNotIn("Alistar",self.t.opened)
        self.assertIn("Vladimir",self.t.opened)
        self.play(2,[caster],level=6)
        self.assertNotIn("Alistar",self.t.opened)
        self.play(3,[caster],level=7)
        self.assertIn("Alistar",self.t.opened)

    def test_distinct_captivation_windows(self):
        self.assertEqual(duration([(1,3,6),(1,1,5),(2,0,4)]),9)
        team=[Combatant("Nasus",(0,1),2),Combatant("Katarina",(0,2),2)]
        for i in range(14):
            self.play(i,team,spans=[(1,0,10),(1,4,10),(2,0,10)])
        self.assertIn("Thresh",self.t.opened)
        self.assertEqual(self.t.totals["captivated_seconds"],280)

    def test_damage_requires_xayah(self):
        attacker=Combatant("Kayn",(0,2),2,damage=6300)
        self.play(0,[attacker])
        self.assertEqual(self.t.totals["xayah_team_damage"],0)
        for i in range(1,5):
            self.play(i,[attacker,Combatant("Xayah",(3,1),1)])
        self.assertIn("Wukong",self.t.opened)

    def test_true_damage_requires_pvp_and_blocks_other_form(self):
        team=[Combatant(k,(2,i),2) for i,k in enumerate(("Ekko","Senna","Kennen"))]
        self.sim.side = "A"
        self.play(0,team,pvp=False,kills=9)
        self.assertEqual(self.t.totals["bling"],0)
        for i in range(1,12):
            self.play(i,team,kills=8)
        self.assertIn("AkaliTrueDamage",self.t.opened)
        self.assertNotIn("AkaliKDA",self.t.opened)

    def test_cheers(self):
        team=[Combatant(k,(2,i),2,alive_seconds=23) for i,k in enumerate(
            ("Elise","Yunara","Annie","Briar","Lux"))]
        for i in range(10):
            self.play(i,team)
        self.assertIn("Gwen",self.t.opened)
        self.assertEqual(self.t.totals["cheers"],250)

    def test_instrument_adjacency(self):
        team=[Combatant(k,cell,1) for k,cell in zip(
            ("Taric","Renekton","Syndra","Graves","Vi"),
            ((2,2),(2,4),(1,3),(1,2),(3,3)))]
        self.play(0,team,instruments=[(0,6)])
        self.assertNotIn("Taliyah",self.t.opened)
        self.play(1,team,instruments=[(2,3)])
        self.assertIn("Taliyah",self.t.opened)

    def test_collab_known_roster_no_monsters(self):
        self.assertEqual(len(set(GROUPS)),40)
        self.assertFalse((set().union(*GROUPS)|VEST_ROLES)-self.sim.info.keys())
        self.sim.group=GROUPS[0]
        team=[Combatant(k,(1,i),2,hits=16) for i,k in enumerate(("Taric","Camille","Ezreal"))]
        self.play(1,team,pvp=False)
        self.assertEqual(self.t.totals["pvp_inspirations"],0)
        for i in range(2,6):
            self.play(i,team,level=9)
        self.assertNotIn("Sona",self.t.opened)
        self.play(6,team,level=10)
        self.assertIn("Sona",self.t.opened)

    def test_malzahar_market_and_strongest_only(self):
        team=[Combatant("Malzahar",(2,1),2,damage=5000),
              Combatant("Malzahar",(2,2),1,damage=2000)]
        env=SimpleNamespace(board=[UnitState(self.sim.info["Malzahar"].name)],gold=0)
        for i in range(12):
            self.sim.on_refresh(env.board)
            self.play(i,team)
        self.assertEqual(self.t.totals["malz_damage"],60000)
        self.assertNotIn("BaronNashor",self.t.opened)
        self.assertFalse(self.sim.buy_instrument(env))
        env.gold=15
        for _ in range(100):
            self.sim.on_refresh(env.board)
            self.sim.buy_instrument(env)
        self.assertEqual(self.sim.instruments,{1,2,3,4,5})
        self.assertEqual(env.gold,0)
        self.play(12,team)
        self.assertIn("BaronNashor",self.t.opened)

    def test_deterministic_isolated_reset(self):
        env=TFTEnv(self.shared,seed=177,hide_guide=True,simulate_unlock_events=True)
        base=TFTEnv(self.shared,seed=177,hide_guide=True)
        self.assertIsNone(base.event_sim)
        self.assertEqual(env.shop,base.shop)
        self.assertEqual(env.step(A_END)[1],base.step(A_END)[1])
        self.assertEqual(env.rng.getstate(),base.rng.getstate())
        env.event_sim.instruments.add(1)
        env.reset(177)
        self.assertFalse(env.event_sim.instruments)
        for _ in range(6):
            env.step(A_END)
        self.assertEqual(env.event_sim.rounds,6)

    def test_reject_overlapping_cells(self):
        u = Combatant("Taric",(0,1),2)
        with self.assertRaises(ValueError):
            self.play(0,[u,u])
        self.assertFalse(self.t.progress or self.t.seen)

    def test_trial_candidates_do_not_play_or_advance_rng(self):
        from tft_unlock_drill import options, encode, outcome, TARGETS
        env = TFTEnv(self.shared, seed=91, simulate_unlock_events=True)
        before = (env.rng.getstate(), env.event_sim.rng.getstate(), env.obs().tobytes(),
                  env.unlocks.summary(), env.shop, env.board, env.bench)
        for target in TARGETS:
            for action, board in options(env, target):
                self.assertTrue(env.mask()[action])
                self.assertTrue(encode(env, target, action, board))
                outcome(env, target, action, board)
        self.assertEqual(before, (env.rng.getstate(), env.event_sim.rng.getstate(),
                                  env.obs().tobytes(), env.unlocks.summary(), env.shop,
                                  env.board, env.bench))

    def test_drill_respects_roll_deadline_and_competing_akali(self):
        from tft_unlock_drill import outcome
        from tft_ppo_env import STAGES, A_REROLL
        env = TFTEnv(self.shared, seed=71, simulate_unlock_events=True)
        env.unlocks.totals["early_rolls"] = 3
        env.s_idx = STAGES.index("2-3")
        self.assertTrue(outcome(env, "Seraphine", A_REROLL, env.board))
        env.s_idx = STAGES.index("2-4")
        self.assertFalse(outcome(env, "Seraphine", A_REROLL, env.board))
        env.level = 9
        board = [UnitState(self.sim.info[k].name, star=2)
                 for k in ("Lillia","Neeko","Gragas","Ahri","Leona","KaiSa")]
        self.assertTrue(outcome(env, "AkaliKDA", A_END, board))
        env.unlocks.opened.add("AkaliTrueDamage")
        self.assertFalse(outcome(env, "AkaliKDA", A_END, board))
