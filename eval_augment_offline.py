"""Run paired offline trajectories with one experimental XP augment at 2-1."""
import json

import tft_runtime
import numpy as np
import torch

from tft_ppo_brain import load_brain
from tft_ppo_env import MAX_BENCH, MAX_LEVEL, Shared, TFTEnv
from tft_augment_learning import ROOT, LABELS, DATA, identify, read_card, project, compare
from tft_strategy import source

OUT = ROOT / "reports" / "augments"
ARMS = ("無增幅", "銀湯匙", "思緒清晰", "耐心學習")


class Trial(TFTEnv):
    """Keep the base environment unchanged. Observe bench after auto-fill,
    settle surviving PvP transitions before next income/shop/passive XP.
    """
    def __init__(self, shared, seed, arm):
        self.arm = arm
        self.active_card = False
        self.bonus = 0
        self.checks = 0
        self.eligible = 0
        self.trial_seed = seed
        super().__init__(shared, seed=seed)

    def _apply(self, event, reference):
        if self.level >= MAX_LEVEL or self.arm == ARMS[0]:
            return
        effects = project(self.arm, event)
        # project() includes the one-time grant, already paid on acquisition.
        initial = project(self.arm).get("xp", 0) if event else 0
        value = effects.get("xp", 0) - initial
        if value != reference:
            raise AssertionError((self.arm, event, effects, reference))
        self.checks += 1
        self.bonus += value
        self.xp += value
        self._level_up()

    def _begin_next_stage(self):
        if self.active_card and not (self.is_pve or self.is_carousel):
            # Independent check using environment state, no prediction of future wins.
            won = self.streak > 0
            count = len(self.bench)
            self.eligible += int(count == 0)
            reference = {"思緒清晰": 3 if count == 0 else 0,
                         "耐心學習": 2 if won else 3}.get(self.arm, 0)
            self._apply([dict(event="combat_end", won=won, bench_count=count,
                              bench_capacity=MAX_BENCH)], reference)
        super()._begin_next_stage()
        if (self.major,self.minor) == (2,1):
            self.active_card = True
            if self.arm != ARMS[0]:
                info = read_card(self.arm)
                if LABELS["X"] not in info["predicted"] or LABELS["X"] not in info["verified"]:
                    raise ValueError(self.arm)
                if self.arm == "銀湯匙":
                    self._apply([], 10)


@torch.inference_mode()
def run(n=12):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_brain(ROOT / "ppo_best.pt", device)
    shared = Shared()
    envs = [Trial(shared, 24000 + i, arm) for i in range(n) for arm in ARMS]
    active = envs
    while active:
        obs = torch.as_tensor(np.stack([e.obs() for e in active]), device=device)
        masks = torch.as_tensor(np.stack([e.mask() for e in active]), device=device)
        choices = net(obs, masks)[0].argmax(-1).tolist()
        for env, a in zip(active, choices):
            env.step(a)
        active = [e for e in active if not e.done]
    rows = [dict(seed=e.trial_seed, arm=e.arm, bonus=e.bonus, checks=e.checks,
                 empty=e.eligible, rank=e.result["rank"], level=e.level) for e in envs]
    if not all(e.active_card for e in envs):
        raise AssertionError("未進入 2-1")
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = dict(games=len(group), checks=sum(r["checks"] for r in group),
                            mean_xp=round(sum(r["bonus"] for r in group)/n,2),
                            mean_level=round(sum(r["level"] for r in group)/n,2))
    return dict(neurons=net.total_neurons, device=device, arms=summary, rows=rows)


def audit():
    names = {r["name"] for c in source()["comps"] for r in (c.get("augPicks") or {}).get("rows",[])}
    raw = json.loads((OUT / ("riot_" + DATA["version"] + ".json")).read_text(encoding="utf8"))
    resolved = sum((identify(r["name"],r["description"]) or {}).get("id") == code
                   for code,r in raw["data"].items())
    examples = []
    cards = [(s,"") for s in ["思緒清晰","思緒雜亂","耐心學習"]]
    for n in (0,4,MAX_BENCH):
        trace = [dict(event="combat_end", won=True, bench_count=n, bench_capacity=MAX_BENCH)]
        examples.append(dict(bench=n, cards=[c[0] for c in cards], result=compare(cards,"xp",trace)))
    return dict(guide_titles=len(names), title_unresolved=sorted(s for s in names if not identify(s)),
                full_resolved=resolved, examples=examples)


if __name__ == "__main__":
    result = dict(audit=audit(), simulation=run())
    (OUT / "simulation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    result["simulation"].pop("rows")
    print(json.dumps(result,ensure_ascii=False,indent=2))
