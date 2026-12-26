"""Record pre-combat observations from the frozen local PPO in TFTEnv only."""
from collections import Counter
import json

import tft_runtime
import torch
import numpy as np
from tft_ppo_brain import load_brain
from tft_ppo_env import A_END, A_BUY, A_SELL_BENCH, Shared, TFTEnv
from tft_augment_learning import ROOT

OUT = ROOT / "reports" / "augment_policy"


def snapshot(env, seed):
    def units(xs):
        return [[x.name, x.star, x.items] for x in xs]
    state = env.to_game_state()
    return dict(seed=seed, stage=state.stage, hp=env.hp, gold=env.gold, level=env.level,
                xp=env.xp, streak=env.streak, board=units(env.board), bench=units(env.bench),
                shop=env.shop, core=sorted(state.core_targets), bought=sorted(env.just_bought_names),
                sells=env.sells_this_round, actions=env.actions_this_round,
                opponent=float(env.S.base_curve[env.s_idx])*env.opponent_scale)


@torch.inference_mode()
def collect(n=60):
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_brain(ROOT / "ppo_best.pt", device)
    shared = Shared()
    active = {i: TFTEnv(shared, seed=i, low_hp_drill_prob=.4,
                        opponent_scale_range=(.9,1.3)) for i in range(41000,41000+n)}
    rows, shopping, offers = [], [], []
    while active:
        obs = torch.as_tensor(np.stack([e.obs() for e in active.values()]), device=device)
        masks = torch.as_tensor(np.stack([e.mask() for e in active.values()]), device=device)
        acts = net(obs, masks)[0].argmax(-1).tolist()
        for (i, env), a in zip(list(active.items()), acts):
            if not env.actions_this_round and (env.major,env.minor) in ((2,1),(3,2),(4,2)):
                offers.append(snapshot(env,i))
            if A_BUY <= a < A_SELL_BENCH and not (env.is_pve or env.is_carousel) and not env.bench:
                shopping.append(dict(snapshot(env,i),slot=a-A_BUY))
            if a == A_END and not (env.is_pve or env.is_carousel):
                rows.append(snapshot(env, i))
            if env.step(a)[2]:
                del active[i]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "states.json").write_text(json.dumps(rows,ensure_ascii=False), encoding="utf8")
    (OUT / "shopping.json").write_text(json.dumps(shopping,ensure_ascii=False), encoding="utf8")
    (OUT / "offers.json").write_text(json.dumps(offers,ensure_ascii=False), encoding="utf8")
    print("pre-buy",len(shopping),"offers",len(offers))
    print(net.total_neurons, device, len(rows),Counter(len(r["bench"]) for r in rows))
    print(Counter(r["stage"] for r in rows))


if __name__ == "__main__":
    collect()
