"""Offline S19 unlock practice. Predict consequences of candidate moves.

Training labels come from UnlockTracker on simulated post-move states. No
policy, optimizer, reward, observations or mask in the production PPO are
updated. The release bundles four one-step heads. No demonstration actions.
"""
from __future__ import annotations

from collections import Counter
from random import Random
from pathlib import Path
import json

import tft_runtime  # set up local CUDA before importing torch
import numpy as np
import torch
from torch import nn

from tft_evaluator import UnitState
from tft_ppo_env import A_END, A_REROLL, A_SWAP, MAX_BOARD, STAGES, Shared, TFTEnv
from tft_unlocks import EXCLUDES, UnlockTracker, metadata

TARGETS = ("Seraphine", "AkaliKDA", "Mordekaiser", "Smeech")


def features(cat, units, group, target, level, stage, rolls, action, blocked):
    """No completion flag or threshold. Retain distributions, not target totals."""
    if target == "Seraphine":
        return [rolls/4, float(stage in ("1-1","1-2","1-3","1-4","2-1","2-2","2-3")),
                float(action == A_REROLL)]
    info = {}
    stars = Counter()
    for u in units:
        c = cat.champs[u.name]
        info[c.key] = c
        stars[c.key] = max(stars[c.key], u.star)
    if target == "Smeech":
        counts = Counter()
        for k, c in info.items():
            counts.update(set(c.traits) | ({"Collab"} if k in group else set()))
        counts["KDA"] = sum(stars[k] for k, c in info.items() if "KDA" in c.traits)
        bp = metadata()[1]
        # Anonymous trait counts by first breakpoint.
        return [level / 10] + [sum(counts[t] >= b for t,b in bp.items() if b == tier)/8
                               for tier in (1,2,3)]
    trait = "KDA" if target=="AkaliKDA" else "Pentakill"
    bins = Counter(stars[k] for k, c in info.items() if trait in c.traits)
    return [bins[i]/6 for i in (1,2,3)] + [float(blocked)]


def options(env, target):
    """Enumerate legal one-action probes. No modification of the environment."""
    legal = env.mask()
    actions = [A_END]
    if target == "Seraphine":
        if legal[A_REROLL]:
            actions.append(A_REROLL)
    else:
        actions += [int(i)+A_SWAP for i in np.flatnonzero(legal[A_SWAP:])]
    for action in actions:
        board = list(env.board)
        if action >= A_SWAP:
            i,j = divmod(action-A_SWAP, MAX_BOARD)
            board[j] = env.bench[i]
        yield action, board


def encode(env, target, action, board):
    return features(env.cat, board, env.event_sim.group, target, env.level,
                    STAGES[env.s_idx], env.unlocks.totals["early_rolls"], action,
                    target=="AkaliKDA" and "AkaliTrueDamage" in env.unlocks.opened)


def outcome(env, target, action, board):
    check = UnlockTracker(env.cat)
    check.opened.update(env.unlocks.opened)
    if target == "Seraphine":
        check.totals["early_rolls"] = env.unlocks.totals["early_rolls"]
        if action == A_REROLL:
            check.reroll(STAGES[env.s_idx])
    else:
        check.board(board, env.level, combat=True, collab=env.event_sim.group)
    return int(target in check.opened)


def scenario(env, target, rng):
    """Challenge distribution, not games from 1-1. No locked units in starting pool."""
    env.reset(rng.randrange(2**31))
    early = target == "Seraphine"
    stage = rng.choice(("2-1","2-2","2-3","2-5")) if early else rng.choice(("5-1","5-2","5-3"))
    env.s_idx = STAGES.index(stage)
    env.major,env.minor = map(int,stage.split("-"))
    env.is_pve = env.is_carousel = False
    env.level = 4 if early else rng.choice((8,9,10))
    env.gold = 25
    env.xp = 0
    cat = env.cat
    open_set = [c for c in cat.champs.values() if env.unlocks.allowed(c.name)
                and c.slots==1 and (not early or c.cost <= 2)]
    trait = {"AkaliKDA":"KDA","Mordekaiser":"Pentakill"}.get(target)
    if trait:
        team = [c for c in open_set if trait in c.traits]
        others = [c for c in open_set if trait not in c.traits]
        rng.shuffle(team)
        cards = team + rng.sample(others, env.level+2-len(team))
        if target=="AkaliKDA" and rng.random()<.1:
            env.unlocks.opened.add("AkaliTrueDamage")
    elif target == "Smeech":
        # Sample trait-dense starting rosters. Never prescribe a swap or pick
        # an action for the learner. All placements are shuffled afterwards.
        pool = list(open_set)
        cards = []
        bp = metadata()[1]
        counts = Counter()
        traits = {c.key:set(c.traits) | ({"Collab"} if c.key in env.event_sim.group else set())
                  for c in pool}
        for _ in range(env.level+2):
            candidates = rng.sample(pool, rng.choice((1, 5, 10)))
            def density(c):
                return sum((1 + counts[t]) / bp[t] for t in traits[c.key]
                           if t in bp and counts[t] < bp[t])
            card = max(candidates, key=density)
            counts.update(traits[card.key])
            cards.append(card)
            pool.remove(card)
    else:
        cards = rng.sample(open_set,env.level+2)
    rng.shuffle(cards)
    units = [UnitState(c.name, star=rng.choice((1,2,2,2,3)) if trait and trait in c.traits
                       and c.cost<4 else rng.choice((1,2))) for c in cards]
    env.board,env.bench = tuple(units[:-2]),tuple(units[-2:])
    if early:
        for _ in range(rng.choice((0,1,2,3,3,3))):
            env.unlocks.reroll("2-1")
    env._refresh()


def collect(shared, target, count, seed, exclude):
    rng = Random(seed)
    env = TFTEnv(shared, seed=seed, hide_guide=True, simulate_unlock_events=True)
    saved = []
    positives = 0
    for attempt in range(count*120):
        scenario(env, target, rng)
        signature = (target,tuple(sorted((u.name,u.star) for u in env.board)),
                     tuple(sorted((u.name,u.star) for u in env.bench)))
        if signature in exclude:
            continue
        moves = list(options(env,target))
        labels = [outcome(env,target,a,b) for a,b in moves]
        if labels[0]:
            continue  # Already satisfied at combat start.
        positive = any(labels)
        if positive and positives >= count//2:
            continue
        if not positive and len(saved)-positives >= count-count//2:
            continue
        exclude.add(signature)
        positives += int(positive)
        xs = [encode(env,target,a,b) for a,b in moves]
        saved.append((xs,labels,[a for a,b in moves],attempt))
        if len(saved)==count:
            return saved
    raise ValueError((target, 'insufficient distinct boards',len(saved),positives))


def net(width):
    return nn.Sequential(nn.Linear(width,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,1))


def practice(target, shared, output, device, ntrain=768, ntest=192):
    i = TARGETS.index(target)
    seed = 197811000+i*100
    test_seed = seed+53
    torch.manual_seed(seed)
    seen = set()
    train = collect(shared,target,ntrain,seed,seen)
    test = collect(shared,target,ntest,test_seed,seen)
    xs = torch.tensor([x for g in train for x in g[0]],device=device,dtype=torch.float32)
    ys = torch.tensor([y for g in train for y in g[1]],device=device,dtype=torch.float32)
    model = net(xs.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.016)
    lossfn = nn.BCEWithLogitsLoss(pos_weight=(len(ys)-ys.sum())/ys.sum())
    for _ in range(420):
        opt.zero_grad(set_to_none=True)
        loss = lossfn(model(xs).flatten(),ys)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    path = output / (target+'.pt')
    torch.save({'target':target,'width':xs.shape[1],'state':model.cpu().state_dict(),
                'seed':seed,'version':1},path)
    predictor = load_head(path)
    # Recreate every validation board and execute only in an isolated copy.
    rng = Random(test_seed)
    env = TFTEnv(shared,seed=test_seed,hide_guide=True,simulate_unlock_events=True)
    hits = fp = correct = num = 0
    chance = 0.
    prev = -1
    for rows,labels,actions,attempt in test:
        for _ in range(prev+1,attempt+1):
            scenario(env,target,rng)
        prev = attempt
        scores = score_actions(predictor,env)
        assert list(scores)==actions
        best = max(scores,key=scores.get)
        idx = actions.index(best)
        correct += sum((s>=0)==bool(y) for s,y in zip(scores.values(),labels))
        num += len(labels)
        fp += int(not any(labels) and scores[best]>=0)
        if any(labels):
            chance += sum(labels)/len(labels)
        env.step(best)
        if best!=A_END and not env.done:
            env.step(A_END)
        did = target in env.unlocks.opened
        if did!=bool(labels[idx]):
            raise AssertionError((target,attempt,actions[idx],did,labels[idx]))
        hits += int(did)
    return dict(target=target,train_seed=seed,test_seed=test_seed,training_groups=ntrain,
                training_examples=len(ys),test_groups=ntest,action_examples=num,correct=correct,
                solvable=ntest//2,completed=hits,false_alarm_groups=fp,
                uniform_expected=round(chance,2),loss=float(loss.detach().item()))


def load_head(path):
    weights = torch.load(path,map_location='cpu',weights_only=True)
    if weights['version']!=1 or weights['target'] not in TARGETS:
        raise ValueError('incompatible unlock head')
    # Loading a diagnostic must not advance the RNG used by the policy.
    with torch.random.fork_rng(devices=[]):
        model = net(weights['width'])
    model.load_state_dict(weights['state'])
    return weights['target'],model.eval()


@torch.inference_mode()
def score_actions(predictor,env):
    target,model = predictor
    moves = list(options(env,target))
    data = torch.tensor([encode(env,target,a,b) for a,b in moves],dtype=torch.float32)
    return {a:s for (a,b),s in zip(moves,model(data).flatten().tolist())}


class UnlockObserver:
    """Local inference for offline PPO episodes. Observe only, never call step."""
    def __init__(self, directory=None):
        if directory is None:
            directory = Path(__file__).resolve().parent / "models/unlocks"
        self.heads = {}
        for key in TARGETS:
            head = load_head(Path(directory)/(key+".pt"))
            if head[0] != key:
                raise ValueError("Wrong unlock predictor")
            self.heads[key] = head

    def probe(self, env):
        if env.done or env.event_sim is None or env.is_carousel:
            return {}
        hits = {}
        for key, predictor in self.heads.items():
            if (key in env.unlocks.opened or EXCLUDES.get(key) in env.unlocks.opened
                    or (env.unlocks.conflict and key in EXCLUDES)):
                continue
            if key != "Seraphine" and env._board_slots() != env.level:
                continue  # Auto-fill would also change the board.
            scores = score_actions(predictor, env)
            if scores[A_END] >= 0:
                continue  # No need for a move.
            action = max(scores, key=scores.get)
            if scores[action] >= 0:
                hits[key] = action
        return hits


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    results = []
    shared = Shared()
    for key in TARGETS:
        result = practice(key,shared,args.output,args.device)
        print(result,flush=True)
        results.append(result)
        (args.output/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
