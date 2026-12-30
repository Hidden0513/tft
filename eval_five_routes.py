"""Paired decision-level simulation. No input, OCR, online learning or model writes."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from tft_ppo_brain import load_brain
from tft_ppo_env import (Shared, TFTEnv, A_BUY, A_END, A_LEVEL, A_DEPLOY, A_SELL_BENCH,
                         A_SELL_BOARD, A_SWAP, MAX_BOARD)
from tft_think_engine import ThinkEngine


def play(engine, shared, seed, scale, *, on_round=None, on_combat=None, environment=TFTEnv):
    env = environment(shared, seed=seed, hide_guide=True, simulate_unlock_events=True, combat_v2=True,
                 opponent_scale_range=(scale,scale))
    if on_combat is not None:
        def capture(index, opponent):
            on_combat(env)
            return None
        env.opponent_board = capture
    engine.reset_match()
    if hasattr(engine,"shop_tracker"):
        engine.shop_tracker = env.unlocks
        env.engine = engine
    used, stage = [], None
    stats = Counter()
    while not env.done:
        state = env.to_game_state()
        if stage != state.stage:
            used,stage = [],state.stage
            if on_round is not None:
                on_round(env, engine, stage)
                state = env.to_game_state()
        mask = env.mask()
        engine.update_comp_routes(state)
        filled,_ = engine._simulate_best_board_fill(state.board,state.bench,state.level,
                                                   allow_swap=used.count("SWAP") < 2,
                                                   plan_pair="SWAP" not in used)
        if len(filled) > len(state.board):
            # Add a single unit, then replan. A simulated swap can change this slot.
            order = [i for i,u in enumerate(state.bench) if mask[A_DEPLOY+i]]
            if order:
                idx = next((i for i in order if state.bench[i] is filled[len(state.board)]), order[0])
                env.step(A_DEPLOY+idx)
                used.append("BENCH")
                continue
        elif filled != state.board:
            j = next(j for j,u in enumerate(filled) if u != state.board[j])
            i = state.bench.index(filled[j])
            action = A_SWAP+i*MAX_BOARD+j
            if mask[action]:
                env.step(action)
                used.append("SWAP")
                continue
        mask[A_SELL_BOARD:] = False
        if sum(x.startswith("SHOP_") for x in used) >= 10:
            mask[A_BUY:A_SELL_BENCH] = False
            mask[1] = False
        rec,_ = engine.deliberate_economy(state,used,mask)
        a = rec.ppo_action
        assert mask[a], (a,state)
        stats[rec.act_code] += 1
        taps = max(1,(state.gold-rec.expected_gold)//4) if a == A_LEVEL else 1
        for _ in range(taps):
            if env.done or env.to_game_state().stage != stage or not env.mask()[a]:
                break
            env.step(a)
            used.append(rec.act_code)
        if a == A_END and engine.five:
            stats[engine.five.primary["name"]] += 1
    return env.result["rank"],stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games",type=int,default=4)
    parser.add_argument("--seed",type=int,default=281550)
    parser.add_argument("--scale",type=float,default=1.18)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(3)
    shared = Shared()
    brain = load_brain(Path(__file__).with_name("ppo_best.pt"),device=args.device).eval()
    engines = [ThinkEngine(shared.catalog,ppo_brain=brain,ppo_shared=shared,autonomous=True,
                           device=args.device) for _ in range(2)]
    engines[1].enable_five_routes()
    ranks = [[],[]]
    for seed in range(args.seed,args.seed+args.games):
        for i,engine in enumerate(engines):
            rank,stats = play(engine,shared,seed,args.scale)
            ranks[i].append(rank)
            print(seed,("base","five")[i],rank,dict(stats),flush=True)
    for name,values in zip(("base","five"),ranks):
        print(name,"games",len(values),"rank",mean(values),"top4",sum(v<=4 for v in values))


if __name__ == "__main__":
    main()
