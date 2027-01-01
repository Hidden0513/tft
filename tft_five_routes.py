"""Live S19 five-route coach. No screen I/O, no changes to the PPO observation space."""
from collections import Counter
import json
import math
from pathlib import Path

BOOK = Path(__file__).with_name("five_routes_s19.json")
ROUTES = ("KDA姬亞娜", "葛汎", "古典", "迅捷凱爾", "兔牛")


def phase(stage):
    try:
        major, minor = stage.split("-")
        return int(major)*10 + int(minor)
    except (ValueError, AttributeError):
        return 0


def equipment_fit(parts, recipes):
    # Use each component once. Three distinct completed items at most.
    if not parts:
        return 0.
    inventory = Counter(parts)
    best = 0.
    for mask in range(1, 1 << len(recipes)):
        need = Counter(k for i,pair in enumerate(recipes) if mask & (1 << i) for k in pair)
        hit = sum((need & inventory).values())
        best = max(best, .38*hit + (.65*mask.bit_count() if need <= inventory else 0.))
    return best


def lineup(route, level):
    boards = route["lineups"]
    return boards[str(max((int(k) for k in boards if int(k) <= level), default=route["target"]))]


def targets(route, level):
    final = lineup(route, level)
    transition = route["levels"][str(min(6, max(3, level)))]
    if level >= route["target"]:
        return {n: 1. if n in route["core"] else .68 for n in final}
    scores = {n: p for n,p in transition["weights"].items() if p >= .12}
    # There is no level-seven sample. Blend the level-six evidence into the target board.
    mix = .55 if level == 7 else .23 if level == 6 else .08
    for n in final:
        scores[n] = max(scores.get(n,0.), mix)
    for n in route["core"]:
        scores[n] = max(scores.get(n,0.), .9)
    return scores


class FiveCoach:
    def __init__(self, catalog, path=BOOK):
        book = json.loads(Path(path).read_text(encoding="utf8"))
        if book["schema"] != 1 or tuple(r["name"] for r in book["routes"]) != ROUTES:
            raise ValueError("五套陣容版本不符")
        self.routes = book["routes"]
        self.catalog = catalog
        self.formation_mode = "adaptive"
        self.patch = book["patch"]
        self.profiles = {}
        for r in self.routes:
            for lv in range(1,11):
                profile = targets(r,lv)
                if any(not catalog.get(n) for n in profile):
                    raise ValueError(f"棋名無法解析 {r['name']}")
                self.profiles[r["name"],lv] = profile
        self.reset()

    def reset(self):
        self.primary = None
        self.copies = Counter()
        self.confirmed = Counter()
        self.strong = {}
        self.chasing = False
        self.committed = False
        self.ready = False
        self.stable = False
        self.panic = False
        self.summary = ""
        self.plan = ""
        self.weights = {}
        self.parts = ()
        self.parts_stage = None
        self.tracker = None
        self.missing = []
        self.unlock_finishers = set()
        self.unlock_goals = []
        self.pending_goals = []
        self.reachable_goals = []
        self.unlock_margin = 0.
        self.finish_margin = 0.
        self.star_helpers = set()
        self.entry_options = {}
        self.mid_holds = set()
        self.mid_entries = {}
        self.mid_trace = ""
        self.graves_progress = None
        self.unlock_trace = ""
        self.bonus = {}
        self.learning = False
        self.gear_impact = False
        self.lineup_goals = ()
        self.lineup_gaps = frozenset()
        self.smeech_goal = 0
        self.early_holds = set()
        self.gear_targets = frozenset()

    def bought(self, name):
        if name:
            self.confirmed[name] = max(self.confirmed[name], self.copies[name]) + 1

    def sold(self, name):
        # Live sale OCR doesn't identify stars, so invalidate instead of guessing a refund.
        self.confirmed.pop(name,None)
        self.copies.pop(name,None)

    def _access_cost(self, state, route, visible):
        """Only forecast a one-action unlock from a real reserve and an open slot."""
        from tft_unlocks import SPEC, UNIQUE, STARS
        from tft_evaluator import unit_slots
        cost = 0.
        for name in set(route["core"]) | {route["tank"]}:
            key = self.tracker.lookup.get(name)
            if name in visible or self.tracker.allowed(name) or key in self.tracker.observed:
                continue
            traits = UNIQUE.get(key) or STARS.get(key)
            if traits and state.level >= SPEC[key][0] and state.bench:
                free = state.level - sum(unit_slots(u,self.catalog) for u in state.board)
                if free > 0:
                    members = {u.name for u in (*state.board,*state.bench)
                               if (info:=self.catalog.get(u.name)) and traits.intersection(info.traits)}
                    spec = (members, SPEC[key][1], key in STARS)
                    if (self.measure(state.board,spec) < spec[1] and any(
                            u.name in members and unit_slots(u,self.catalog) <= free
                            and self.measure((*state.board,u),spec) >= spec[1] for u in state.bench)):
                        cost -= 1.1
                        continue
            cost += 1.8
        # A route with no owned core is still exploratory. Two blocked
        # champions can progress in parallel and should not by themselves
        # make the only single-lock route the default.
        return min(1.8,cost) if not any(self.copies[n] for n in route["core"]) else cost

    def dual_access(self, state):
        """Can a Graves board meet both gates together without benching anyone?"""
        from itertools import combinations
        from tft_evaluator import unit_slots
        from tft_unlocks import STARS, UNIQUE, SPEC
        if not self.tracker or state.level < max(SPEC[k][0] for k in ("Vayne","Zac")):
            return False
        free = state.level - sum(unit_slots(u,self.catalog) for u in state.board)
        if free < 0 or not any(u.name=="葛雷夫" for u in state.board):
            return False
        specs = []
        for key,traits in (("Vayne",STARS["Vayne"]),("Zac",UNIQUE["Zac"])):
            if key in self.tracker.opened or key in self.tracker.observed:
                continue
            members = {u.name for u in (*state.board,*state.bench)
                       if (info:=self.catalog.get(u.name)) and traits.intersection(info.traits)}
            specs.append((members,SPEC[key][1],key=="Vayne"))
        if not specs:
            return True
        on = {u.name for u in state.board}
        reserves = [u for u in state.bench if u.name not in on and any(u.name in s[0] for s in specs)]
        for size in range(min(free,len(reserves),2)+1):
            for group in combinations(reserves,size):
                if (sum(unit_slots(u,self.catalog) for u in group)<=free
                        and all(self.measure((*state.board,*group),s)>=s[1] for s in specs)):
                    return True
        return False

    def _midgame(self, state, seen, board, shop):
        """Choose a small reserve from current evidence, not shop history."""
        self.mid_holds, self.mid_entries, self.mid_trace = set(), {}, ""
        self.graves_progress = None
        anchor = "葛雷夫" in seen
        partners = {"汎","札克"}.intersection(seen)
        late = state.level>=8
        offers = {"汎","札克"}.intersection(shop)-partners
        if (not self.learning or not self.tracker or (state.hp or 0)<=35 or self.chasing
                or state.level<6 or (anchor and len(partners)==2)):
            return {}
        if late and (not anchor or not offers or (state.level>8 and not partners)):
            return {}
        from tft_unlocks import UNIQUE, STARS, SPEC
        units = (*state.board,*state.bench)
        targets = {}
        for r in (() if late else self.routes):
            cores = set(r["core"])
            owned = cores.intersection(seen)
            if len(owned)>=2 and state.level<=r["target"] and (r["target"]!=6 or self.committed):
                targets[r["name"]] = 1.5 + .5*len(owned.intersection(board))
                for n in cores.intersection(shop)-owned:
                    self.mid_entries[n] = r["name"]
        # The Graves line has two locked 4-cost units. Both checkpoints
        # must be plausible before reserving its only unlocked anchor.
        offered = "葛雷夫" in shop and not anchor
        if not anchor and not offered and (state.level!=7 or self.committed):
            return targets
        counts, deployed, critical = [], [], set()
        for key,traits in (("Vayne",STARS["Vayne"]),("Zac",UNIQUE["Zac"])):
            members = {u.name for u in units if (info:=self.catalog.get(u.name))
                       and not traits.isdisjoint(info.traits)}
            spec = (members,SPEC[key][1],key=="Vayne")
            value = self.measure(units,spec)
            field = self.measure(state.board,spec)
            if key in self.tracker.opened or key in self.tracker.observed or self.tracker.names[key] in seen:
                field = value = SPEC[key][1]
            elif not late:
                for n in members-board.keys():
                    if self.measure([u for u in units if u.name!=n],spec)<min(value,spec[1]):
                        critical.add(n)
            counts.append(min(value,SPEC[key][1]))
            deployed.append(field)
        stars, distinct = counts
        # Refresh the evidence after each sale and level change. One anchor
        # alone may justify a shop option, never a late pivot bonus.
        if late:
            if min(counts)>=4:
                self.mid_entries.update(dict.fromkeys(offers,"葛汎"))
                self.mid_trace = f" 葛汎後續補核={sorted(offers)}"
            return targets
        # A shop sighting is not ownership. Only consider a pivot before
        # finding Graves when both gates are within one field step.
        near = min(counts)==5 and min(deployed)>=4 and not self.committed
        if not (anchor or offered or near):
            return targets
        self.graves_progress = stars, distinct
        self.mid_trace = f" 葛汎含候補=汎{stars}/5星,札克{distinct}/5種"
        if near or (anchor and min(counts)==5):
            # Two actionable gates make a stronger case than two shared
            # helpers with no available carry. Keep the pivot while waiting
            # for the shop to offer the newly unlocked units.
            targets["葛汎"] = 10. if near and (anchor or state.hp>=55) else 5.
            self.mid_holds.update(critical)
        if stars>=4 and distinct+int(offered)>=4:
            if anchor:
                if max(counts)==5:
                    targets.setdefault("葛汎",2.5)
                self.mid_holds.update(critical | {"葛雷夫"})
                for n in ("汎","札克"):
                    if n in shop and n not in seen:
                        self.mid_entries[n] = "葛汎"
            elif offered and (not self.committed or (self.primary and not board[self.primary["carry"]])):
                self.mid_entries["葛雷夫"]="葛汎"
                self.mid_holds.update(critical)
        return targets

    def rank(self, state, parts):
        lv = state.level
        turn = phase(state.stage)
        if parts or self.parts_stage != state.stage:
            self.parts = tuple(parts)
            self.parts_stage = state.stage
        board = Counter()
        items = Counter()
        seen = Counter()
        for u in state.board + state.bench:
            n = self.catalog.resolve(u.name)
            if n:
                seen[n] += 3**(u.star-1)
        for u in state.board:
            n = self.catalog.resolve(u.name)
            if n:
                board[n] += 1
                items[n] = max(items[n], u.items)
        # Visible units and purchases overlap. Count only a lower bound on ownership.
        self.copies = seen | self.confirmed
        shop = Counter(n for n in state.shop if n and self.catalog.get(n) and
                       self.catalog.get(n).cost <= state.gold)
        from tft_route_learning import profiles, unlock_support
        policy=profiles() if self.tracker is not None else {}
        self.gear_impact=self.tracker is not None
        self.learning=bool(policy) and self.formation_mode!="gear"
        self.missing,self.bonus=[],{}
        visible=set(self.copies) | {n for n in state.shop if n}
        support={}
        mid = self._midgame(state,seen,board,shop)
        ranking = []
        for r in self.routes:
            name, carry, tank = r["name"], r["carry"], r["tank"]
            profile = self.profiles[name,lv]
            score = (r["stats"]["top4"]-.55)*3 - (r["stats"]["avg"]-4)*.35
            score += mid.get(name,0.)
            score += sum(p*(1.4 if board[n] else .8) for n,p in profile.items() if seen[n])
            score += sum(min(2,shop[n])*.32*p for n,p in profile.items())
            score += equipment_fit(self.parts,r["recipes"]) * (1.35 if lv <= 6 else .65)
            for n,w in ((carry,1.5),(tank,1.1)):
                score += w*(min(3,self.copies[n]) + .55*items[n] + .35*min(2,shop[n]))
            # Apply the same access cost to every late line. Previously the
            # second anchor could *lower* the score by activating this penalty.
            if self.learning and lv>=r["target"]-1:
                score -= self._access_cost(state,r,visible)
                # Olaf and Yorick overlap both routes. Do not abandon a
                # reachable carry and tank solely because their helpers overlap.
                if name=="葛汎" and board["葛雷夫"] and self.dual_access(state):
                    score += 3.
            if self.learning and (self.formation_mode=="full" or (name=="葛汎" and name in mid) or
                                  sum(n in seen or n in shop for n in r["core"])>=2):
                missing,helpers=unlock_support(r,self.tracker,visible,seen)
                support[name]=(missing,helpers)
                fit=policy[name][str(max(2,lv))]
                if lv>=r["target"]-1:
                    score+=sum(.4*fit.get(n,0.) for n in seen)
                    score+=sum(1.1 for n in r["core"] if n in seen)
                    # An offer is weaker evidence than a real pair of distinct
                    # anchors. Never count a shop duplicate as another anchor.
                    score+=sum(.55 for n in r["core"] if n in shop and n not in seen)
                    if lv >= 7 and r["target"] >= 8 and self.late_anchors(r,seen,board,shop):
                        # Two different owned anchors plus a reachable third
                        # are worth one late pivot margin, once per snapshot.
                        score += 2.6
                    if lv >= r["target"]:
                        anchors = set(r["core"]).intersection(seen)
                        score += 1.5 * max(0, len(anchors)-1)
                        score += .75 * len(anchors.intersection(board))
            if r["target"] == 6:
                main, front = self.copies[carry], self.copies[tank]
                if turn >= 32 and lv >= 6:
                    if (main >= 4 and front >= 3) or self.chasing:
                        score += 5.
                    elif main < 9:
                        score -= 6. if lv >= 7 else 3.
                elif turn >= 25 and main >= 3 and front >= 2:
                    score += 1.5
                if lv >= 8 and main < 9:
                    score -= 7.
            ranking.append((score,r))
        ranking.sort(key=lambda entry: -entry[0])
        # Only pivot on material evidence. Re-reading the same frame never adds votes.
        if self.primary:
            old = next(x for x in ranking if x[1] is self.primary)
            margin = 2.6 if turn >= 32 else 1.0
            leader = ranking[0][1]
            if (self.learning and lv>=7 and not self.committed and not board[self.primary["carry"]]
                    and board["葛雷夫"] and leader["name"]=="葛汎"
                    and (seen["汎"] or seen["札克"])):
                margin = 0.
            if not self.committed and leader["name"] in mid and self.primary["name"] not in mid:
                margin = 0.
            if (self.learning and not self.committed and lv >= leader["target"]
                    and len(set(leader["core"]).intersection(seen)) >= 2
                    and len(set(self.primary["core"]).intersection(seen)) < 2):
                margin = 0.
            # A recipe-based commitment can outlive its carry. Only waive
            # inertia for a stronger line backed by actual units on this read.
            if (self.learning and lv >= 8 and leader["target"] >= 8
                    and not self.copies[self.primary["carry"]]
                    and len(set(self.primary["core"]).intersection(seen)) < 2
                    and self.late_anchors(leader, seen, board, shop)):
                margin = 0.
            if self.chasing or ranking[0][0] - old[0] < margin:
                ranking.remove(old)
                ranking.insert(0,old)
        no_core=not any(n in seen for route in self.routes for n in route["core"])
        active_learning = bool(policy) and self.formation_mode!="gear"
        if (active_learning and lv>=7 and (state.hp or 0)>28):
            # The first core may itself be locked. Compare a near-tied line
            # with a playable final prerequisite, even with no anchors yet.
            from tft_unlocks import UNIQUE,SPEC
            for score,route in ranking[:2]:
                if not no_core and (route is not ranking[0][1] or route["name"] in support):
                    continue
                if score<ranking[0][0]-.5:
                    continue
                missing,helpers=unlock_support(route,self.tracker,visible,seen)
                actionable=False
                for name in missing:
                    key=self.tracker.lookup.get(name)
                    if key not in UNIQUE or lv<SPEC[key][0] or name not in route["core"]:
                        continue
                    members={u.name for u in self.catalog.champs.values()
                             if not UNIQUE[key].isdisjoint(u.traits)}
                    deployed=members.intersection(board)
                    if (len(deployed)==SPEC[key][1]-1 and
                            (members-deployed).intersection(set(seen)|set(shop))):
                        actionable=True
                        break
                if actionable:
                    support[route["name"]]=missing,helpers
                    ranking.remove((score,route))
                    ranking.insert(0,(score,route))
                    break
        self.primary = r = ranking[0][1]
        if r["name"] in mid:
            self.mid_holds.update(set(r["core"]).intersection(seen))
        self.mid_entries = {n:route for n,route in self.mid_entries.items()
                            if route == r["name"] or
                            (n=="葛雷夫" and not board[r["carry"]]) or
                            (n in ("汎","札克") and lv>=8)}
        carry,tank = r["carry"],r["tank"]
        main,front = self.copies[carry],self.copies[tank]
        self.panic = state.hp is not None and state.hp <= 28
        anchored = any(n in seen for n in r["core"])
        on_route = lv>=r["target"] and sum(bool(board[n]) for n in r["core"])>=2
        self.unlock_margin = (3. if on_route and (state.hp or 0)>=55 else
                              1.5 if anchored and (state.hp or 0)>35 else 0.)
        # Allow a temporary loss only for one final step on a healthy two-core field.
        self.finish_margin = self.unlock_margin
        if (lv==7 and r["name"]=="葛汎" and self.graves_progress
                and min(self.graves_progress)==5 and (state.hp or 0)>=45):
            from tft_sim_trainer import objective_combat_power
            self.unlock_margin = 3.
            self.finish_margin = max(3.,min(7.,.06*objective_combat_power(state.board,self.catalog)))
        if (on_route and (state.hp or 0)>=55 and r["name"] in ("葛汎","迅捷凱爾")):
            from tft_sim_trainer import objective_combat_power
            # Only one final substitution may use this allowance. Late-game
            # boards are much stronger than the same lineup at level seven.
            power = objective_combat_power(state.board,self.catalog)
            self.finish_margin = max(self.unlock_margin,min(12.,power*(.08 if turn % 10 == 7 else .07)))
        self.chasing = (r["target"] == 6 and lv == 6 and main < 9 and
                        (self.chasing or (turn >= 32 and main >= 4 and front >= 3)))
        # A shop sighting is reversible. Commit money only on owned evidence.
        gear = equipment_fit(self.parts,r["recipes"])
        self.committed = (self.chasing or main >= 9) if r["target"] == 6 else (
            (main >= 1 and front >= 1) or main >= 2 or (main >= 1 and gear >= 1.4)
            or (gear >= 2. and sum(n in seen for n in r["lineups"]["8"]) >= 2))
        stars = {n:max((u.star for u in state.board if u.name==n and u.star_source!="unknown"),default=0)
                 for n in (carry,tank)}
        self.ready = stars[carry] >= (3 if r["target"] == 6 else 2) and stars[tank] >= 2
        self.stable = self.ready and items[carry] >= 3 and items[tank] >= 2
        if self.chasing:
            self.plan = "六等追星"
        elif self.ready:
            self.plan = "穩陣存錢" if self.stable else "補裝保血"
        elif lv >= 8:
            self.plan = "八等找雙核" if self.committed else "八等彈性補強"
        elif r["target"] == 6 and lv <= 6:
            self.plan = "留牌觀察" if lv < 6 else "未達追星，準備轉線"
        else:
            self.plan = "過渡存錢上八"
        self.strong = {n: p * (1. if self.committed else .28)
                       for n,p in self.profiles[r["name"],lv].items()}
        # Two anchors can both be locked (Vayne and Zac). Only expand the
        # selected line, and only if actual holdings can approach a gate.
        if (self.learning and r["name"] not in support and (lv>=r["target"]-1 or
                (lv==6 and r["name"]=="葛汎" and board["葛雷夫"]))
                and any(n in seen for n in r["core"]) and not self.panic):
            missing,helpers=unlock_support(r,self.tracker,visible,seen)
            self.missing=missing
            self.unlock_progress(state)
            held=(*state.board,*state.bench)
            two_locked = (len(set(missing).intersection(r["core"]))>=2 and
                          any(self.measure(held,s)>=s[1]-2 for s in self.unlock_goals))
            reachable_carry = (lv>=r["target"] and missing==[carry] and
                               any(self.measure(held,s)>=s[1] and self.measure(state.board,s)>=s[1]-2
                                   for s in self.unlock_goals))
            if two_locked or reachable_carry or (lv>=6 and r["name"]=="葛汎" and "汎" in missing):
                support[r["name"]]=missing,helpers
            else:
                self.missing=[]
        self.learning=r["name"] in support
        if self.learning:
            self.missing,helpers=support[r["name"]]
            fit=policy[r["name"]][str(max(2,lv))]
            anchors=set(r["core"]) | {carry,tank}
            strength=0. if lv<r["target"]-1 else .2 if self.panic else 1.
            formed=all(board[n] for n in r["core"])
            self.bonus={n:strength*(.9*fit.get(n,0.)+1.1*min(3,helpers[n])+
                        (4. if formed and n in r['core'] else 2.7 if n in anchors else 0.)) for n in set(fit)|set(helpers)|anchors}
        self.lineup_goals = ()
        self.lineup_gaps = frozenset()
        if self.learning and lv >= r["target"] and len(set(r["core"]).intersection(seen)) >= 2:
            # A promoted board can keep the base lineup while its new members
            # are unavailable. Buy toward the current level, not obsolete flex slots.
            current = frozenset(lineup(r,lv))
            base = frozenset(lineup(r,r["target"]))
            self.lineup_goals = (current,) if current == base else (current,base)
            self.lineup_gaps = current.difference(seen)
        self.plan_support(state,seen,board)
        self.unlock_finishers,self.unlock_trace = self.unlock_progress(state)
        if self.mid_entries or self.mid_holds:
            self.mid_trace += f" 留牌={sorted(self.mid_holds)} 可補={sorted(self.mid_entries)}"
        scores = [s for s,_ in ranking]
        # Display the commitment margin as part of the chosen line's preference.
        scores[0] = max(scores[0], scores[1]+.05)
        raw = [math.exp((s-scores[0])/2) for s in scores]
        self.weights = {entry[1]["name"]: v/sum(raw) for entry,v in zip(ranking, raw)}
        self.entry_options = {}
        if (policy and self.formation_mode!="gear" and not self.committed and not self.panic
                and len(state.bench)<=state.max_bench-2 and no_core):
            # Compare close alternatives before rerolling. A first anchor
            # needs two deployed partners, enough cash and a future bench slot.
            funded=lv>=8 and state.gold>=55
            for _,route in ranking[:3 if funded else 2]:
                if (lv<route["target"]-2 or (route["target"]==6 and lv>7)
                        or self.weights[route["name"]] < (.55 if funded else .8)*self.weights[r["name"]]):
                    continue
                partners=set(route["lineups"][str(route["target"])]) & board.keys()
                if len(partners)<2:
                    continue
                for n in route["core"]:
                    if n in shop and (funded or self.catalog.get(n).cost<=3):
                        self.entry_options[n]=route["name"]
        self.summary = (f"{r['name']} {self.plan} {carry}≈{main}張/{items[carry]}裝 "
                        f"{tank}≈{front}張/{items[tank]}裝" + (" 低血止損" if self.panic else ""))
        if self.learning:
            self.summary += " 待解鎖=" + ("、".join(self.missing) or "無")
            self.summary += self.unlock_trace
        if self.lineup_goals:
            current = self.lineup_goals[0]
            self.summary += (f" 本級場上={len(current.intersection(board))}/{len(current)}"
                             f" 未持有={'、'.join(sorted(self.lineup_gaps)) or '無'}")
        if self.smeech_goal:
            self.summary += f" 斯米奇有效羈絆={self.smeech_count(state.board)}/{self.smeech_goal}"
        if self.close_to_unlock(state):
            self.summary += f" 派克存金={state.gold}/85"
        if self.early_holds:
            self.summary += " 預留搭檔=" + "、".join(sorted(self.early_holds))
        self.summary += self.mid_trace
        return ranking

    def plan_support(self,state,seen,board):
        """Rebuild the plan from current holdings. No hypothetical unlocks."""
        from tft_unlocks import SPEC
        r=self.primary
        self.smeech_goal=0
        self.early_holds=set()
        self.gear_targets=frozenset()
        if (not self.learning or self.panic or state.level<r["target"]-1
                or (state.hp or 0)<45):
            return
        target=frozenset(lineup(r,state.level))
        anchors=set(r["core"]).intersection(seen)
        if ("斯米奇" in target and anchors and state.level>=SPEC["Smeech"][0]
                and not self.tracker.allowed("斯米奇") and "Smeech" not in self.tracker.observed
                and "斯米奇" not in seen and "斯米奇" not in state.shop):
            self.smeech_goal=SPEC["Smeech"][1]
        if len(anchors)<2:
            return
        if self.committed or len(anchors)==len(r["core"]):
            self.gear_targets=target
        if len(target.intersection(seen))<len(target)-4:
            return
        # Hold a distinct inexpensive partner early only if its shared trait
        # is already represented. Do not protect every extra copy of a flex.
        partners=set().union(*(self.catalog.get(n).traits for n in target.intersection(board)))
        self.early_holds={n for n in target-set(r["core"])-board.keys()
                          if self.catalog.get(n).cost<=3 and partners.intersection(self.catalog.get(n).traits)}

    def smeech_count(self,units):
        from tft_evaluator import combat_traits
        counts=combat_traits(units,self.catalog)
        return sum(counts.get(t,0)>=bp for t,bp in self.tracker.bps.items())

    def smeech_finish(self,before,after):
        return bool(self.smeech_goal and self.smeech_count(before)<self.smeech_goal<=self.smeech_count(after))

    def unit_weight(self, name):
        if not self.primary or not name:
            return 0., False
        return self.strong.get(name,0.), self.committed and name in self.primary["core"]

    @staticmethod
    def late_anchors(route, seen, board, shop):
        cores = set(route["core"])
        owned = cores.intersection(seen)
        return (len(owned) >= 2 and bool(owned.intersection(board))
                and cores <= owned.union(shop))

    def missing_anchor(self, state, name):
        r = self.primary
        if (not r or state.level < 7 or r["target"] < 8 or name not in r["core"]
                or self.copies[name]):
            return False
        field = {u.name for u in state.board if u.name}
        owned = field.union(u.name for u in state.bench if u.name)
        return (bool(field.intersection(r["core"])) and
                (name == r["carry"] or r["carry"] in field or len(owned.intersection(r["core"])) >= 2))

    def need(self, name, pending=0):
        r = self.primary
        if name not in r["core"] and name not in (r["tank"],r["carry"]):
            return False
        if not self.committed and name not in (r["carry"],r["tank"]):
            return False
        chase = (r["target"] == 6 and name == r["carry"]) or (self.chasing and name == r["tank"])
        return self.copies[name] + pending < (9 if chase else 3)

    def formation_trace(self, state):
        """Snapshot only. Purchased copies, duplicates and shop offers are not deployed cores."""
        field = {u.name for u in state.board if u.name}
        reserve = {u.name for u in state.bench if u.name} - field
        rows = []
        for route in self.routes:
            core = route["core"]
            waiting = [n for n in core if n in reserve]
            unseen = [n for n in core if n not in field and n not in reserve]
            deployed = sum(n in field for n in core)
            rows.append(f"{route['name']}={deployed}/{len(core)} 候補={'、'.join(waiting) or '-'} "
                        f"未見={'、'.join(unseen) or '-'}")
        return f"五陣場上核心=[{' | '.join(rows)}] 未知場上={sum(not u.name for u in state.board)}"

    def unlock_progress(self, state):
        """Observed field only. Never award a lock for a simulated deployment."""
        from tft_unlocks import UNIQUE, STARS, SPEC
        self.unlock_goals = []
        self.pending_goals = []
        self.reachable_goals = []
        self.star_helpers = set()
        if not self.tracker or not self.primary:
            return set(),""
        finishers,notes = set(),[]
        for name in self.missing:
            key = self.tracker.lookup.get(name)
            snapshot=getattr(self.tracker,"hud_field",{}).get(key)
            if snapshot:
                notes.append(f" {name}面板@{snapshot[0]}={snapshot[2]}/{SPEC[key][1]}")
            if key not in UNIQUE and key not in STARS:
                if key in SPEC:
                    v = self.tracker.progress.get(key)
                    notes.append(f" {name}進度={v[1] if v else '?'}/{SPEC[key][1]}")
                continue
            minimum,need,_ = SPEC[key]
            traits = UNIQUE.get(key) or STARS[key]
            members = {u.name for u in self.catalog.champs.values() if traits.intersection(u.traits)}
            spec = (members,need,key in STARS)
            field = {u.name for u in state.board if u.name in members}
            count = self.measure(state.board,spec)
            waiting = {u.name for u in state.bench if u.name in members}-field
            held = self.measure((*state.board,*state.bench),spec)
            notes.append(f" {name}需{minimum}等 {'異名星數' if key in STARS else '異名上場'}={count}/{need}"
                         f" 含候補={held} 已見={','.join(sorted(field)) or '-'} 可補={','.join(sorted(waiting)) or '-'}")
            if state.level>=minimum and count>=need:
                self.pending_goals.append(spec)
            if key=="Vayne" and state.level>=minimum-1 and held<need:
                self.star_helpers.update(members - field - waiting)
            if state.level>=minimum and count<need:
                self.unlock_goals.append(spec)
                if held>=need:
                    self.reachable_goals.append(spec)
                for u in state.bench:
                    if u.name in waiting and self.measure((*state.board,u),spec)>=need:
                        finishers.add(u.name)
        return finishers,"".join(notes)

    @staticmethod
    def measure(board,spec):
        members,_,stars = spec
        distinct = {}
        for u in board:
            if u.name in members:
                value = (u.star if u.star_source!="unknown" else 0) if stars else 1
                distinct[u.name] = max(distinct.get(u.name,0),value)
        return sum(distinct.values())

    def completes(self,before,after):
        return any(self.measure(before,s)<s[1]<=self.measure(after,s) for s in self.unlock_goals)

    def gate_swap(self, before, after, incoming, outgoing, gain):
        """Reward final steps, keeping the qualifying units until the field is read."""
        if not self.learning or self.primary["name"] not in ("葛汎","迅捷凱爾"):
            return None
        cores = self.primary["core"]
        if outgoing in cores or gain < -self.finish_margin:
            return None
        for spec in self.unlock_goals:
            if incoming not in spec[0]:
                continue
            old, new = self.measure(before,spec), self.measure(after,spec)
            if old < spec[1] <= new:
                return gain + max(3., self.finish_margin+1.)
            if gain < -self.unlock_margin:
                continue
            if new > old and self.unlock_margin and spec in self.reachable_goals and (
                    spec[2] or incoming in cores):
                return gain + 4.5
            if (self.unlock_margin and new > old and gain >= -1.5
                    and (spec[2] or new == spec[1]-1)):
                return gain + 2.
        return None

    def last_core(self,board,name):
        if not self.learning or not self.primary or name not in self.primary["core"]:
            return False
        return set(self.primary["core"])-{u.name for u in board}=={name}

    def spare_helper(self, state):
        """Find redundant bench copies for distinct-unit unlocks only."""
        from tft_unlocks import UNIQUE
        if not self.tracker or not self.primary:
            return None
        carry = self.primary["carry"]
        traits = UNIQUE.get(self.tracker.lookup.get(carry))
        if not traits or carry not in self.missing or self.copies[carry]:
            return None
        for name in self.primary["core"]:
            unit = self.catalog.get(name)
            if (not unit or unit.cost>2 or traits.isdisjoint(unit.traits)
                    or name in state.shop or any(u.name==name for u in state.board)):
                continue
            pair = [u for u in state.bench if u.name==name]
            if len(pair)==2 and all(u.star==1 and u.star_source!="unknown" and not u.items
                                    and not u.item_names and not u.component for u in pair):
                return name
        return None

    def reserve_role(self, name, level):
        """Only the current route and its active transition justify holding a reserve."""
        r = self.primary
        if not r or not name:
            return ""
        if name in self.mid_holds:
            return "六七等轉陣"
        if name in self.early_holds:
            return "預留羈絆搭檔"
        if name in r["core"] or name in (r["carry"], r["tank"]):
            return "主陣核心"
        if self.bonus.get(name, 0.) >= 2.:
            return "解鎖或成型"
        if self.profiles[r["name"],level].get(name, 0.) >= .28:
            return "當前陣容"
        return ""

    def swap_score(self, incoming, outgoing, gain, duplicate):
        if self.learning and any(self.bonus.values()):
            margin=self.bonus.get(incoming,0.)-self.bonus.get(outgoing,0.)
            value=gain+margin+(.75 if duplicate else 0.)
            if value < .5 or gain < (0. if self.panic else -min(1.5,max(0.,margin))):
                return None
            return value
        if gain < (0. if duplicate else .5):
            return None
        change = self.strong.get(incoming,0.) - self.strong.get(outgoing,0.)
        score = gain + change + (.75 if duplicate else 0.)
        return score if score > 0 or duplicate else None

    def close_to_unlock(self, state):
        # Pyke also belongs to the Graves lineup outside its three core slots.
        graves = (self.lineup_goals and self.primary["name"]=="葛汎" and state.level>=8
                  and (phase(state.stage)>=51 or state.level>=9)
                  and (state.hp or 0)>=(50 if state.gold>=80 else 65)
                  and len(set(self.primary["core"]).intersection(u.name for u in state.board))>=2)
        if graves and state.gold<85:
            # A visible missing core or a helper that can open a core this
            # round has priority over starting a multi-round savings plan.
            if any(n in self.lineup_gaps and n in self.primary["core"] for n in state.shop):
                return 0
            from tft_evaluator import UnitState
            if any(n and self.completes(state.board,(*state.board,UnitState(n))) for n in state.shop):
                return 0
        flex = (self.lineup_goals and "派克" in self.lineup_gaps and (len(self.lineup_gaps)<=3 or graves)
                and self.tracker and not self.tracker.allowed("派克")
                and "Pyke" not in self.tracker.observed and "派克" not in state.shop)
        if ("派克" not in self.missing and not flex) or (state.hp or 0)<=45:
            return 0
        from tft_unlocks import SPEC
        lv,goal,_=SPEC["Pyke"]
        # A healthy two-core board can bank from the interest cap. Otherwise
        # buying level ten at ~60 gold repeatedly preempts the final unlock.
        close = (state.level>=9 and state.hp>=65 and self.last_core(state.board,"派克"))
        start = 50 if close or graves else goal-20
        return goal if state.level>=lv and start<=state.gold else 0

    def budget(self, state, base):
        goal=self.close_to_unlock(state)
        if goal:
            return goal
        if self.panic:
            return 0
        if self.chasing:
            return 50 if (state.hp or 100) > 45 else 20
        if state.level >= 8 and self.committed and not self.ready:
            return 12 if state.gold < 40 else 16
        return base

    def xp_allowed(self, state, remaining):
        if (goal:=self.close_to_unlock(state)) and remaining < goal:
            return False
        if self.chasing:
            return False
        if self.panic:
            return True
        if not self.committed:
            return True
        if state.level == 7 and self.primary["target"] == 8:
            # Prefer 40 after XP. A falling board can take an earlier stabilizing level.
            if (state.hp or 100) > 45 and phase(state.stage) < 43:
                return remaining >= 40
            return remaining >= 12
        if state.level >= 8 and not self.ready:
            return remaining >= (12 if phase(state.stage) >= 51 else 40)
        return True

    def can_roll(self, state, reserve, used):
        if (goal:=self.close_to_unlock(state)) and state.gold-2 < goal:
            return False
        if goal and state.level==8 and self.primary and self.primary["name"]=="葛汎":
            # The shop cannot contain Pyke before a qualifying combat.
            # Keep the excess for the deferred level and its more expensive shop.
            return False
        if self.stable or (self.ready and not self.panic):
            # A finished carry/tank pair need not freeze the rest of a late board.
            # Let the normal gain estimate decide, with cash left for a purchase.
            return (state.level >= 8 and phase(state.stage) >= 51
                    and state.gold-2 >= max(50,reserve)+5 and used.count("D_REROLL") < 3)
        if self.panic:
            return used.count("D_REROLL") < 6
        if not self.committed:
            return used.count("D_REROLL") < 5
        if state.level < 8 and not self.chasing:
            return False
        # Do not exhaust the budget in one read sequence. Revisit after combat.
        cap = 3 if self.chasing or state.hp is None or state.hp > 45 else 5
        if state.level == 8 and phase(state.stage) >= 51 and (state.hp or 100) > 45:
            reserve = max(reserve, 50)
        return used.count("D_REROLL") < cap and state.gold-2 >= reserve

    def roll_value(self, state, ordinary_gain, visible_upgrade, probabilities=None, price=None):
        if not self.committed:
            return ordinary_gain
        after = state.gold - 2
        odds = self.catalog.odds_for(state.level)
        chance = 0.
        for n in dict.fromkeys((*self.primary["core"],self.primary["tank"],self.primary["carry"])):
            unit = self.catalog.get(n)
            if not self.need(n) or not unit or (price(unit) if price else unit.cost) > after:
                continue
            if len(state.bench) >= state.max_bench and self.copies[n] % 3 != 2:
                continue
            if self.chasing and n not in (self.primary["carry"],self.primary["tank"]):
                continue
            if probabilities is not None:
                chance += probabilities.get(n,0.)
            elif 1 <= unit.cost <= len(odds):
                chance += odds[unit.cost-1]/max(1,len(self.catalog.by_cost[unit.cost]))
        # The value of a draw competes with guaranteed visible upgrades, never a forced click.
        bonus = (1-(1-min(chance,1.))**5)*4 if not visible_upgrade else 0.
        return max(ordinary_gain,bonus)

    def bind(self, plan):
        guide = getattr(plan,"guide",None)
        if not self.primary or not guide:
            return
        r = self.primary
        plan.formation_coach = self
        # A per-match Guide owns its mapping. Never mutate the shared source snapshot.
        if guide.comp.get("id") != r["id"] or guide.comp.get("boards") is not r["boards"]:
            guide.comps[r["name"]] = {**guide.comps.get(r["name"],{}),
                                     **{k:r[k] for k in ("name","id","boards","itemModel")}}
            guide.comp = {}
            guide.choose(r["name"])
