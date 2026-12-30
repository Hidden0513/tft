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


def targets(route, level):
    boards = route["lineups"]
    final = boards[str(max((int(k) for k in boards if int(k) <= level), default=route["target"]))]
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
        self.entry_options = {}
        self.unlock_trace = ""
        self.bonus = {}
        self.learning = False
        self.gear_impact = False

    def bought(self, name):
        if name:
            self.confirmed[name] = max(self.confirmed[name], self.copies[name]) + 1

    def sold(self, name):
        # Live sale OCR doesn't identify stars, so invalidate instead of guessing a refund.
        self.confirmed.pop(name,None)
        self.copies.pop(name,None)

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
        ranking = []
        for r in self.routes:
            name, carry, tank = r["name"], r["carry"], r["tank"]
            profile = self.profiles[name,lv]
            score = (r["stats"]["top4"]-.55)*3 - (r["stats"]["avg"]-4)*.35
            score += sum(p*(1.4 if board[n] else .8) for n,p in profile.items() if seen[n])
            score += sum(min(2,shop[n])*.32*p for n,p in profile.items())
            score += equipment_fit(self.parts,r["recipes"]) * (1.35 if lv <= 6 else .65)
            for n,w in ((carry,1.5),(tank,1.1)):
                score += w*(min(3,self.copies[n]) + .55*items[n] + .35*min(2,shop[n]))
            if self.learning and (self.formation_mode=="full" or
                                  sum(n in seen or n in shop for n in r["core"])>=2):
                missing,helpers=unlock_support(r,self.tracker,visible,seen)
                support[name]=(missing,helpers)
                fit=policy[name][str(max(2,lv))]
                if lv>=r["target"]-1:
                    score+=sum(.4*fit.get(n,0.) for n in seen)
                    score+=sum(1.1 for n in r["core"] if n in seen)
                    score-=1.8*len(missing)
                    score+=sum(1.1 for n in r["core"] if n in shop)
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
        carry,tank = r["carry"],r["tank"]
        main,front = self.copies[carry],self.copies[tank]
        self.panic = state.hp is not None and state.hp <= 28
        self.chasing = (r["target"] == 6 and lv == 6 and main < 9 and
                        (self.chasing or (turn >= 32 and main >= 4 and front >= 3)))
        # A shop sighting is reversible. Commit money only on owned evidence.
        gear = equipment_fit(self.parts,r["recipes"])
        self.committed = (self.chasing or main >= 9) if r["target"] == 6 else (
            (main >= 1 and front >= 1) or main >= 2 or (main >= 1 and gear >= 1.4)
            or (gear >= 2. and sum(n in seen for n in r["lineups"]["8"]) >= 2))
        self.ready = main >= (9 if r["target"] == 6 else 3) and front >= 3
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
        if (self.learning and r["name"] not in support and lv>=r["target"]-1
                and any(n in seen for n in r["core"]) and not self.panic):
            missing,helpers=unlock_support(r,self.tracker,visible,seen)
            self.missing=missing
            self.unlock_progress(state)
            held=(*state.board,*state.bench)
            if (len(set(missing).intersection(r["core"]))>=2 and
                    any(self.measure(held,s)>=s[1]-2 for s in self.unlock_goals)):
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
        self.unlock_finishers,self.unlock_trace = self.unlock_progress(state)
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
        return ranking

    def unit_weight(self, name):
        if not self.primary or not name:
            return 0., False
        return self.strong.get(name,0.), self.committed and name in self.primary["core"]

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
            notes.append(f" {name}需{minimum}等 {'異名星數' if key in STARS else '異名上場'}={count}/{need}"
                         f" 已見={','.join(sorted(field)) or '-'} 可補={','.join(sorted(waiting)) or '-'}")
            if state.level>=minimum and count<need:
                self.unlock_goals.append(spec)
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
        if "派克" not in self.missing or (state.hp or 0)<=45:
            return 0
        from tft_unlocks import SPEC
        lv,goal,_=SPEC["Pyke"]
        # A healthy two-core board can bank from the interest cap. Otherwise
        # buying level ten at ~60 gold repeatedly preempts the final unlock.
        close = (state.level>=9 and state.hp>=65 and self.last_core(state.board,"派克"))
        start = 50 if close else goal-20
        return goal if state.level>=lv and start<=state.gold<=goal+5 else 0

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
