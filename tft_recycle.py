"""已驗證成裝的回收，以及獨立的一次性散件轉交測試。"""
from pathlib import Path
from time import sleep

import cv2
import numpy as np

from tft_board import COMPONENT_ITEMS, DEFENSIVE_COMPONENTS, bench_slot, roster


ITEMS = dict(COMPONENT_ITEMS)
ROWS = (277,330,383,436,489,542,595,647,700,753)


def gear(panel):
    return [panel[534:582,x-24:x+24] for x in (1731,1802,1873)]


def one_star(panel):
    b,g,r = map(int,panel[191,1802])
    return r>115 and r>g+35 and g>b+25 and b<65


def tiles(frame):
    return {y:frame[y-15:y+15,17:47] for y in ROWS}


def similarity(ref,tile):
    if tile.std()<22 or ref.std()<22:
        return 0.
    return max(float(cv2.matchTemplate(ref,cv2.resize(tile[n:len(tile)-n,n:len(tile)-n],
                     (30,30),interpolation=cv2.INTER_AREA),cv2.TM_CCOEFF_NORMED)[0,0]) for n in (0,2,4))


def matching(frame,ref):
    return {y for y,t in tiles(frame).items() if similarity(ref,t)>.83}


def locate_equipped(frame,board,ref):
    """只定位候選的第一個裝備圖示。仍須重開該格詳情確認棋名。"""
    hits=[]
    for x,y in board:
        crop=frame[y+5:y+40,x-46:x-10]
        if crop.shape[:2]!=(35,36):
            continue
        scores=[cv2.matchTemplate(crop,cv2.resize(ref,(size,size)),cv2.TM_CCOEFF_NORMED).max()
                for size in (16,18,20,22)]
        if max(scores)>.77:
            hits.append((x,y))
    if len(hits)==1:
        return hits[0]


def inspect_component(plan,panel):
    worn=[t for t in gear(panel) if t.std()>22]
    if len(worn)!=1 or plan.refs is None or not one_star(panel):
        return
    feat=cv2.resize(worn[0],(6,6),interpolation=cv2.INTER_AREA).flatten()
    errors=np.abs(plan.refs-feat).mean(1)
    kind=int(errors.argmin())
    if kind in ITEMS and errors[kind]<29:
        return kind,cv2.resize(worn[0],(30,30),interpolation=cv2.INTER_AREA)


def returned(before,after,ref):
    old = matching(before,ref)
    new = matching(after,ref)
    added = new-old
    if len(added)==1 and len(new)==len(old)+1:
        y = added.pop()
        if tiles(before)[y].std()<25:
            return y


def recipient_score(plan,name,kind):
    stats = plan.stats.get(name)
    if not stats or kind not in ITEMS:
        return 0
    fit = plan.guide.fit(ITEMS[kind],name)
    ranged = stats["range"]>2
    role=plan.labels.get(name,"")
    want_ranged = kind not in DEFENSIVE_COMPONENTS
    if not fit and ranged != want_ranged:
        return 0
    if kind in DEFENSIVE_COMPONENTS:
        role_hit = "坦克" in role
    elif kind in (5,6):
        role_hit = "法師" in role or "魔攻" in role
    elif kind == 8:
        role_hit = any(t in role for t in ("射手","法師","刺客"))
    else:
        role_hit = "射手" in role
    return 30*fit+12*role_hit+3*(name in plan.targets)+int(stats["cost"])


def disposable(plan,name):
    return (plan.targets and name in plan.stats and name not in plan.targets
            and name not in plan.roles.values() and plan.stats[name]["cost"]<=2
            and list(plan.known.values()).count(name)==1)


def recovery_candidate(plan, board, bench, level, protected=()):
    """Only consider a known cheap singleton already wearing a verified craft."""
    coach = getattr(plan, "formation_coach", None)
    if (not coach or not coach.primary or not level or level < 7 or plan.pending_pair
            or len(bench) < 2 or plan.collapsed(bench) or len(board) < level
            or len(plan.known) != len(bench)):
        return
    options = []
    for src in bench:
        name = plan.known.get(src[0])
        rec = plan.memory.lookup(src, False, name)
        slot = bench_slot(src[0])
        if (not name or name in protected or name in plan.targets or name in plan.roles.values()
                or list(plan.known.values()).count(name) != 1 or coach.reserve_role(name, level)
                or name not in plan.stats or plan.stats[name]["cost"] > 2
                or slot in plan.ghost_bench_slots or slot in plan.anvil_slots
                or rec.star != 1 or rec.candidate > 1 or rec.gear_source != "verified"
                or len(rec.gear) != 1 or rec.part):
            continue
        item, = rec.gear
        if item == "竊賊手套" or not any(r[3] == item for r in plan.recipes):
            continue
        available = []
        for pos in board:
            dest = plan.roles.get(pos)
            worn = plan.memory.lookup(pos, True, dest)
            if (dest in plan.stats and not worn.part and worn.slots < 3 and item not in worn.gear
                    and not plan._is_equip_blacklisted(pos)
                    and plan.guide.holder_fit(item, dest) > 0):
                available.append(pos)
        for pos in plan.gear_holders(item, available):
            dest = plan.roles[pos]
            options.append((plan.guide.holder_fit(item, dest), dest == coach.primary["carry"],
                            src, name, item, pos, dest))
    if options:
        return max(options)[2:]


def recover_craft(plan, choice, stage, used, inspect, read, guard, sell, drag,
                  confirmed_sale, confirm_space):
    """One bounded attempt. Never re-issue an unconfirmed sale or drag."""
    src, name, item, dst, dest = choice
    if "RECOVER_CRAFT" in used or "SELL_UNCONFIRMED" in used or "SELL" in used:
        return
    used.append("RECOVER_CRAFT")

    def stop(reason):
        print(f"[成裝回收] {stage} {name} {item} → {dest} {reason}")
        return False

    def details(pos, expected, field):
        if guard() and inspect(pos[0], pos[1]+48, field, verify_only=True) == expected and guard():
            return [tile for tile in gear(inspect.panel) if tile.std() > 22]

    def ready():
        tiles_worn = details(dst, dest, True)
        return tiles_worn is not None and len(tiles_worn) == len(plan.memory.lookup(dst, True, dest).gear) < 3

    if not ready():
        return stop("接手者或裝備格不符")
    worn = details(src, name, False)
    if (not worn or len(worn) != 1 or not one_star(inspect.panel)
            or getattr(plan, "panel_star", None) not in (None, (name,1)) or not guard(True)):
        return stop("候補棋名、一星或單件裝備未確認")
    ref = cv2.resize(worn[0], (30,30), interpolation=cv2.INTER_AREA)
    before = read()
    board, bench = roster(before)
    if (not plan.same_tile(src, bench) or not plan.same_tile(dst, board)
            or plan.known.get(src[0]) != name or plan.roles.get(dst) != dest
            or len(bench) != len(plan.known) or not any(t.std()<25 for t in tiles(before).values())
            or not guard()):
        return stop("盤面已變或道具欄無空位")
    used.append("SELL")
    if not sell(src):
        return stop("未送出出售")
    if not confirm_space(plan, bench, src[0], read, guard, used, sent=True):
        return stop("未確認騰位")
    confirmed_sale(name)
    first = read()
    sleep(.10)
    frames = (first, read())
    y = returned(before, frames[0], ref)
    if not guard() or not y or returned(before, frames[1], ref) != y:
        return stop("已騰位，未確認同圖示回到道具欄")
    if not ready() or not guard(True):
        return stop("已回收，暫留道具欄")
    now = read()
    target = plan.same_tile(dst, roster(now)[0])
    if not target or returned(before, now, ref) != y or not guard():
        return stop("已回收，拖曳前盤面改變")
    used.append("EQUIP")
    drag((32,y), (target[0],target[1]+48))
    final = details(target, dest, True)
    if (not final or len(final) != len(plan.memory.lookup(dst, True, dest).gear)+1
            or max(similarity(ref, t) for t in final) <= .71
            or matching(read(), ref) != matching(before, ref)):
        return stop("轉交結果未確認")
    plan.record_completed_item(dst, item)
    print(f"[成裝回收] {stage} {name} {item} → {dest} 騰位、回收、穿裝均已確認")
    return True


class RecycleTrial:
    def __init__(self,path):
        self.path = Path(path) if path else None
        if self.path:
            self.path.mkdir(exist_ok=True)
        self.state = "search"
        self.equipped_only = False
        self.ignored = set()
        self.attempts = 0
        self.tried = set()

    def log(self,stage,msg):
        label = "回收測試" if self.path else "回收轉交"
        print(f"[{label}] {stage} {msg}",flush=True)

    def save(self,name,frame,panel=False):
        if not self.path:
            return
        area = frame[170:657,1678:] if panel else frame[240:802,:76]
        cv2.imwrite(str(self.path/(name+".png")),area)

    @classmethod
    def from_sale(cls,plan,panel,before,after):
        """一般出售只處理售前詳情和新增欄位都確認的單件組件，不發起額外出售。"""
        worn=[t for t in gear(panel) if t.std()>22]
        if len(worn)!=1 or plan.pending_pair:
            return
        for kind,(_,y) in plan.components(after):
            ref=tiles(after)[y]
            if similarity(ref,worn[0])<.71 or returned(before,after,ref)!=y:
                continue
            job=cls(None)
            job.before=before
            job.ref=ref.copy()
            job.kind=kind
            job.state="target"
            return job

    def choose(self,plan,frame):
        candidates = []
        for kind,(_,y) in plan.components(frame):
            for pos,name in plan.roles.items():
                score = recipient_score(plan,name,kind)
                if score and name not in self.ignored:
                    candidates.append((score,kind,y,pos,name))
        return max(candidates,default=None)

    def run(self,plan,stage,frame,used,inspect,read,guard,drag,sell,hover):
        """每次只進行一項有副作用的動作，下一次從新畫面繼續。"""
        board,bench = roster(frame)
        if self.state in ("done","stop") or not board or not bench or not guard():
            return False
        def check(pos,field):
            if not guard():
                return
            view=read()
            a,b=roster(view)
            if not a or not b or plan.collapsed(b):
                return
            return plan.same_tile(pos,a if field else b)
        def details(pos,name,field=False):
            p=check(pos,field)
            if not p or inspect(p[0],p[1]+48,field)!=name or not guard():
                return
            return inspect.panel
        if self.state=="search":
            if not plan.targets or len(bench)<3 or "SELL" in used or "RECYCLE" in used or plan.pending_pair:
                return False
            pick=self.choose(plan,frame)
            holders=[(plan.stats[n]["cost"],x,y,n) for x,y in bench if (n:=plan.known.get(x))
                     and disposable(plan,n) and n not in self.tried]
            existing=[]
            for _,x,v,n in holders:
                if n not in plan.held:
                    continue
                k,_=plan.held[n]
                for pos,name in plan.roles.items():
                    score=recipient_score(plan,name,k)
                    if score and name not in self.ignored:
                        existing.append((score,k,pos,name,x,v,n))
            if existing:
                _,self.kind,self.dest,self.recipient,x,v,self.holder=max(existing)
                self.pos=(x,v)
                self.ref=plan.held[self.holder][1]
                self.original=None
                used.append("RECYCLE")
                panel=details(self.dest,self.recipient,True)
                if panel is None or any(t.std()>16 for t in gear(panel)):
                    self.ignored.add(self.recipient)
                    return True
                self.save("01-recipient-before",panel,True)
                self.state="equipped"
                self.log(stage,f"使用現有裝備 候補={self.holder} 組件={ITEMS[self.kind]} 接手={self.recipient} 定位={plan.labels.get(self.recipient)}")
                return True
            if self.equipped_only or not pick or not holders:
                return False
            _,kind,y,self.dest,self.recipient=pick
            _,x,v,self.holder=min(holders)
            self.pos=(x,v)
            self.kind=kind
            self.ref=tiles(frame)[y].copy()
            self.original=y
            used.append("RECYCLE")
            self.log(stage,f"候補={self.holder} 組件={ITEMS[kind]} 接手={self.recipient} 定位={plan.labels.get(self.recipient)} 攻略匹配={plan.guide.fit(ITEMS[kind],self.recipient)} 射程={plan.stats[self.recipient]['range']}")
            panel=details(self.dest,self.recipient,True)
            if panel is None or any(t.std()>16 for t in gear(panel)):
                self.ignored.add(self.recipient)
                self.log(stage,"接手棋子未確認空裝，略過")
                return True
            self.save("01-recipient-before",panel,True)
            self.state="prepare"
            return True
        if self.state=="prepare":
            p=check(self.pos,False)
            if not p or not disposable(plan,self.holder) or not check(self.dest,True) or self.original not in matching(frame,self.ref):
                self.state="search"
                return False
            panel=details(p,self.holder)
            if panel is None or not one_star(panel) or any(t.std()>16 for t in gear(panel)):
                self.tried.add(self.holder)
                self.state="search"
                self.log(stage,"候補未確認一星空裝，略過")
                return True
            self.save("02-holder-before",panel,True)
            self.save("03-bag-before",frame)
            hover(self.original,self.path/"04-tooltip.png")
            p=check(p,False)
            if not p or not guard(True) or self.original not in matching(read(),self.ref):
                return True
            self.state="equipped"
            drag((32,self.original),(p[0],p[1]+48))
            self.log(stage,"已嘗試暫放，下一步核對候補詳情")
            return True
        if self.state=="equipped":
            if "SELL" in used:
                return False
            panel=details(self.pos,self.holder)
            if panel is None:
                self.attempts+=1
                if self.attempts>=2:
                    self.state="stop"
                    self.log(stage,"未能核對暫放棋子，停止測試")
                return True
            self.save("05-holder-equipped",panel,True)
            sims=[similarity(self.ref,t) for t in gear(panel)]
            self.log(stage,f"賣前裝備相似度={max(sims):.3f}")
            if max(sims)<.71 or not one_star(panel) or not disposable(plan,self.holder) or sum(t.std()>20 for t in gear(panel))!=1:
                self.state="stop"
                self.log(stage,"未確認單一指定組件或候補不宜出售，取消")
                return True
            pos=check(self.pos,False)
            if not pos or not check(self.dest,True) or not guard(True):
                return True
            before=read()
            if self.original in matching(before,self.ref) or len(roster(before)[1])!=len(bench):
                self.state="stop"
                return True
            self.save("06-bag-equipped",before)
            used.append("SELL")
            self.state="stop"
            if not sell(pos):
                self.log(stage,"未送出出售指令")
                return True
            self.before=before
            self.old_count=len(bench)
            self.state="sold"
            self.log(stage,f"已送出出售 {self.holder}")
            return True
        if self.state=="sold":
            self.save("07-bag-returned",frame)
            y=returned(self.before,frame,self.ref)
            if not guard():
                return True
            repeat=read()
            freed=all(len(b)==self.old_count-1 and all(bench_slot(x)!=bench_slot(self.pos[0]) for x,_ in b)
                      for b in (bench,roster(repeat)[1]))
            if not y or not freed or y!=returned(self.before,repeat,self.ref):
                self.state="stop"
                self.log(stage,f"出售後未能雙重確認 空位={freed} 回收位置={y}")
                return True
            self.log(stage,f"兩幀確認空位及裝備回收 y={y} 相似度={similarity(self.ref,tiles(frame)[y]):.3f}")
            plan.blocked=False
            self.state="transfer"
            self.attempts=0
            return True
        if self.state=="target":
            options=[(recipient_score(plan,n,self.kind),p,n) for p,n in plan.roles.items()
                     if n not in self.ignored and p in board and recipient_score(plan,n,self.kind)>0]
            unscanned=[p for p in board if p not in plan.roles]
            if unscanned and used.count("RECOVER_INFO")<2 and (not options or max(options)[0]<12):
                x,y=unscanned[-1 if self.kind not in DEFENSIVE_COMPONENTS else 0]
                used.append("RECOVER_INFO")
                inspect(x,y+48,True)
                return True
            if not options:
                self.state="stop"
                self.log(stage,"沒有辨識到合適的接手者，保留組件")
                return False
            _,self.dest,self.recipient=max(options)
            self.state="transfer"
        if self.state=="transfer":
            y=returned(self.before,frame,self.ref)
            if not y or self.attempts>=2:
                self.state="stop"
                self.log(stage,"道具或接手者無法核對，停止轉交")
                return True
            self.attempts+=1
            panel=details(self.dest,self.recipient,True)
            if panel is None or any(t.std()>16 for t in gear(panel)):
                if self.path is None:
                    self.ignored.add(self.recipient)
                    self.state="target"
                return True
            dest=check(self.dest,True)
            if not dest or not guard(True) or returned(self.before,read(),self.ref)!=y:
                return True
            self.state="verify"
            self.attempts=0
            drag((32,y),(dest[0],dest[1]+48))
            self.log(stage,f"回收組件拖給 {self.recipient}")
            return True
        if self.state=="verify":
            panel=details(self.dest,self.recipient,True)
            if panel is None and guard():
                alternate=locate_equipped(frame,board,self.ref)
                if alternate and not plan.same_tile(self.dest,[alternate]):
                    self.log(stage,f"原格棋名不符，核對持有相同圖示的棋子 {alternate}")
                    panel=details(alternate,self.recipient,True)
            if panel is None and not plan.same_tile(self.dest,board) and guard(True) and 490<=self.dest[0]<=1440 and 300<=self.dest[1]<=627:
                # 裝備會讓血條上移。只讀取原格的詳情，禁止在缺少血條時拖動或出售。
                if inspect(self.dest[0],self.dest[1]+48,True,True)==self.recipient:
                    panel=inspect.panel
            if panel is None and self.attempts<1:
                self.attempts+=1
                return True
            if not self.attempts or not self.path or not (self.path/"08-bag-final.png").exists():
                self.save("08-bag-final",frame)
            sim=0.
            if panel is not None:
                self.save("09-recipient-final",panel,True)
                sim=max(similarity(self.ref,t) for t in gear(panel))
            ok=sim>.71 and matching(frame,self.ref)==matching(self.before,self.ref)
            self.log(stage,f"接手={self.recipient} 組件={ITEMS[self.kind]} 詳情相似度={sim:.3f} 轉交確認={ok}")
            self.state="done" if ok else "stop"
            return True
        return False
