"""獨立 TFT 備戰期。所有座標以本場 1920 x 1057 內容區為基準。"""
import json
from tft_strategy import Guide, merged_stars
import re
from pathlib import Path
import cv2
import numpy as np
from tft_auto_queue import read_ocr, normalize


def canonical(frame):
    if frame.shape[:2]==(1057,1920):
        return frame
    return cv2.resize(frame,(1920,1057),interpolation=cv2.INTER_AREA)


def correct_teams(frame, dets):
    """黃綠/紅色短橫條輔助辨識。缺少明確血條時保留原判。"""
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    bars = []
    green = cv2.inRange(hsv,(42,105,90),(85,255,255))
    red = cv2.inRange(hsv,(0,145,95),(7,255,255)) | cv2.inRange(hsv,(173,145,95),(179,255,255))
    for team,mask in (("my_unit",green),("enemy_unit",red)):
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
        for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 34<=w<=70 and 3<=h<=8 and n>.80*w*h and 330<x<1570 and 70<y<740:
                bars.append((team,x+w/2,y))
    seen = dets["my_unit"]+dets["enemy_unit"]
    own = len(dets["my_unit"])
    dets["my_unit"],dets["enemy_unit"] = [],[]
    for i,b in enumerate(seen):
        votes = {team for team,x,y in bars if abs(x-b[0]*1920)<39 and 6<b[1]*1057-y<92}
        team = votes.pop() if len(votes)==1 else ("my_unit" if i<own else "enemy_unit")
        dets[team].append(b)


def bench_slot(x):
    return round((x-408)/121)


def bench_bars(mask,hsv):
    # 每格只採信一條接近全寬的水平綠條。分段線和連到角色的綠像素會破壞原始連通區的外框。
    strip = mask[640-320:741-320]
    strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((1,9),np.uint8))
    strip = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((1,45),np.uint8))
    slots = {}
    for x,y,w,h,n in cv2.connectedComponentsWithStats(strip)[2][1:]:
        if not (54<=w<=72 and 3<=h<=9 and n>=.8*w*h):
            continue
        x,y = int(x+340+w//2),int(y+640+h//2)
        slot = bench_slot(x)
        if 0<=slot<9 and abs(x-(408+121*slot))<=25 and 648<=y<=733:
            slots[slot] = (x,y) if slot not in slots else None
    # 血條接到星級圖示時外框會過寬。用格子中心的亮綠橫線與上下暗邊補驗。
    for slot in set(range(9))-slots.keys():
        cx = 408+121*slot
        cols = slice(cx-340-42,cx-340+42)
        tile = hsv[640-320:741-320,cols]
        bright = cv2.inRange(tile,(45,145,125),(78,255,255))
        rows = np.flatnonzero(np.count_nonzero(bright,axis=1)>=48)
        if not 3<=len(rows)<=8 or rows[-1]-rows[0]>8 or rows[0]<8 or rows[-1]>=94:
            continue
        x = int(np.median(np.nonzero(bright[rows])[1]))
        if not 25<=x<=59:
            continue
        dark = tile[:,x-23:x+23,2]<76
        if (dark[rows[0]-4:rows[0]].mean(1).max()>.75 and
                dark[rows[-1]+1:rows[-1]+5].mean(1).max()>.75):
            slots[slot] = (cx+x-42,640+int(np.median(rows)))
    return sorted(p for p in slots.values() if p)


def roster(frame):
    if frame.shape[:2] != (1057, 1920):
        return [], []
    hsv = cv2.cvtColor(frame[296:741, 340:1560], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (42, 105, 90), (85, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    board, bench = [], bench_bars(mask[24:],hsv[24:])
    for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (55 <= w <= 69 and 3 <= h <= 8 and n >= .83*w*h):
            continue
        x, y = int(x+340+w//2), int(y+296+h//2)
        if 300 <= y <= 627 and 490 <= x <= 1440:
            board.append((x,y))
    return sorted(board, key=lambda p:p[1]), sorted(bench)


def get_level(frame, engine):
    area = cv2.resize(frame[851:897, 280:422], None, fx=2, fy=2)
    for text, _, p in read_ocr(engine, area):
        match = re.search(r"等級(10|[1-9])", normalize(text))
        if p >= .75 and match:
            return int(match[1])


def has_space(frame):
    """缺人口時，棋盤上方人口提示會亮藍色。需左右數字同時亮起。"""
    if frame.shape[:2] != (1057,1920):
        return False
    hsv = cv2.cvtColor(frame[225:311,895:1130],cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv,(97,75,145),(127,255,255))
    return all(cv2.countNonZero(part)>450 for part in (blue[:,:89],blue[:,144:]))


def preparation(frame):
    board, bench = roster(frame)
    return bool(board) and (bool(bench) or has_space(frame))


def find_anvil(frame):
    """辨識鐵砧的金屬頂面和深色支架，限本場校準過的候補區。"""
    if frame.shape[:2] != (1057,1920):
        return None
    path = Path(__file__).with_name("anvil_sample.png")
    if not path.exists():
        return None
    template = cv2.imread(str(path))[10:96,15:71]
    strip = frame[680:814,363:1465]
    _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(strip,template,cv2.TM_CCOEFF_NORMED))
    if score < .86:
        return None
    for a,b in ((0,37),(40,86)):
        sub = strip[y+a:y+b,x:x+56]
        if cv2.matchTemplate(sub, template[a:b],cv2.TM_CCOEFF_NORMED)[0,0] < .77:
            return None
    return (x+391,y+723)


def anvil_choice(frame, engine, guide=None):
    """只對賣砧後的「擇一」卡片列做決策。回傳實際文字中心。"""
    h,w = frame.shape[:2]
    left, top = int(.15*w), int(.78*h)
    rows = read_ocr(engine, frame[top:,left:int(.85*w)])
    aliases = {"巨人毅手":"巨人殺手", "皇冠守衡":"皇冠守衛", "好者鐘甲":"好戰者鎧甲"}
    heading = False
    cards = []
    for raw,box,p in rows:
        if p < .65:
            continue
        text = normalize(raw)
        x,y = box.reshape(-1,2).mean(0)
        x,y = left+int(x), top+int(y)
        if abs(x/w-.5)<.04 and .78<=y/h<.824 and text in ("擇一","摔一","選擇一件","選一個"):
            heading = True
        elif .89<y/h<.95 and .18<x/w<.82 and 2<=len(text)<=12 and not text.isnumeric():
            cards.append((aliases.get(text,text),x,y))
    cards.sort(key=lambda c:c[1])
    if not heading or not 3<=len(cards)<=5 or abs(np.mean([c[1] for c in cards])/w-.5)>.025:
        return
    gaps = np.diff([c[1] for c in cards])
    if min(gaps)<.09*w or max(gaps)>min(gaps)*1.15:
        return
    priority = ["聖光鬼索的狂暴之刃","聖光海克斯科技槍刃","聖光死神之刃","聖光藍Buff","聖光適性神盔",
                "巨人殺手","最後耳語","海妖之怒","好戰者鎧甲","皇冠守衛",
                "反曲弓","暴風之劍","巨型魔棒","巨人腰帶","鎖子甲","負極斗篷","女神之淚","格鬥手套"]
    return min(cards, key=lambda c: (-(guide.fit(c[0]) if guide else 0),
                                     priority.index(c[0]) if c[0] in priority else len(priority))), cards


class BoardPlan:
    def __init__(self, hwnd):
        path = Path(__file__).with_name(f"match_items_{int(hwnd)}.json")
        if not path.exists():
            path = path.with_name("match_items_1381420.json")
        self.refs = np.asarray(json.loads(path.read_text()), dtype=np.float32) if path.exists() else None
        self.guide = Guide()
        self.stats = self.guide.champs
        self.known = {}
        self.roles = {}
        self.labels = {}
        self.held = {}
        self.recovery = None
        self.targets = set()
        self.capacity = 0
        self.blocked = False
        self.free_reads = 0
        self.pending_pair = None
        self.failed = {}
        self.inspected = {}
        self.bad_shop = 0
        self.observed_stage = None

    def shop(self,names):
        from tft_strategy import clean
        lookup = {clean(k):k for k in self.stats}
        result = [lookup.get(clean(n),"") for n in names]
        self.bad_shop = self.bad_shop+1 if any(names) and not any(result) else 0
        if self.bad_shop in (1,5,15):
            print(f"[商店遮擋] 連續 {self.bad_shop} 次未辨識有效棋名，略過消費")
        return result

    def inspect_name(self, before, after, engine):
        """只在新出現的詳情面板中找攻略庫已知棋名。"""
        from tft_strategy import clean
        lookup = {clean(k):k for k in self.stats}
        left,top,right,bottom = 1390,32,1920,812
        img = after[top:bottom,left:right]
        old = before[top:bottom,left:right]
        if cv2.absdiff(img,old).mean()<9:
            return
        names = set()
        labels = set()
        for raw,box,p in read_ocr(engine,img):
            label = normalize(raw)
            if p>=.80 and len(label)<=7 and any(t in label for t in ("射手","坦克","法師","鬥士","專家","刺客")):
                labels.add(label)
            name = lookup.get(clean(normalize(raw)))
            if not name or p<.82:
                continue
            x,y,w,h = cv2.boundingRect(box.astype(np.int32))
            if h<11 or w<16 or cv2.absdiff(img[y:y+h,x:x+w],old[y:y+h,x:x+w]).mean()<18:
                continue
            names.add(name)
        if len(names)==1:
            name=names.pop()
            if len(labels)==1:
                self.labels[name]=labels.pop()
            return name

    def collapsed(self,bench):
        # 開戰時候補血條可能不同時隱藏，不能把殘留的一兩條當作可用空位。
        return len(bench)<self.capacity-2

    def observe(self, frame, stage=None):
        board,bench = roster(frame)
        if not board or (not bench and not has_space(frame)):
            return False
        if self.collapsed(bench) and (not stage or stage==self.observed_stage or len(bench)<3):
            return False
        if stage:
            self.observed_stage = stage
        self.capacity = len(bench)
        self.free_reads = self.free_reads+1 if self.capacity<9 else 0
        if self.capacity>=9:
            self.blocked = True
        elif self.free_reads>=2:
            self.blocked = False
        self.known = {u:name for x,name in self.known.items() for u,_ in bench if abs(x-u)<22}
        self.roles = {new:name for pos,name in self.roles.items() if (new:=self.same_tile(pos,board))}
        return True

    @staticmethod
    def same_tile(pos,board):
        matches = [p for p in board if abs(p[0]-pos[0])<30 and abs(p[1]-pos[1])<32]
        return matches[0] if len(matches)==1 else None

    def bought(self, before, after, name):
        if name not in self.stats or not preparation(after):
            return
        old,new = roster(before)[1],roster(after)[1]
        added = [x for x,_ in new if all(abs(x-u)>45 for u,_ in old)]
        self.observe(after)
        if len(added)==1 and len(new)==len(old)+1 and preparation(before):
            self.known[added[0]] = name

    def next_inspection(self,bench,stage):
        # 空格換棋及辨識失敗都可在下一回合重新查詢，先查沒看過的格子。
        unknown = [(x,y) for x,y in bench if x not in self.known and self.inspected.get(bench_slot(x))!=stage]
        if unknown:
            pos = min(unknown,key=lambda p:self.inspected.get(bench_slot(p[0]),""))
            self.inspected[bench_slot(pos[0])] = stage
            return pos

    def verify_sale(self,frame,x):
        board,bench = roster(frame)
        return bool(board) and len(bench)==8 and all(bench_slot(u)!=bench_slot(x) for u,_ in bench)

    @staticmethod
    def returned_slots(before,after):
        """記錄原本空白、出售後出現圖示的裝備格，供核對裝備回收。"""
        added = []
        for slot,y in enumerate((277,330,383,436,489,542,595,647,700,753),1):
            old,new = (f[y-15:y+15,17:47] for f in (before,after))
            if old.std()<26 and new.std()>43 and cv2.absdiff(old,new).mean()>30:
                added.append(slot)
        return added

    def priority(self,name):
        copies = list(self.known.values()).count(name)+list(self.roles.values()).count(name)
        merge = bool(copies) and len(merged_stars([1]*(copies+1))) < len(merged_stars([1]*copies))
        return 5*(name in self.targets)+2*(copies>0)+4*merge+int(self.stats.get(name,{}).get("cost",0))

    def can_fit(self, name, level, board):
        occupied = sum(self.stats.get(self.roles.get(p),{}).get("slots",1) for p in board)
        return occupied+self.stats.get(name,{}).get("slots",1)<=level

    def replaceable(self,frame,shop,gold,blocked_orb=False):
        _,bench = roster(frame)
        if len(bench)!=9 or not self.targets or not preparation(frame):
            return
        if not blocked_orb and not any(n in self.targets and self.stats.get(n,{}).get("cost",99)<=(gold or 0) for n in shop):
            return
        # 已裝備與否不是出售門檻，售前必須另外從本格的詳情面板重認。
        for x,y in sorted(bench,key=lambda p:self.priority(self.known.get(p[0]))):
            name = self.known.get(x)
            if (name and name not in self.targets and name not in self.roles.values()
                    and list(self.known.values()).count(name)==1 and self.stats[name]["cost"]<=2):
                return x,y+48,name

    def components(self, frame):
        result = []
        if self.refs is None or frame.shape[:2] != (1057,1920):
            return result
        for y in (277,330,383,436,489,542,595,647,700,753):
            tile = frame[y-15:y+15,17:47]
            if tile.std() < 45:
                continue
            feat = cv2.resize(tile,(6,6),interpolation=cv2.INTER_AREA).flatten()
            dist = np.abs(self.refs-feat).mean(1)
            idx = int(dist.argmin())
            # 排除首格拆卸器、重鑄器和未見過的道具。
            if idx in (1,2,3) and dist[idx] < 23:
                result.append((idx,(32,y)))
        return result

    def items(self,frame):
        return dict(self.components(frame))

    def equip(self,frame,board):
        """兩件已知組件交給同一隻棋子，第一件移出道具欄後才送第二件。"""
        parts = self.components(frame)
        if self.pending_pair:
            need, pos, result = self.pending_pair
            pos = self.same_tile(pos,board)
            if not pos or self.failed.get(need,0)>=2:
                return
            for kind,src in parts:
                if kind==need:
                    return "EQUIP",src,(pos[0],pos[1]+48),(kind,None,sum(k==kind for k,_ in parts),result)
            return
        pairs = ((3,2,True,"石像鬼磐核"),(1,1,False,"紅Buff"),(3,3,True,"刺藤胸甲"),
                 (2,2,True,"龍之爪"),(1,2,False,"海妖之怒"),(3,1,True,"泰坦的決意"))
        def learned(result,p):
            name = self.roles.get(p)
            return self.guide.learned_fit(result,name,self.labels.get(name,""))
        def pair_priority(pair):
            _,_,front,result = pair
            return (self.guide.fit(result),
                    max((learned(result,p) for p in board if (p[1]<475)==front),default=0))
        for a,b,front,result in sorted(pairs,key=pair_priority,reverse=True):
            count = sum(kind==a for kind,_ in parts)
            if count<1 or sum(kind==b for kind,_ in parts)<1+(a==b) or self.failed.get(a,0)>=2:
                continue
            targets = [p for p in board if (p[1]<475)==front]
            if targets:
                x,y = max(sorted(targets),key=lambda p:(self.guide.fit(result,self.roles[p]) if p in self.roles else 0,
                                                        learned(result,p),
                                                        ("坦克" if front else "射手") in self.labels.get(self.roles.get(p),""),
                                                        self.priority(self.roles.get(p))))
                return "EQUIP",next(src for kind,src in parts if kind==a),(x,y+48),(a,b,count,result)

    def plan(self, frame, level, used):
        board, bench = roster(frame)
        if not bench or not board or not level or len(board) > level:
            return
        front = [p for p in board if p[1] < 475]
        back = [p for p in board if p[1] >= 475]
        def target():
            for x in (957, 1080, 836, 1195, 722, 1305, 607):
                if all(abs(x-u)>85 for u,v in front):
                    return (x,441)
        dest = target()
        if len(board) < level and has_space(frame) and used.count("BENCH") < 2 and dest:
            candidates = [p for p in bench if self.can_fit(self.known.get(p[0]),level,board)]
            if not candidates:
                return
            x,y = max(candidates,key=lambda p:self.priority(self.known.get(p[0])))
            name = self.known.get(x)
            suggested = self.guide.position(name,level)
            ranged = self.stats.get(name,{}).get("range",4)>2
            if ranged:
                dest = next(((u,635) for u in (1305,607,1195,722,1080,836,957) if all(abs(u-v)>85 for v,_ in back)),None)
            if suggested:
                row,col = suggested
                if ranged and row<2:
                    row = 3
                tx,ty = (607,722,836,957,1080,1195,1305)[col], (410,480,555,635)[row]
                if all(abs(u-tx)>85 or abs(v+48-ty)>52 for u,v in board):
                    dest = tx,ty
            if not dest:
                return
            return "BENCH", (x,y+47), dest, len(board)
        back = [p for p in back if self.stats.get(self.roles.get(p),{}).get("range",4)<=2]
        if len(front) < min(3, level//2) and back and dest and used.count("POSITION") < 2:
            x,y = min(back, key=lambda p:abs(p[0]-1000))
            return "POSITION", (x,y+48), dest, len(front)
        if used.count("EQUIP") < 4:
            return self.equip(frame,board)

    def verify(self, plan, frame):
        kind, _, _, key = plan
        board, bench = roster(frame)
        if kind == "EQUIP":
            kind_id,need,count,result = key
            pos = self.same_tile((plan[2][0],plan[2][1]-48),board)
            remaining = sum(i==kind_id for i,_ in self.components(frame))
            if pos is None or not bench or remaining!=count-1:
                self.failed[kind_id] = self.failed.get(kind_id,0)+1
                return False
            self.pending_pair = (need,pos,result) if need else None
            return True
        if kind == "BENCH":
            ok = len(board)>key and not any(abs(plan[1][0]-x)<40 for x,_ in bench)
            if ok:
                name = self.known.pop(plan[1][0],None)
                tx,ty = plan[2]
                pts = [p for p in board if abs(p[0]-tx)<70 and abs(p[1]+48-ty)<55]
                if name and len(pts)==1:
                    self.roles[pts[0]]=name
            return ok
        return bool(bench) and sum(y<475 for x,y in board)>key
