"""Read cumulative unlock objectives from the client's trait descriptions."""
import re
import time
import cv2
import numpy as np
from tft_auto_queue import normalize, read_ocr
from tft_unlocks import COUNTERS, SPEC


# Qualify each fraction by its objective. Combat damage totals and ordinary
# stat text are not substitutes for cumulative challenge progress.
GOALS = {
    "hyper_casts": ("露璐","施放","施法"),
    "hyper_kills": ("崔絲塔娜","擊殺"),
    "xayah_team_damage": ("悟空","友軍","傷害"),
    "malz_damage": ("巴龍納什","馬爾札哈","傷害"),
    "captivated_seconds": ("瑟雷西","迷倒","迷住"),
    "xayah_player_damage": ("李星","玩家傷害"),
    "hype": ("提摩","熱度","熱潮"),
    "bling": ("阿卡莉","閃光"),
    "cheers": ("關","應援","粉絲"),
    "xayah_interest": ("珍娜","利息"),
    "Kayle": ("凱爾",),
    "Vayne": ("汎",),
    "Zac": ("札克",),
    "Evelynn": ("伊芙琳",),
    "Alistar": ("亞歷斯塔",),
    "Pyke": ("派克",),
    "Vladimir": ("弗拉迪米爾",),
    "Jinx": ("吉茵珂絲",),
}
FIELD_GOALS = frozenset(GOALS).intersection(SPEC)
LABELS = {
    "超流行": ("hyper_casts","hyper_kills","hype"),
    "古典樂": ("captivated_seconds","Vladimir"),
    "古典": ("captivated_seconds","Vladimir"),
    "古風": ("xayah_team_damage","xayah_player_damage","xayah_interest"),
    "金曲製造機": ("hyper_kills","Jinx"),
    "編舞者": ("hyper_casts",),
    "主唱": ("captivated_seconds",),
    "作曲": ("malz_damage",),
    "不世之才": ("malz_damage",),
    "TrueDamage": ("bling",),
    "IonicSpark": ("cheers","Jinx"),
    "迅捷先鋒": ("Kayle",),
    "殺五社": ("Kayle",),
    "海灘流行樂": ("Zac",),
    "重裝戰士": ("Zac",),
    "搖滾": ("Vayne","Pyke"),
    "特技射手": ("Vayne",),
    "K/DA": ("Evelynn",),
    "KDA": ("Evelynn",),
    "鄉村": ("Alistar",),
    "奧術大師": ("Vladimir",),
}


def goal(metric):
    if metric in FIELD_GOALS:
        return SPEC[metric][1]
    return SPEC["BaronNashor"][2] if metric=="malz_damage" else SPEC[COUNTERS[metric]][1]


def progress(rows, label, *, portrait=False):
    """Only explicit current / target numbers. Keep evidence local to one row."""
    lines = [normalize(t).replace("，",",").replace("／","/") for t,_,p in rows if p>=.76]
    result = {}
    for i,line in enumerate(lines):
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", line)
        for m in re.finditer(r"(?<![\d./])(\d{1,6})/(\d{1,6})(?![\d./%])",text):
            n,total = map(int,m.groups())
            if n>total:
                continue
            for metric in LABELS.get(label,()):
                if total!=goal(metric):
                    continue
                near = "".join(lines[max(0,i-1):i+1])
                # A champion tooltip has its own title, trait list and footer.
                # A neighbouring trait's generic damage text is not evidence.
                if (any(t.startswith(GOALS[metric][0]) for t in lines[:2]) if portrait
                        else any(w in near for w in GOALS[metric])):
                    result.setdefault(metric,set()).add(n)
    return {k:next(iter(v)) for k,v in result.items() if len(v)==1}


def trait_positions(rows):
    result = {}
    for raw,box,p in rows:
        if p<.55 or box is None:
            continue
        text = normalize(raw)
        y = 242 + round(float(box[:,1].mean()))
        for label in LABELS:
            if label in text and 250<=y<=745:
                result[label] = y
                break
    return result


def panels(frame):
    gray=cv2.cvtColor(frame[:970,:1110],cv2.COLOR_BGR2GRAY)
    contours,_=cv2.findContours((gray<46).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if h>=135 and cv2.contourArea(c)>.75*w*h:
            yield x,y,w,h,gray


def locked_portraits(frame):
    # Detect the round lock in the upper-right corner of a portrait. The
    # tooltip grows vertically and wraps to multiple rows for larger traits.
    gy,gx=np.indices((21,21))
    radius=np.hypot(gy-10.5,gx-9.5)
    ring=((radius>7.6)&(radius<=10.5)).astype(np.float32)
    ring[(abs(gx-9.5)<3.6)&(abs(gy-10.5)<5.6)]=1
    for x,y,w,h,gray in panels(frame):
        if not (220<x<265 and 310<w<340):
            continue
        top=max(y,y+h-196)
        roi=gray[top:y+h-32,x:x+w]
        if roi.shape[0]<21:
            continue
        scores=cv2.matchTemplate(roi.astype(np.float32),ring,cv2.TM_CCOEFF_NORMED)
        peaks=(scores>.48)&(scores==cv2.dilate(scores,np.ones((11,11),np.uint8)))
        return [(int(x+i-5),int(top+j+27)) for j,i in zip(*np.where(peaks))
                if i>=25 and min(abs(y+h-top-j-d) for d in (68,126,184))<=6]
    return []


def champion_panel(frame):
    for x,y,w,h,_ in panels(frame):
        if 560<x<610 and 339<w<375:
            return frame[y:y+h,x:x+w].copy()


def read_portrait(tile,engine,label):
    rows=read_ocr(engine,tile)
    return progress(rows,label,portrait=True),[normalize(t) for t,_,p in rows if p>.55][:12]


class LiveObjectives:
    def __init__(self):
        self.round = None
        self.reads = 0
        self.tried = set()
        self.last_attempt = {}
        self.positions = {}
        self.cursor = {}

    def inspect(self, label, cy, current, move, safe, prep):
        """Read two independent frames per portrait without clicking."""
        result=[]
        if not safe() or prep(current()):
            return result
        move(83,cy)
        try:
            time.sleep(.42)
            if not safe():
                return result
            panel=current()
            if prep(panel):
                return result
            locks=locked_portraits(panel)
            if not locks:
                return result
            offset=self.cursor.get(label,0)%len(locks)
            for i,(x,y) in enumerate((locks[offset:]+locks[:offset])[:2]):
                if not safe() or prep(current()):
                    break
                if i==0:
                    # Keep the cursor inside the parent as its flyout opens.
                    for step in range(1,12):
                        if not safe():
                            return result
                        move(round(83+(x-83)*step/12),round(cy+(y-cy)*step/12))
                        time.sleep(.01)
                if not safe():
                    break
                move(x,y)
                time.sleep(.34)
                if not safe():
                    break
                a=champion_panel(current())
                time.sleep(.10)
                if not safe():
                    break
                b=champion_panel(current())
                self.cursor[label]=offset+i+1
                if a is not None and b is not None:
                    result.append((a,b))
        finally:
            if safe():
                move(955,235)
        return result

    def select(self,stage,frame,engine,tracker):
        if stage != self.round:
            self.round,self.reads,self.tried,self.positions = stage,0,set(),{}
        if self.reads>=2:
            return
        self.reads += 1
        if not self.positions:
            self.positions = trait_positions(read_ocr(engine,frame[242:760,105:301]))
        def pending(m):
            key=COUNTERS.get(m,"BaronNashor" if m=="malz_damage" else m)
            return key not in tracker.opened|tracker.observed and tracker.totals.get(m,0)<goal(m)
        available = [k for k in self.positions if k not in self.tried
                     and any(pending(m) for m in LABELS[k])]
        if not available:
            self.reads = 2
            return
        name = min(available,key=lambda k:(self.last_attempt.get(k,""),list(LABELS).index(k)))
        self.tried.add(name)
        self.last_attempt[name] = stage
        return name,self.positions[name]
