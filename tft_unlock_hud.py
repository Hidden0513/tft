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
    "Ashe": ("艾希",),
    "Samira": ("煞蜜拉",),
    "Alune": ("亞盧妮",),
    "Yasuo": ("犽宿",),
    "AkaliKDA": ("阿卡莉",),
    "Mordekaiser": ("魔鬥凱薩",),
    "pvp_inspirations": ("索娜","鼓舞"),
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


# These are alternative portraits in the same flyout, not new hover priorities.
PORTRAITS = {
    "迅捷先鋒": ("Ashe",), "古典樂": ("Samira",), "古典": ("Samira",),
    "不世之才": ("Alune","xayah_interest"),
    "TrueDamage": ("Yasuo","pvp_inspirations"),
    "殺五社": ("Mordekaiser","pvp_inspirations"),
    "K/DA": ("AkaliKDA","pvp_inspirations"), "KDA": ("AkaliKDA","pvp_inspirations"),
    "炫技射手": ("Vayne",), "搖滾樂": ("Vayne","Pyke"),
}
# These bars do not measure the primary SPEC value. Keep them out of the
# tracker (e.g. 1/1 on Kobuko does not mean a one-star Ziggs).
PANEL_ONLY = {"Kobuko_condition": 1, "Rakan_wins": 4, "Rakan_losses": 3}


def goal(metric):
    if metric in PANEL_ONLY:
        return PANEL_ONLY[metric]
    if metric in FIELD_GOALS:
        return SPEC[metric][1]
    return SPEC["BaronNashor"][2] if metric=="malz_damage" else SPEC[COUNTERS[metric]][1]


def portrait_metrics(lines, label):
    if not lines:
        return set()
    allowed = LABELS.get(label, ()) + PORTRAITS.get(label, ())
    title, text = lines[0], "".join(lines)
    metrics = {k for k in allowed if title.startswith(GOALS[k][0])}
    # Narrow titles are often dropped entirely. Require an independent role,
    # both trait tags and the unique objective, never just the denominator.
    if ("Kayle" in allowed and title == "魔攻射手"
            and {"殺五社","迅捷先鋒"} <= set(lines)
            and "4名不同的殺五社或迅捷先鋒英雄" in text):
        metrics.add("Kayle")
    if ("Vayne" in allowed and title == "物攻射手"
            and {"搖滾樂","炫技射手"} <= set(lines)
            and "5個不重複星等的搖滾樂或炫技射手" in text):
        metrics.add("Vayne")
    if ("Alune" in allowed and title == "亞虛妮" and "心鋼之聲" in lines
            and "4名不同的心鋼之聲或不世之才英雄" in text):
        metrics.add("Alune")
    if ("Yasuo" in allowed and title in ("宿","猜宿","猜宿（")
            and "TrueDamage" in lines and "殺戮者" in lines
            and "6位不重複星等的TrueDamage或殺戮者英雄" in text.replace("×","")):
        metrics.add("Yasuo")
    if ("Mordekaiser" in allowed and title == "魔門凱薩" and "殺五社" in lines
            and "9個不重複星等的殺五社單位" in text):
        metrics.add("Mordekaiser")
    if label in ("主唱","超流行") and title == "柯布柯" and "裝備1件道具的2星希格斯" in text:
        metrics.add("Kobuko_condition")
    if (label == "編舞者" and title in ("銳空","空") and "男團" in lines
            and "等級8以上時連贏4場" in text and "等級8以上時連輸3場" in text):
        metrics.update(("Rakan_wins","Rakan_losses"))
    return metrics


def progress(rows, label, *, portrait=False):
    """Only explicit current / target numbers. Keep evidence local to one row."""
    lines = [normalize(t).replace("，",",").replace("／","/") for t,_,p in rows if p>=.76]
    metrics = portrait_metrics(lines, label) if portrait else LABELS.get(label, ())
    if portrait and metrics and rows and .55 < rows[0][2] < .76:
        # Do not drop a conflicting title and then infer a different champion.
        weak = normalize(rows[0][0])
        metrics = {k for k in metrics if k in GOALS and weak == GOALS[k][0]}
    result = {}
    for i,line in enumerate(lines):
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", line)
        for m in re.finditer(r"(?<![\d./])(\d{1,6})/(\d{1,6})(?![\d./%])",text):
            n,total = map(int,m.groups())
            if n>total:
                continue
            for metric in metrics:
                if total!=goal(metric):
                    continue
                near = "".join(lines[max(0,i-1):i+1])
                # A champion tooltip has its own title, trait list and footer.
                # A neighbouring trait's generic damage text is not evidence.
                if portrait or any(w in near for w in GOALS[metric]):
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


def read_portrait(tile,engine,label, *, diagnostic=False):
    rows=read_ocr(engine,tile)
    lines = [normalize(t) for t,_,p in rows if p>.55][:12]
    values = progress(rows,label,portrait=True)
    if not diagnostic:
        return values, lines
    if values:
        status = "read"
    elif any(phrase in "".join(lines) for phrase in ("2星亞虛妮", "只部署1位英雄")):
        status = "unsupported"
    elif not lines or portrait_metrics(lines, label):
        status = "ocr_missing_or_invalid"
    elif any(lines[0].startswith(v[0]) for v in GOALS.values()):
        status = "region_or_trait_mismatch"
    else:
        status = "unsupported" if lines[0] not in ("物攻射手","魔攻射手") and any(
            "/" in s for s in lines) else "ocr_identity_missing"
    return values, lines, status


def confirm_portraits(tracker, level, stage, first, second):
    a, _, status = first
    b, _, other = second
    if not a or not b:
        return {}, status if not a else other
    if a != b:
        return {}, "frame_disagree"
    if a.keys() <= PANEL_ONLY.keys():
        confirmed = a
    elif type(level) is not int or not 1 <= level <= 10:
        return {}, "level_unknown"
    else:
        confirmed = tracker.confirm_objectives(level,a,b,stage)
    if not confirmed:
        return {}, "tracker_rejected"
    state = "threshold_met" if any(n == goal(k) for k,n in confirmed.items()) else "not_met"
    return confirmed, state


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
        self.inspect_status = "interrupted"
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
                self.inspect_status = "lock_region_missing"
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
                else:
                    self.inspect_status = "portrait_region_missing"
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
