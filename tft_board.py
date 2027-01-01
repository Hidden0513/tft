"""獨立 TFT 備戰期。所有座標以本場 1920 x 1057 內容區為基準。"""
import json
from collections import Counter
from dataclasses import replace
from time import monotonic
from tft_unit_memory import Evidence, UnitMemory, badge
from tft_strategy import Guide, merged_stars
import re
from pathlib import Path
import cv2
import numpy as np
from tft_auto_queue import read_ocr, normalize

COMPONENT_ITEMS = {
    1: "反曲弓",
    2: "負極斗篷",
    3: "鎖子甲",
    4: "暴風之劍",
    5: "巨型魔棒",
    6: "女神之淚",
    7: "巨人腰帶",
    8: "格鬥手套",
}
COMPONENT_KEYS = {
    1: "RecurveBow",
    2: "NegatronCloak",
    3: "ChainVest",
    4: "BFSword",
    5: "NeedlesslyLargeRod",
    6: "TearOfTheGoddess",
    7: "GiantsBelt",
    8: "SparringGloves",
}
KEY_TO_COMPONENT = {v: k for k, v in COMPONENT_KEYS.items()}
DEFENSIVE_COMPONENTS = {2, 3, 7}
PROXIMITY_ITEMS = {"日炎斗篷", "離子星火", "均等法衣"}
TANK_ITEMS = {"石像鬼磐核", "刺藤胸甲", "龍之爪", "好戰者鎧甲", "日炎斗篷", "堅定之心"}


def gear_holders(item, candidates, reach, gear, occupied, *, route=None, identity=None,
                 frontline=None):
    """Apply the same holder constraints to crafts, tray items and simulations."""
    base = item.removeprefix("聖光").removeprefix("光明")
    if base == "竊賊手套":
        return [p for p in candidates if not occupied(p)]
    if base in PROXIMITY_ITEMS:
        candidates = [p for p in candidates if 0 < (reach(p) or 0) <= 2 and base not in gear(p)]
    if base in TANK_ITEMS:
        melee = [p for p in candidates if 0 < (reach(p) or 0) <= 2]
        if route and identity and route.get("carry") != route.get("tank"):
            # Range alone cannot distinguish a melee carry from a tank.
            other = [p for p in melee if identity(p) and identity(p) != route.get("carry")]
            if other:
                return other
        return melee or candidates
    if route and identity:
        # Damage and caster items should follow the route carry. If the carry
        # is not present yet, keep the item in inventory instead of putting it
        # on a known frontline holder as a temporary substitute.
        carry = route.get("carry")
        preferred = [p for p in candidates if carry and identity(p) == carry]
        if preferred:
            return preferred
        if frontline is not None:
            non_front = [p for p in candidates if not frontline(p)]
            if non_front:
                return non_front
            return []
    return candidates


UNIVERSAL_SLAM_ITEMS = {
    "石像鬼磐核", "好戰者鎧甲", "日炎斗篷", "龍之爪", "刺藤胸甲",
    "均等法衣", "離子星火", "堅定之心", "保衛者之誓", "適性神盔",
    "鬼索的狂暴之刃", "紅Buff", "無盡之刃", "珠光護手", "精進之矛",
    "朔極之矛", "海妖之怒", "泰坦的決意", "巨人殺手", "最後耳語",
    "海克斯科技槍刃", "嗜血者", "史特拉克手套",
}
FRONTLINE_ITEMS = {
    "石像鬼磐核", "刺藤胸甲", "龍之爪", "好戰者鎧甲", "日炎斗篷", "均等法衣",
    "振奮盔甲", "堅定之心", "保衛者之誓", "皇冠守衛", "離子星火", "泰坦的決意",
    "嗜血者", "史特拉克手套", "夜色緣界", "水銀兜帽", "竊賊手套",
}
DEFAULT_CRAFT_PAIRS = (
    (3, 2, True, "石像鬼磐核"),
    (1, 1, False, "紅Buff"),
    (3, 3, True, "刺藤胸甲"),
    (2, 2, True, "龍之爪"),
    (1, 2, False, "海妖之怒"),
    (3, 1, True, "泰坦的決意"),
)


def build_craft_recipes(guide):
    """由 choko_s19_source.json 動態建立全 36 件可合成成裝配方表。"""
    recipes = list(DEFAULT_CRAFT_PAIRS)
    seen = {frozenset((a, b)) for a, b, _, _ in recipes}
    for entry in getattr(guide, "items", {}).values():
        recipe = entry.get("recipe")
        if not isinstance(recipe, list) or len(recipe) != 2:
            continue
        a = KEY_TO_COMPONENT.get(recipe[0])
        b = KEY_TO_COMPONENT.get(recipe[1])
        zh = entry.get("zh")
        if not a or not b or not zh or frozenset((a, b)) in seen:
            continue
        front = zh in FRONTLINE_ITEMS or (a in DEFENSIVE_COMPONENTS and b in DEFENSIVE_COMPONENTS)
        recipes.append((a, b, front, zh))
        seen.add(frozenset((a, b)))
    return recipes


def _edit_distance_le1(a: str, b: str) -> bool:
    """快速判斷兩字串 Levenshtein 編輯距離是否 <= 1。"""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_s):
        if short[i] == long_s[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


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
    raw = cv2.inRange(hsv, (42, 105, 90), (85, 255, 255))
    mask = raw
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    board, bench = [], bench_bars(mask[24:],hsv[24:])
    for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (55 <= w <= 69 and 3 <= h <= 9):
            continue
        x, y = int(x+340+w//2), int(y+296+h//2)
        if 300 <= y <= 627 and 490 <= x <= 1440:
            # JPEG/scale artifacts inflate the green bounding box. Require a matching
            # rank badge before accepting a less dense bar.
            if h > 8 or n < .83*w*h:
                if w < 59 or h < 5 or n < .62*w*h or not badge(frame[y-10:y+12,x-56:x-33]):
                    continue
            board.append((x,y))
    # Closing joins the left badge or the scenery to otherwise intact bars.
    # Keep a second pass on the unjoined strokes, including raised bench bars.
    strokes = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((1, 47), np.uint8))
    for x,y,w,h,n in cv2.connectedComponentsWithStats(strokes)[2][1:]:
        if not (59 <= w <= 67 and 3 <= h <= 7 and n >= .85*w*h):
            continue
        x,y = int(x+340+w//2), int(y+296+h//2)
        reserve = 636 <= y <= 733
        if reserve:
            slot = bench_slot(x)
            if not (0 <= slot < 9 and abs(x-(408+121*slot))<=22) or any(bench_slot(a)==slot for a,_ in bench):
                continue
        elif not (490 <= x <= 1440 and 300 <= y <= 627) or any(
                abs(x-a)<35 and abs(y-b)<30 for a,b in board):
            continue
        strip = frame[y-6:y+7,x-25:x+25].max(axis=2) < 82
        if strip[:4].sum(axis=1).max() >= 42 and strip[-4:].sum(axis=1).max() >= 42 and badge(
                frame[y-10:y+12,x-56:x-33]):
            (bench if reserve else board).append((x,y))
    # A green terrain patch can join the entire bar to the scenery. Isolate
    # horizontal strokes, then require the rank badge and both black borders.
    if bench:
        bright = cv2.inRange(hsv[:336], (45,145,125), (78,255,255))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((1,7), np.uint8))
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((1,47), np.uint8))
        for x,y,w,h,n in cv2.connectedComponentsWithStats(bright)[2][1:]:
            if not (58 <= w <= 70 and 3 <= h <= 7 and n >= .88*w*h):
                continue
            x,y = int(x+340+w//2), int(y+296+h//2)
            if not (490 <= x <= 1440 and 300 <= y <= 627):
                continue
            if any(abs(x-a) < 35 and abs(y-b) < 30 for a,b in board):
                continue
            strip = frame[y-6:y+7,x-25:x+25].max(axis=2) < 82
            if strip[:4].sum(axis=1).max() < 42 or strip[-4:].sum(axis=1).max() < 42:
                continue
            # Coloured counters can join the right tip. Recover the nominal
            # 63-pixel bar from its left edge, without relaxing badge evidence.
            left_center = x - int(w)//2 + 31
            for cx in dict.fromkeys((x, left_center)):
                if 490 <= cx <= 1440 and badge(frame[y-10:y+12,cx-56:cx-33]):
                    board.append((cx,y))
                    break
    return sorted(board, key=lambda p:p[1]), sorted(bench)


def read_level_xp(frame, engine):
    """Read the level and XP together from a canonical 1920x1057 shop frame."""
    area = cv2.resize(frame[851:897, 265:465], None, fx=2, fy=2)
    level = xp = need = None
    for text, _, p in read_ocr(engine, area):
        label = normalize(text)
        m = re.search(r"等級(10|[1-9])", label)
        if p >= .75 and m:
            level = int(m[1])
        progress = re.search(r"(?<![0-9])([0-9]{1,2})[/／]([0-9]{1,2})(?![0-9])", label)
        if p >= .90 and progress:
            current, maximum = map(int, progress.groups())
            if 0 <= current < maximum:
                xp, need = current, maximum
    return level, xp, need


def get_level(frame, engine):
    return read_level_xp(frame, engine)[0]


def has_space(frame):
    """缺人口時，棋盤上方人口提示會亮藍色。需左右數字同時亮起。"""
    if frame.shape[:2] != (1057,1920):
        return False
    hsv = cv2.cvtColor(frame[225:311,895:1130],cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv,(97,75,145),(127,255,255))
    # 轉場藍色傳送門可能蓋過左數字與斜線，右數字只採計遠離斜線的部分。
    if cv2.countNonZero(blue[:,165:]) <= 450:
        return False
    if cv2.countNonZero(blue[:,:89]) > 450:
        return True
    # A portal can hide the numerator. The right digit and the helmet to the
    # left of the portal still light up on a true gap (7/8 after buying XP).
    helmet = cv2.cvtColor(frame[225:311,745:823],cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(blue[:,165:]) > 1200 and cv2.countNonZero(
        cv2.inRange(helmet,(97,75,165),(127,255,255))) > 1700


def preparation(frame):
    board, bench = roster(frame)
    return bool(board) and (bool(bench) or has_space(frame))


# Coarse BGR cell means of the grey cap, brown stand and their edges.
# Separate from the older, wider anvil template and the gold-rimmed variant.
_STEEL_PROFILE = np.array([
    [[81,126,114],[140,132,132],[84,120,113],[69,130,121]],
    [[126,140,140],[158,145,141],[97,106,114],[109,143,151]],
    [[148,159,151],[154,141,135],[74,75,92],[88,115,139]],
    [[121,135,139],[106,98,105],[56,56,82],[53,60,94]],
    [[84,115,128],[47,52,84],[46,49,78],[73,92,126]],
    [[67,92,108],[50,57,92],[51,57,89],[72,93,130]],
    [[62,81,108],[56,66,93],[70,82,102],[73,91,132]]], dtype=np.uint8)


# The side facing the camera changes with bench column (5-2 to 6-2).
_STEEL_SIDE = np.array([
    [[67,116,120],[130,133,131],[98,124,126],[69,121,125]],
    [[93,115,123],[152,144,140],[135,134,133],[92,115,124]],
    [[87,112,136],[152,148,141],[144,137,136],[92,118,137]],
    [[69,83,109],[93,92,107],[104,98,109],[83,103,127]],
    [[61,76,86],[47,54,88],[46,49,77],[88,111,134]],
    [[62,75,88],[49,59,99],[53,57,86],[79,99,130]],
    [[61,73,96],[56,65,92],[68,75,92],[75,92,130]]], dtype=np.uint8)


# 鼠標移入後只有外圈反藍。額外比對砧面和底座，不放寬一般灰砧的容差。
_STEEL_HOVER = np.array([
    [[119,140,98],[150,137,126],[110,131,101],[69,130,122]],
    [[155,152,122],[158,145,141],[120,116,99],[109,144,150]],
    [[174,166,133],[154,141,136],[79,77,89],[115,124,118]],
    [[150,145,118],[106,98,105],[56,56,81],[60,62,88]],
    [[123,136,112],[47,52,83],[46,49,78],[90,99,111]],
    [[106,115,94],[49,57,91],[53,58,88],[94,102,115]],
    [[114,113,90],[83,82,82],[98,96,84],[98,101,113]]], dtype=np.uint8)


def steel_anvils(frame, bench):
    if frame.shape[:2] != (1057,1920) or not bench:
        return
    occupied = {bench_slot(x) for x,_ in bench}
    if len(occupied) != len(bench) or not occupied <= set(range(9)):
        return
    for i in range(9):
        if i in occupied:
            continue
        cx = 408 + 121*i
        for x in (cx+15, cx-9, *range(cx+11, cx-14, -3)):
            tile = frame[713:797,x-24:x+24]
            grid = cv2.resize(tile, (4,7), interpolation=cv2.INTER_AREA)
            error = cv2.absdiff(grid, _STEEL_PROFILE)
            side = cv2.absdiff(grid, _STEEL_SIDE)
            # Red population warning shades only the lowest two grid rows.
            shaded = side[:5].mean() < 5 and cv2.absdiff(
                grid[5:], (_STEEL_SIDE[5:]*.4).astype(np.uint8)).mean() < 7
            if shaded or (side.mean() < 8 and side[:3].mean() < 9 and side[4:].mean() < 9):
                yield cx-9, 750
                break
            hover = cv2.absdiff(grid, _STEEL_HOVER)
            if hover.mean() < 9 and hover[:,1:3].mean() < 8 and hover[4:].mean() < 7:
                yield cx+6, 750
                break
            if error.mean() > 10 or error[:3].mean() > 13 or error[4:].mean() > 12:
                continue
            b,g,r = grid.astype(float).transpose(2,0,1)
            if (b[1:3,1].mean() > 128 and b[1:3,1].mean()-r[1:3,1].mean() > 6
                    and (r-b)[4:,1:3].mean() > 22 and g[1:3,1].mean()-g[4:,1:3].mean() > 60):
                yield cx+6, 750
                break


def steel_anvil(frame, bench):
    return next(steel_anvils(frame, bench), None)


def wide_anvil_style(frame, cx):
    """透視會讓鐵砧頂端相對底座左右偏移。分別檢查雙翼、砧面和底座。"""
    hsv = cv2.cvtColor(frame[700:796, cx-50:cx+50], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (9,100,162), (28,225,255)) > 0
    red = cv2.inRange(hsv, (0,90,132), (12,190,220)) > 0
    # 正視角的舊版金框，紫底的位置與側視角不同。
    if (min(gold[:28,19:33].mean(), gold[:28,65:80].mean(),
            gold[41:59,31:55].mean()) >= .36
            and (cv2.inRange(hsv[:31,34:59], (0,0,167), (179,62,255)) > 0).mean() >= .65
            and (cv2.inRange(hsv[42:91,51:79], (125,34,65), (178,205,200)) > 0).mean() >= .32):
        return "金邊"
    if gold[:36].sum() < 260 and red[23:40].sum() < 110:
        return
    silver = cv2.inRange(hsv, (0,0,152), (179,54,255)) > 0
    plum = cv2.inRange(hsv, (125,34,55), (179,205,200)) > 0
    brown = cv2.inRange(hsv, (0,85,80), (14,205,180)) > 0
    for x in (50,45,55,40,60,35,65):
        if (min(gold[7:28,x-30:x-20].mean(),gold[7:28,x+20:x+30].mean()) >= .45
                and silver[6:30,x-12:x+12].mean() >= .6
                and gold[43:58,x-10:x+10].mean() >= .25
                and plum[36:58,x+14:x+27].mean() >= .27
                and plum[78:94,38:62].mean() >= .18):
            return "金邊"
        if (min(red[27:38,x-27:x-18].mean(),red[27:38,x+18:x+27].mean()) >= .48
                and silver[9:42,x-10:x+10].mean() >= .78
                and plum[46:55,x-27:x-18].mean() >= .36
                and plum[46:55,x+18:x+27].mean() >= .36
                and brown[69:94,31:69].mean() >= .34):
            return "紅翼"


def bench_anvils(frame, bars):
    """Map each observed non-hero slot to its click point and style."""
    if not bars or len(bars) >= 9 or getattr(frame, "shape", ()) != (1057,1920,3):
        return {}
    occupied = {bench_slot(x) for x,_ in bars}
    if len(occupied) != len(bars) or not occupied <= set(range(9)):
        return {}
    found = {}
    for slot in range(9):
        if slot not in occupied:
            cx = 408 + 121*slot
            style = wide_anvil_style(frame, cx)
            if style:
                found[slot] = ((cx,738), style)
    for x,y in steel_anvils(frame, bars):
        found.setdefault(bench_slot(x), ((x,y), "灰色"))
    return found


def anvil_highlight(before, after, x):
    """Two prior detections are required. Only tolerate the cyan hover border."""
    if before.shape != after.shape or after.shape[:2] != (1057,1920):
        return False
    a,b = (f[702:801,x-38:x+38] for f in (before,after))
    change = cv2.absdiff(a,b).max(axis=2)
    if (change <= 25).mean() < .81 or (change[17:-10,26:50] <= 25).mean() < .85:
        return False
    cyan = cv2.inRange(cv2.cvtColor(b,cv2.COLOR_BGR2HSV), (85,90,115), (110,255,255))
    outline = (cyan > 0) & (change > 35)
    return min(outline[:,:30].sum(), outline[:,46:].sum()) >= 75


def visible_item_border(frame, pos):
    """First item below the bar. Geometry can veto a swap, never identify an item."""
    if not isinstance(frame,np.ndarray) or frame.shape[:2] != (1057,1920):
        return False
    x,y = pos
    for dx in (0,-1,1):
        tile = frame[y+10:y+32,x-42+dx:x-16+dx]
        if tile.shape != (22,26,3):
            continue
        edges = tile[:,[0,-1]].max(axis=2)
        if (edges < 83).sum(axis=0).min() < 18:
            continue
        middle = tile[:,2:-2].max(axis=2)
        if (middle > 100).sum() >= 60 and middle.std() > 22:
            return True
    return False


def moguls_icon(frame, pos):
    """Gold armour with a white pauldron and a counter below the bar."""
    icon = np.array([
        [[21,67,106],[30,76,108],[25,52,84],[31,82,103]],
        [[37,135,152],[70,106,114],[68,98,115],[31,84,104]],
        [[33,109,123],[134,152,150],[111,142,146],[41,60,81]],
        [[20,79,95],[47,77,91],[60,89,100],[28,79,141]]], np.uint8)
    x,y = pos
    for offset in (-30,-4,22):
        patch = frame[y+10:y+28,x+offset-10:x+offset+10]
        if patch.shape == (18,20,3):
            error = cv2.absdiff(cv2.resize(patch,(4,4),interpolation=cv2.INTER_AREA),icon)
            if error.mean() < 12 and error.max() < 48:
                return True
    return False


def find_anvil(frame):
    """辨識鐵砧（支援 anvil_sample.png 與目錄內額外 anvil_*.png 範本）。"""
    if frame.shape[:2] != (1057,1920):
        return None
    base_dir = Path(__file__).resolve().parent
    paths = [p for p in (base_dir / "anvil_sample.png", *sorted(base_dir.glob("anvil_*.png"))) if p.exists()]
    seen = set()
    strip = frame[680:814,363:1465]
    best = None
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        raw = cv2.imread(str(path))
        if raw is None or raw.shape[0] < 96 or raw.shape[1] < 71:
            continue
        template = raw[10:96,15:71]
        _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(strip,template,cv2.TM_CCOEFF_NORMED))
        if score < .74:
            continue
        ok = True
        for a,b in ((0,37),(40,86)):
            sub = strip[y+a:y+b,x:x+56]
            if cv2.matchTemplate(sub, template[a:b],cv2.TM_CCOEFF_NORMED)[0,0] < .66:
                ok = False
                break
        if ok and (best is None or score > best[0]):
            best = (score, (x+391,y+723))
    return best[1] if best else None


def anvil_choice(frame, engine, guide=None, *, masterwork=False):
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
        if abs(x/w-.5)<.04 and .78<=y/h<.824 and text in ("擇一","摔一","擇一項","選擇一件","選一個","選擇一個","選擇裝備"):
            heading = True
        elif .89<y/h<.95 and .18<x/w<.82 and 2<=len(text)<=12 and not text.isnumeric():
            cards.append((aliases.get(text,text),x,y))
    cards.sort(key=lambda c:c[1])
    if not heading or not cards or abs(np.mean([c[1] for c in cards])/w-.5)>.025:
        return
    if masterwork:
        from tft_strategy import clean
        if not guide or len(cards)>3 or any(
                guide.items.get(clean(name),{}).get("kind") != "radiant" for name,_,_ in cards):
            return
    elif not 3<=len(cards)<=5:
        return
    gaps = np.diff([c[1] for c in cards])
    if len(gaps) and (min(gaps)<.09*w or max(gaps)>min(gaps)*1.15):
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
        self.recipes = build_craft_recipes(self.guide)
        self.known = {}
        self.roles = {}
        self.labels = {}
        self.held = {}
        self.recovery = None
        self.targets = set()
        self.capacity = 0
        self.blocked = False
        self.blocked_reason = ""
        self.free_reads = 0
        self.pending_pair = None
        self.waiting_recipes = {}
        self.equipment_learner = None
        self.failed = {}
        self.merge_failed = set()
        self.inspected = {}
        self.inspection_cursor = 0
        self.board_inspected = {}
        self.itemized = set()
        self.visible_items = set()
        self.recording_artists = {}
        self.memory = UnitMemory(bench_slot)
        self.equipment_slots = {}  # 血條座標 -> 已確認成裝佔用的格數，不按棋名共用
        self.gear_caution = {}  # Recently lost evidence is a veto, never an item credit.
        self.swap_failed = set()
        self.unchanged_swaps = {}
        self.swap_review = None
        self.special_cache = []
        self.upgrade_holder = None
        self.special_failed = set()
        self.special_scanned = []
        self.special_scan_limit = 1
        self.emblem_unconfirmed = []
        self.equip_failed_targets = set()
        self.board_unknown_misses = {}
        self.bench_unknown_misses = {}
        self.ghost_bench_slots = set()
        self.bench_failed_slots = set()
        self.golden_dragon = False
        self.solo_start = None
        self.pinata = False
        self.anvil_slots = set()
        self.last_field_size = 0
        self.anvil_probed = {}
        self.bad_shop = 0
        self.observed_stage = None

    def _match_champ_name(self, raw):
        from tft_strategy import clean
        q = clean(raw)
        if not q:
            return ""
        lookup = {clean(k): k for k in self.stats}
        if q in lookup:
            return lookup[q]
        # 處理附括號變體名稱（例如「阿卡莉（K/DA）」在商店顯示為「阿卡莉」）
        base_map = {}
        for k in self.stats:
            base = clean(re.sub(r"[（(].*?[）)]", "", k))
            if base:
                base_map.setdefault(base, []).append(k)
        if q in base_map:
            variants = base_map[q]
            return next((v for v in variants if v in self.targets), variants[0])
        # 針對 3 字以上且含至少 2 個中文字的英雄提供 1 字編輯距離模糊容錯，且要求唯一命中
        if len(q) >= 3 and sum("\u4e00" <= ch <= "\u9fff" for ch in q) >= 2:
            hits = []
            for ck, orig in lookup.items():
                if len(ck) >= 3 and _edit_distance_le1(q, ck):
                    hits.append(orig)
            if not hits:
                for base, variants in base_map.items():
                    if len(base) >= 3 and _edit_distance_le1(q, base):
                        hits.append(next((v for v in variants if v in self.targets), variants[0]))
            unique_hits = list(dict.fromkeys(hits))
            if len(unique_hits) == 1:
                return unique_hits[0]
        return ""

    def shop(self,names):
        result = [self._match_champ_name(n) for n in names]
        self.bad_shop = self.bad_shop+1 if any(names) and not any(result) else 0
        if self.bad_shop in (1,5,15):
            print(f"[商店遮擋] 連續 {self.bad_shop} 次未辨識有效棋名，略過消費")
        return result

    def inspect_title_strip(self, old, img, engine, lookup):
        """The right panel has a separate title row immediately above HP."""
        if img.shape[:2]!=(780,530):
            return
        strip=np.s_[307:336,291:466]
        hp=img[339:354,303:379]
        green=(hp[:,:,1]>105)&(hp[:,:,2]<75)&(hp[:,:,0]<145)
        if green.mean()<.65 or cv2.absdiff(old[strip],img[strip]).mean()<18:
            return
        from tft_strategy import clean
        crop=cv2.resize(img[strip],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        reader=getattr(engine,"unit_title_reader",engine)
        rows=[(normalize(t),p) for t,_,p in read_ocr(reader,crop) if p>=.55]
        if len(rows)==1 and rows[0][1]>=.90:
            return lookup.get(clean(rows[0][0]))
        # Coloured outlines on the first glyph can disappear in luminance.
        # Require an exact full name in colour AND in the brightest channel.
        if len(rows)!=1 or rows[0][1]<.70:
            return
        candidate = lookup.get(clean(rows[0][0]))
        if not candidate:
            return
        mask = cv2.threshold(img[strip].max(axis=2),105,255,cv2.THRESH_BINARY)[1]
        if not .015 < np.mean(mask > 0) < .55:
            return
        mask = cv2.copyMakeBorder(mask,6,6,6,6,cv2.BORDER_CONSTANT)
        glyphs = cv2.resize(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),None,
                            fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        check = read_ocr(reader,glyphs)
        if (len(check)==1 and check[0][2]>=.90
                and lookup.get(clean(normalize(check[0][0]))) == candidate):
            return candidate

    def inspect_name(self, before, after, engine, *, for_sale=False, zoom=False, swap_title=False):
        """只在新出現的詳情面板中找攻略庫已知棋名。"""
        from tft_strategy import clean
        self.panel_star = None
        ranks = set()
        lookup = {clean(k):k for k in self.stats}
        left,top,right,bottom = 1390,32,1920,812
        img = after[top:bottom,left:right]
        old = before[top:bottom,left:right]
        if cv2.absdiff(img,old).mean()<9:
            return
        # A swap reads four independent names. Try the exact changed HP-title
        # strip before scanning the entire panel, never reuse a previous name.
        if zoom or (swap_title and for_sale):
            name=self.inspect_title_strip(old,img,engine,lookup)
            if name:
                return name
        if zoom:
            # 補讀小字時同步放大基準圖，讓 OCR 框仍對準同一塊變動區域。
            img = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            old = cv2.resize(old, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        names = set()
        labels = set()
        for raw,box,p in read_ocr(engine,img):
            label = normalize(raw)
            if p>=.80 and len(label)<=7 and any(t in label for t in ("射手","坦克","法師","鬥士","專家","刺客")):
                labels.add(label)
            # Only trust explicit stars attached to an exact name in the changed box.
            marked = re.fullmatch(r"(★{1,3})([^★]+)|([^★]+)(★{1,3})", label)
            if marked:
                label = marked[2] or marked[3]
            name = lookup.get(clean(label))
            if marked and not name:
                continue
            if not name and not for_sale:
                name = self._match_champ_name(label)
            if not name or p<.80:
                continue
            x,y,w,h = cv2.boundingRect(box.astype(np.int32))
            x1, y1 = max(0,x), max(0,y)
            x2, y2 = min(img.shape[1],x+w), min(img.shape[0],y+h)
            if y2-y1<11 or x2-x1<16 or cv2.absdiff(img[y1:y2,x1:x2],old[y1:y2,x1:x2]).mean()<18:
                continue
            names.add(name)
            if marked and p>=.93:
                ranks.add((name,len(marked[1] or marked[4])))
        if len(names)==1:
            if len(ranks)==1:
                self.panel_star = ranks.pop()
            name=names.pop()
            if not for_sale and len(labels)==1:
                self.labels[name]=labels.pop()
            return name
        if not names and not for_sale and not zoom:
            return self.inspect_title_strip(old,img,engine,lookup)

    def collapsed(self,bench):
        # 開戰時候補血條可能不同時隱藏，不能把殘留的一兩條當作可用空位。
        return len(bench)<self.capacity-2

    def field_limit(self, stage, level):
        # Confirmed 2-1 Solo Leveling lasts five fights. 2-4 is the carousel.
        if self.solo_start == "2-1" and stage in ("2-1","2-2","2-3","2-4","2-5","2-6"):
            return 1
        return level

    def partial_field(self, board, gap):
        # Loot overlays can briefly hide a whole row with all nine reserves
        # still visible. A real deployment gap or verified merge is independent evidence.
        return not gap and len(board) + 1 < self.last_field_size

    def observe(self, frame, stage=None, *, confirmed_merge=False):
        board,bench = roster(frame)
        if not board or (not confirmed_merge and not bench and not has_space(frame)):
            return False
        if not confirmed_merge and self.collapsed(bench) and (not stage or stage==self.observed_stage or len(bench)<3):
            return False
        # At combat end a survivor can cross the bench region. Do not replace a
        # full formation with the one field and one reserve bar still visible.
        solo_return = (self.field_limit(stage, None) == 1 and len(board) == 1
                       and len(bench) >= self.last_field_size - 1)
        if (not confirmed_merge and not solo_return and len(board)+1 < self.last_field_size
                and self.partial_field(board, has_space(frame))):
            return False
        self.last_field_size = len(board)
        prev_stage = self.observed_stage
        if stage:
            self.observed_stage = stage
        self.capacity = len(bench)
        self.anvil_slots = set(bench_anvils(frame, bench))
        full = self.capacity + len(self.anvil_slots) >= 9
        self.free_reads = 0 if full else self.free_reads+1
        if full:
            self.blocked = True
            self.blocked_reason = (f"{self.capacity}名英雄與{len(self.anvil_slots)}個鐵砧占滿候補"
                                   if self.anvil_slots else "候補血條達9格")
        elif self.free_reads>=2:
            self.blocked = False
            self.blocked_reason = ""
        if not full or (stage and stage != prev_stage):
            self.merge_failed.clear()
        if stage and stage != prev_stage:
            if self.upgrade_holder and self.upgrade_holder[0] != prev_stage:
                self.upgrade_holder = None
            if self.swap_review and self.swap_review[0] != prev_stage:
                self.swap_review = None
            self.gear_caution = {p:v for p,v in self.gear_caution.items() if v[1] == prev_stage}
            # OCR failures apply to this occupant in this round, not the slot forever.
            self.board_unknown_misses.clear()
            self.bench_unknown_misses.clear()
            self.swap_failed.clear()
            self.unchanged_swaps = {k:v for k,v in self.unchanged_swaps.items() if v == prev_stage}
            self.anvil_probed.clear()
            self.bench_failed_slots.clear()
            self.special_failed.clear()
            self.equip_failed_targets.clear()
            self.failed.clear()
            self.special_scanned.clear()
            self.special_scan_limit = 1
            self.emblem_unconfirmed.clear()
        occupied = {bench_slot(x) for x,_ in bench}
        self.ghost_bench_slots.intersection_update(occupied)
        for cache in (self.bench_unknown_misses, self.inspected):
            for slot in set(cache) - occupied:
                cache.pop(slot)
        # A drifting bar may have two old keys. Never resolve conflicting names
        # by dictionary iteration order or assign one name to two detections.
        known = {}
        for u, _ in bench:
            slot = bench_slot(u)
            names = {n for x,n in self.known.items() if bench_slot(x) == slot and abs(x-u)<22}
            if len(names) == 1 and sum(bench_slot(x)==slot for x,_ in bench)==1:
                known[u] = names.pop()
                self.ghost_bench_slots.discard(slot)
        self.known = known
        prior_gear = [(p, r.name) for p,r in self.memory.field.items()
                      if r.name and r.slots and self.roles.get(p) == r.name]
        self._sync_equipment_slots(board)
        prior = self.roles
        self.roles = {}
        for pos in board:
            old = self.same_tile(pos, prior)
            if old is not None and self.same_tile(old, board) == pos:
                self.roles[pos] = prior[old]
        self.memory.sync(self, frame, board, bench)
        self.visible_items = {p for p in board if visible_item_border(frame,p)}
        self.recording_artists = {name:now for name,old in self.recording_artists.items()
                                  if (now:=self.same_tile(old,board)) and self.roles.get(now,name)==name}
        if self.golden_dragon:
            for field, positions in ((True, board), (False, bench)):
                for p in positions:
                    if not moguls_icon(frame, p):
                        continue
                    name = self.roles.get(p) if field else self.known.get(p[0])
                    rec = self.memory.lookup(p, field, name)
                    if "權貴之甲" not in rec.gear and rec.slots < 3:
                        self.memory.put(p, field, replace(rec,gear=(*rec.gear,"權貴之甲"),
                                                         equipped=monotonic(),gear_source="icon"))
                        print(f"[黃金巨龍] {stage} 權貴之甲 場上={field} 格位={p} 額外人口={int(field)}")
        for pos,name in prior_gear:
            match = self.same_tile(pos, board)
            if not match or not self.memory.lookup(match, True, name).slots:
                self.gear_caution[pos] = (name,self.observed_stage)
                print(f"[裝備保護] {self.observed_stage} {name} 原格={pos} 持裝證據中斷，暫緩換下或加裝")
        tiles = {(round(x/40),round(y/40)) for x,y in board}
        for cache in (self.board_unknown_misses, self.board_inspected):
            for tile in set(cache) - tiles:
                cache.pop(tile)
        self.itemized = {new for pos in self.itemized if (new:=self.same_tile(pos,board))}
        return True

    @staticmethod
    def same_tile(pos,board):
        matches = [p for p in board if abs(p[0]-pos[0])<30 and abs(p[1]-pos[1])<32]
        return matches[0] if len(matches)==1 else None

    def remember_unit(self, pos, name, *, field=False):
        """Replace all keys for one verified slot. None invalidates it for reinspection."""
        x, y = pos
        prior = self.memory.lookup(pos, field, name)
        if field and name:
            for old, (holder, _) in list(self.gear_caution.items()):
                if self.same_tile(pos, [old]) and name != holder:
                    del self.gear_caution[old]
        if field and (not name or any(n != name for p,n in self.roles.items()
                                      if self.same_tile(pos, [p]))):
            self.equipment_slots.pop(self.same_tile(pos, self.equipment_slots), None)
            self.itemized = {p for p in self.itemized if not self.same_tile(pos, [p])}
            if self.pending_pair and self.same_tile(pos, [self.pending_pair[1]]):
                self.pending_pair = None
        self.memory.put(pos, field, prior if name else None)
        if field:
            for old in list(self.roles):
                if self.same_tile(pos, [old]):
                    del self.roles[old]
            tile = (round(x/40), round(y/40))
            self.board_unknown_misses.pop(tile, None)
            self.board_inspected.pop(tile, None)
            if name:
                self.roles[pos] = name
        else:
            slot = bench_slot(x)
            for old in list(self.known):
                if bench_slot(old) == slot:
                    del self.known[old]
            self.bench_unknown_misses.pop(slot, None)
            self.inspected.pop(slot, None)
            if name:
                self.ghost_bench_slots.discard(slot)
                self.known[x] = name

    def remember_panel(self, pos, name, *, field=False):
        self.remember_unit(pos, name, field=field)
        reading, self.panel_star = getattr(self, "panel_star", None), None
        if reading and reading[0] == name:
            old = self.memory.lookup(pos, field, name)
            self.memory.put(pos, field, replace(old, star=reading[1], candidate=0,
                                                observed=monotonic(), source="panel"))

    def record_component(self, pos, kind_id, field):
        name = self.roles.get(self.same_tile(pos, self.roles)) if field else self.known.get(pos[0])
        old = self.memory.lookup(pos, field, name)
        if kind_id in COMPONENT_ITEMS and old.slots < 3:
            self.memory.put(pos, field, replace(old, part=COMPONENT_ITEMS[kind_id],
                                                equipped=monotonic(), gear_source="component"))

    def _restore_unit(self, pos, field, record):
        self.remember_unit(pos, record.name, field=field)
        self.memory.put(pos, field, record)
        if field and record.slots:
            if record.gear:
                self.equipment_slots[pos] = record.completed
            self.itemized.add(pos)

    def bought(self, before, after, name):
        if name not in self.stats:
            return
        field_before, old = roster(before)
        field_after, new = roster(after)
        old_slots = {bench_slot(x) for x, _ in old}
        new_slots = {bench_slot(x) for x, _ in new}
        # A full board with an empty bench has no blue vacancy marker.
        # For that first confirmed buy, require an unchanged, unambiguous field.
        first = (not old and not self.capacity and not self.known and field_before
                 and len(field_before) == len(field_after)
                 and all(self.same_tile(pos, field_after) for pos in field_before)
                 and all(self.same_tile(pos, field_before) for pos in field_after))
        merged = None
        if len(field_after)+len(new) < len(field_before)+len(old) and preparation(before):
            merged = self.memory.merge(self, name, (field_before, old), (field_after, new))
        if not merged and not preparation(after):
            return
        if not self.observe(after, confirmed_merge=bool(merged)):
            return
        if (len(old_slots) == len(old) and len(new_slots) == len(new) == len(old)+1
                and old_slots < new_slots and (first or preparation(before))):
            added = next(pos for pos in new if bench_slot(pos[0]) not in old_slots)
            self._restore_unit(added, False, Evidence(name, 1, "purchase", monotonic()))
        elif merged:
            self._restore_unit(*merged)

    def pressure_inspection(self, bench, stage, used, protected=(), failed=(), *,
                            blocked_orb=False, shop=(), late=False, proactive=False):
        """Spend at most three extra reads when unknown full-bench slots block a sale."""
        # Keep the historical two-read safety cap for a blind or blocked panel.
        # A third read is reserved for the common recovery case where the panel
        # has one trusted identity and the remaining slots are still unknown.
        full_reads = used.count("FULL_INSPECT")
        known_count = sum(1 for x, _ in bench if x in self.known)
        extra_reinspect = full_reads >= 2 and not self.blocked and known_count == 1
        size = len(bench)+len(self.anvil_slots)
        early = (proactive and size == 8 and not self.blocked and not blocked_orb
                 and not full_reads and "SELL" not in used and known_count < 5)
        if ((size != 9 and not early)
                or full_reads >= 3
                or (full_reads >= 2 and not extra_reinspect)
                or used.count("SELL_MISS") >= 2):
            return None
        occupied = {bench_slot(x) for x, _ in bench}
        slots = occupied | self.anvil_slots
        if len(slots) != size or not slots <= set(range(9)):
            return None
        blocked = set(failed) | self.ghost_bench_slots
        choices = [(x, y) for x, y in bench if bench_slot(x) not in blocked]
        copies = Counter(self.roles.values())
        copies.update(self.known[x] for x, _ in bench if x in self.known)
        available = 0
        for x, y in choices:
            name = self.known.get(x)
            if not name or copies[name] > 1 or name in protected or name in self.held or name in self.targets:
                continue
            evidence = self.memory.lookup((x,y), False, name)
            if evidence.star < 2 and not evidence.gear:
                available += 1
        # Spend the remaining planning time on an already visible way to free space.
        # The economy planner still checks stars, gear, price and sale eligibility.
        if blocked_orb and (available or any(self.can_merge_buy(n) for n in shop)):
            return None
        unknown = [p for p in choices if p[0] not in self.known]
        if early and (available or any(self.can_merge_buy(n) for n in shop if n)):
            return None
        if available >= 5:
            return None
        if available >= 2 and (late or "FULL_INSPECT" in used):
            # A third read is only for the one-known/unknown-slot recovery
            # case. Existing sale candidates still stop the probe earlier.
            if not (full_reads >= 2 and extra_reinspect and unknown):
                return None
        return self.next_inspection(choices, stage)

    def next_inspection(self,bench,stage):
        # 空格換棋及辨識失敗都可在下一回合重新查詢，先查沒看過的格子。
        unknown = [
            (x,y) for x,y in bench
            if x not in self.known
            and self.inspected.get(bench_slot(x))!=stage
            and self.bench_unknown_misses.get(bench_slot(x), 0) < 2
        ]
        if unknown:
            # Identity invalidation clears inspected[slot]. A separate cursor
            # prevents recycled slots on the left from starving the right end.
            pos = min(unknown,key=lambda p:(bench_slot(p[0])-self.inspection_cursor) % 9)
            self.inspection_cursor = (bench_slot(pos[0])+1) % 9
            self.inspected[bench_slot(pos[0])] = stage
            return pos

    def next_board_inspection(self,board,stage):
        unknown = [
            p for p in board
            if p not in self.roles
            and self.board_inspected.get((round(p[0]/40), round(p[1]/40))) != stage
            and self.board_unknown_misses.get((round(p[0]/40), round(p[1]/40)), 0) < 2
        ]
        if unknown:
            pos = min(unknown, key=lambda p: (self.board_inspected.get((round(p[0]/40), round(p[1]/40)), ""), p[1], p[0]))
            self.board_inspected[(round(pos[0]/40), round(pos[1]/40))] = stage
            return pos

    def sale_veto(self, x, expected, observed):
        """Consume the fresh details panel before authorizing E."""
        pos = (x, None)
        if not observed or observed != expected:
            self.remember_panel(pos, observed)
            return "原格棋名未確認"
        prior = self.memory.lookup(pos, False, observed)
        if prior.star >= 2 or prior.gear:
            self.panel_star = None
            return "原格已有高星或裝備紀錄"
        self.remember_panel(pos, observed)
        if self.memory.lookup(pos, False, observed).star >= 2:
            return "詳情確認為高星棋"

    def verify_sale(self,frame,x,expected_len=8):
        board,bench = roster(frame)
        return bool(board) and len(bench)==expected_len and all(bench_slot(u)!=bench_slot(x) for u,_ in bench)

    @staticmethod
    def returned_slots(before,after):
        """記錄原本空白、出售後出現圖示的裝備格，供核對裝備回收。"""
        added = []
        for slot,y in enumerate((277,330,383,436,489,542,595,647,700,753),1):
            old,new = (f[y-15:y+15,17:47] for f in (before,after))
            if old.std()<26 and new.std()>43 and cv2.absdiff(old,new).mean()>30:
                added.append(slot)
        return added

    def synergy_bonus(self, name):
        if not name or not self.roles:
            return 0
        traits = set(self.guide.traits_of(name))
        if not traits:
            return 0
        board_traits = set()
        for champ in self.roles.values():
            if champ != name:
                board_traits.update(self.guide.traits_of(champ))
        return len(traits & board_traits)

    def priority(self,name):
        copies = list(self.known.values()).count(name)+list(self.roles.values()).count(name)
        merge = bool(copies) and len(merged_stars([1]*(copies+1))) < len(merged_stars([1]*copies))
        synergy = 2 * min(2, self.synergy_bonus(name)) if name else 0
        return 5*(name in self.targets)+2*(copies>0)+4*merge+synergy+int(self.stats.get(name,{}).get("cost",0))

    def can_merge_buy(self, name):
        """滿席時若場上與候補已累計可觸發三合一（單位總數減少）的同名棋，仍允許直接購買合成。"""
        if not name or name in self.merge_failed:
            return False
        copies = list(self.known.values()).count(name) + list(self.roles.values()).count(name)
        return copies >= 2 and len(merged_stars([1] * (copies + 1))) < len(merged_stars([1] * copies))

    def population_bars(self, board):
        """Discount one confirmed pinata only in population math, never in drag geometry."""
        if self.pinata:
            for i, pos in enumerate(board):
                if (not self.same_tile(pos, self.roles) and not self.same_tile(pos, self.equipment_slots)
                        and not self.same_tile(pos, self.itemized) and not self.same_tile(pos, self.visible_items)):
                    return board[:i] + board[i+1:]
        return board

    def can_fit(self, name, level, board):
        level = self.field_limit(self.observed_stage, level)
        board = self.population_bars(board)
        occupied = sum(self.stats.get(self.roles.get(p),{}).get("slots",1) for p in board)
        if self.golden_dragon:
            occupied += sum("權貴之甲" in self.memory.lookup(p, True, self.roles.get(p)).gear for p in board)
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
            if tile.std() < 34:
                continue
            feat = cv2.resize(tile,(6,6),interpolation=cv2.INTER_AREA).flatten()
            dist = np.abs(self.refs-feat).mean(1)
            idx = int(dist.argmin())
            # 排除首格拆卸器、重鑄器和非基礎組件的特殊道具。
            if idx in COMPONENT_ITEMS and dist[idx] < 26:
                result.append((idx,(32,y)))
        return result

    def items(self,frame):
        return dict(self.components(frame))

    def anvil_probe_slots(self, frame, bench, stage):
        """免範本偵測備戰席上「無英雄血條、卻有立體物件（鐵砧）」的候選格。"""
        if frame.shape[:2] != (1057, 1920):
            return []
        champ_slots = {bench_slot(x) for x, _ in bench}
        non_champ = [s for s in range(9) if s not in champ_slots]
        if not non_champ:
            return []
        candidates = [s for s in non_champ if self.anvil_probed.get(s) != stage]
        if not candidates:
            return []
        patches = {}
        for s in non_champ:
            cx = 408 + 121 * s
            patches[s] = frame[695:785, cx - 38:cx + 38].astype(np.float32)
        scored = []
        if len(non_champ) >= 3:
            med = np.median(np.stack([patches[s] for s in non_champ], axis=0), axis=0)
            for s in candidates:
                diff = float(np.abs(patches[s] - med).mean())
                if diff >= 13.0:
                    scored.append((diff, s))
        else:
            for s in candidates:
                cx = 408 + 121 * s
                gray = cv2.cvtColor(frame[695:785, cx - 38:cx + 38], cv2.COLOR_BGR2GRAY)
                edge = float(cv2.Canny(gray, 60, 150).mean())
                if edge >= 12.0:
                    scored.append((edge, s))
        scored.sort(reverse=True)
        return [(s, 408 + 121 * s, 738) for _, s in scored]

    def is_anvil_tooltip(self, ocr_rows):
        """以 OCR 確認該備戰格為任一種鐵砧（散裝／成裝／神器／輔助／聖光），並排除英雄。"""
        texts = [normalize(t) for t, _, p in ocr_rows if p >= 0.45 and normalize(t)]
        if not texts:
            return False, ""
        joined = " ".join(texts)
        for t in texts:
            if len(t) >= 2 and self._match_champ_name(t):
                return False, ""
        anvil_kws = (
            "鐵砧", "鍛造", "軍械庫", "裝備砧",
            "組件砧", "成裝砧", "神器砧", "輔助砧",
            "出售以開啟", "出售以打開", "賣出以開啟", "賣出以打開",
            "出售此", "選擇一件",
        )
        if any(kw in joined for kw in anvil_kws):
            return True, texts[0]
        return False, ""

    def special_item_slots(self, frame):
        """找出裝備欄內非空白、且非 1~8 號基礎散裝的格子（聖光裝／神器／成裝／屬性強化／拆卸器）。"""
        result = []
        if frame.shape[:2] != (1057, 1920):
            return result
        basic_ys = {pos[1] for _, pos in self.components(frame)}
        for y in (277, 330, 383, 436, 489, 542, 595, 647, 700, 753):
            if y in basic_ys:
                continue
            tile = frame[y - 15:y + 15, 17:47]
            if tile.std() < 34:
                continue
            sig = cv2.resize(tile, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
            result.append((y, (32, y), sig))
        return result

    @staticmethod
    def same_special_icon(a, b):
        # 徽章可能共用外框，中心圖樣不同不能只憑全格平均色差沿用名稱。
        diff = np.abs(a - b)
        return diff.mean() < 5 and diff.max() < 30

    def special_icon_at(self, frame, y, sig):
        return any(row == y and self.same_special_icon(icon, sig)
                   for row, _, icon in self.special_item_slots(frame))

    @staticmethod
    def upgrade_icon(sig):
        # Gold diagonal shard on blue. A clipped title alone cannot authorize use.
        ref = np.array([
            [[231,179,139],[240,168,134],[228,163,130],[236,169,137]],
            [[234,158,112],[154,154,143],[82,197,225],[243,175,146]],
            [[183,98,67],[60,172,208],[97,194,204],[240,133,96]],
            [[185,77,38],[126,151,136],[195,123,91],[204,106,71]]],np.float32)
        grid = cv2.resize(sig.reshape(6,6,3).astype(np.float32),(4,4),interpolation=cv2.INTER_AREA)
        diff = np.abs(grid-ref)
        return diff.mean()<13 and diff.max()<50

    @staticmethod
    def adaptive_chest(sig):
        # The bright diagonal buckle distinguishes the chest from hammer and reforger icons.
        pattern = np.array([[80,45,55,46,112,129],[171,117,139,87,128,61],
                            [93,182,209,232,216,134],[33,68,86,162,211,163],
                            [46,38,44,106,82,112],[107,74,55,111,39,62]], np.float32)
        tile = sig.reshape(6,6,3).astype(np.float32)
        error = np.abs(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)-pattern)
        b,g,r = tile.mean(axis=(0,1))
        return bool(error.mean() < 11 and error.max() < 40 and 22 < r-g < 51 and 28 < g-b < 64)

    @staticmethod
    def contract_count(sig):
        # In-game 5-6 and 6-3 tray samples. The yellow counter covers only
        # the top left of the record sleeve. Unknown stacks require a tooltip.
        grid = cv2.resize(sig.reshape(6,6,3).astype(np.float32),(4,4),interpolation=cv2.INTER_AREA)
        ref = np.array([[[33,56,96],[48,84,130],[67,124,188],[49,90,170]],
                        [[42,71,90],[30,50,66],[41,74,112],[27,44,100]],
                        [[27,44,55],[47,66,70],[40,39,59],[25,16,48]],
                        [[29,57,82],[32,62,78],[78,27,82],[72,18,71]]],np.float32)
        for count in (1,2):
            diff = np.abs(grid-ref)
            if diff.mean()<10 and diff.max()<36:
                return count
            ref[:2,:2] = [[[40,152,184],[44,163,198]],[[36,93,111],[31,86,107]]]
        return 0

    def special_candidates(self, frame, scan_available):
        """同批道具逐件檢查。每次只懸停一格，欄位收攏後用新畫面重新定位。"""
        slots = self.special_item_slots(frame)
        if len(slots) >= 3:
            # 保留同批額度，包含可能混在三件徽章中的拆卸器。
            self.special_scan_limit = max(self.special_scan_limit, min(4, len(slots)))
        mundo = "蒙多醫生" in self.roles.values()
        def order(row):
            if mundo and self.contract_count(row[2]):
                return 0
            if self.adaptive_chest(row[2]) or self.upgrade_icon(row[2]):
                return 1
            return 2
        for y, point, sig in sorted(slots, key=order):
            if any(self.same_special_icon(sig, old) for old in self.emblem_unconfirmed):
                continue
            if mundo and self.contract_count(sig):
                yield y, point, sig, {"kind":"contract","name":"蒙多醫生的唱片合約","role":"carry"}
                continue
            if self.adaptive_chest(sig):
                yield y, point, sig, {"kind":"chest", "name":"適配裝備寶箱", "role":"carry"}
                continue
            info = self.lookup_special_cache(sig)
            if info is None:
                if len(self.special_scanned) >= self.special_scan_limit:
                    continue
                if not scan_available and not self.special_scanned:
                    continue
                if any(self.same_special_icon(sig, old) for old in self.special_scanned):
                    continue
            yield y, point, sig, info

    def lookup_special_cache(self, sig):
        for cached_sig, info in self.special_cache:
            if self.same_special_icon(cached_sig, sig):
                return info
        return None

    def remember_special(self, sig, info):
        if info.get("kind") == "unknown":
            return
        for i, (cached_sig, _) in enumerate(self.special_cache):
            if self.same_special_icon(cached_sig, sig):
                self.special_cache[i] = (cached_sig, info)
                return
        self.special_cache.append((sig.copy(), info))

    @staticmethod
    def special_title_crop(before, tip):
        """Canonical hover crop starts at x=52. Locate the long top rim, not sidebar text."""
        if before.shape != tip.shape or tip.shape[:2] != (400,588):
            return
        b,g,r = cv2.split(tip)
        gold = (r > 65) & (r > g) & (g > b) & ((r.astype(int)-b) >= 20)
        changed = cv2.absdiff(before,tip).max(axis=2)
        # The icon centre is 220 px down the capture, 36 px under the rim.
        rows = np.where((gold[:,95:394].mean(1) > .80) &
                        ((changed[:,95:394] > 15).mean(1) > .55))[0]
        rows = rows[(rows>=163)&(rows<=199)]
        if not rows.size or rows[-1]-rows[0]>5:
            return
        top = int(rows[0])
        title = tip[top+6:top+43,92:395]
        if ((title.max(2)<85).mean()<.65 or (title.min(2)>150).sum()<28
                or (changed[top+6:top+43,92:395]>24).mean()<.20):
            return
        return cv2.resize(title,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)

    def special_from_title(self, first, rows):
        """A high-confidence standalone title must corroborate the full-panel fragment."""
        if len(rows)!=1 or rows[0][2]<.90 or first["kind"] not in ("unknown","boost"):
            return first
        title, fragment = normalize(rows[0][0]), first["name"]
        if title in ("重鑄器","裝備重鑄器","裝備拆卸器","平底鍋","金鏟鏟"):
            return {"kind":"ignore","name":title,"role":"none"}
        if (len(fragment)<2 or not (fragment in title or
                (fragment=="無之力" and title=="無盡之力"))):
            return first
        result = self.classify_special_tooltip(rows)
        if (result["kind"]=="equip" and result["name"]==title and
                (title!="竊賊手套" or result.get("exact_gloves_title"))):
            return result
        return first

    @staticmethod
    def resolve_special_retry(first, retry):
        """成批道具補讀只補原標題，不因屬性說明將殘缺的徽章當成消耗品。"""
        if retry["kind"] == "ignore":
            return retry
        name = first["name"].replace("／", "/")
        if (first["kind"] == "unknown" and name == "賊手套" and retry["kind"] == "equip"
                and retry["name"] == "竊賊手套" and retry.get("exact_gloves_title")):
            return retry
        if retry["kind"] == "equip" and retry["name"] == name == "虛空之門":
            return retry
        if retry["kind"] == "masterwork" and name in retry["name"]:
            return retry
        if retry.get("emblem") and name in retry["name"]:
            return retry
        if first["kind"] == "boost" and (
                retry["kind"] != "boost" or retry["name"] != first["name"]
                or not any(k in name for k in ("強化", "增幅", "藥劑", "消耗品", "提升", "加成"))):
            return {"kind": "unknown", "name": name, "role": "carry"}
        return first

    @staticmethod
    def new_tooltip_rows(before, after, rows, scale=1.0):
        """Ignore persistent sidebar text occupying the same pixels before hover."""
        changed = cv2.absdiff(before, after).max(axis=2)
        result = []
        for text,box,score in rows:
            if box is None or not np.asarray(box).size:
                continue
            x,y,w,h = cv2.boundingRect(np.asarray(box,dtype=np.float32).reshape(-1,2)/scale)
            delta = changed[max(0,y):y+h, max(0,x):x+w]
            if x >= 0 and y >= 0 and delta.size and (delta >= 32).mean() >= .08:
                result.append((text,box,score))
        return result

    def classify_special_tooltip(self, ocr_rows, *, icon=None):
        """由懸停提示 OCR 判斷該特殊道具應略過（拆卸／重鑄）還是穿給主力／坦克。"""
        from tft_strategy import clean
        lines = [(normalize(t), p) for t, _, p in ocr_rows if p >= .45 and normalize(t)]
        if not lines:
            return {"kind": "unknown", "name": "", "role": "carry"}
        texts = [t for t, _ in lines]
        joined = " ".join(texts)
        joined_clean = clean(joined)
        # 嚴格排除功能型消耗品，避免誤消耗拆卸器／重鑄器／複製器
        ignore_kws = ("拆卸", "重鑄", "複製", "移除", "分解", "假人", "魔像", "黃金收集", "裝備重", "訓練假人")
        compact = "".join(texts)
        if any(kw in compact for kw in ignore_kws):
            # A stack count may precede the heading. Keep the veto even if
            # only the description identifies a utility item.
            name = texts[0]
            if name.isdigit():
                name = next((t for t in texts[1:] if len(t)<=9 and
                             any(kw in t for kw in ignore_kws)), "功能道具（標題未確認）")
            return {"kind": "ignore", "name": name, "role": "none"}
        if texts[0] in ("平底鍋","金鏟鏟"):
            return {"kind":"ignore","name":texts[0],"role":"none"}
        if texts[0] in ("重器","賊手套","平底","無之力") or texts[0].isdigit():
            return {"kind":"unknown","name":texts[0],"role":"none"}
        if lines[0][1] >= .75 and texts[0] in ("蒙多醫生的唱片合約","蒙多的唱片合約"):
            return {"kind":"contract","name":"蒙多醫生的唱片合約","role":"carry"}
        if texts[0] == "虛空之門":
            if lines[0][1] >= .75:
                return {"kind": "equip", "name": texts[0], "role": "front"}
            return {"kind": "unknown", "name": texts[0], "role": "none"}
        if (lines[0][1] >= .75 and (texts[0] == "傑作升級道具" or
                (texts[0] == "作升級道具" and icon is not None and self.upgrade_icon(icon)))):
            return {"kind":"masterwork", "name":"傑作升級道具", "role":"carry"}
        if any(k in compact for k in ("寶箱", "道具箱", "裝備箱")):
            if (any(k in compact for k in ("適合", "推薦", "適用", "量身", "最適"))
                    and any(k in compact for k in ("英雄", "持有者", "攜帶者", "裝備者"))
                    and any(k in compact for k in ("道具", "裝備"))):
                return {"kind":"chest", "name":"適配裝備寶箱", "role":"carry"}
            return {"kind":"unknown", "name":texts[0], "role":"none"}

        # 1. 優先比對攻略庫已知成裝／聖光裝／神器／紋章
        matched_item = None
        for t in texts:
            ct = clean(t)
            if not ct:
                continue
            if ct in self.guide.items:
                matched_item = self.guide.items[ct]
                break
            for prefix in ("聖光", "光明"):
                if t.startswith(prefix) and clean(t[len(prefix):]) in self.guide.items:
                    matched_item = {"zh": t, "key": self.guide.items[clean(t[len(prefix):])]["key"], "kind": "radiant"}
                    break
            if matched_item:
                break
        if matched_item is None:
            for ck, entry in self.guide.items.items():
                if len(ck) >= 3 and ck in joined_clean and entry.get("kind") != "component":
                    matched_item = entry
                    break

        def infer_role(text, zh_name=""):
            if zh_name in FRONTLINE_ITEMS or any(k in text for k in ("護甲", "物理防禦", "魔防", "魔法防禦", "最大生命", "生命值", "護盾", "雙防", "坦")):
                if not any(k in text for k in ("攻擊速度", "攻速", "法術強度", "魔攻", "暴擊")):
                    return "front"
            if any(k in text for k in ("法術強度", "魔攻", "魔法攻擊", "魔力", "法力")):
                return "ap"
            if any(k in text for k in ("攻擊速度", "攻速", "物理攻擊", "物攻", "攻擊力", "暴擊")):
                return "ad"
            return "carry"

        # 徽章未必收錄在成裝表。只認提示標題，不以說明裡的屬性或「紋章」兩字當消耗品。
        title = texts[0].replace("／", "/")
        suffixes = ("徽章", "紋章")
        split = len(texts) > 1 and texts[1] in suffixes and not title.endswith(suffixes)
        if split:
            title += texts[1]
        # 後綴漏讀時，說明必須明示持有者獲得與標題同名的羈絆。單憑屬性不補字。
        grant = re.compile(r"(?:持有者|攜帶者|裝備者|穿戴者)(?:將|會)?獲得[「【]?"
                           + re.escape(title) + r"[」】]?羈絆")
        corroborated = any(p >= .75 and grant.search(t) for t, p in lines[1:])
        if any(s in compact for s in suffixes) or "羈絆" in joined:
            stem = title[:-2] if title.endswith(suffixes) else title
            if (min(p for _, p in lines[:2 if split else 1]) >= .75
                    and (title.endswith(suffixes) or corroborated)
                    and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9/＆&·-]{2,18}", stem)
                    and not any(k in title for k in ("獲得", "隨機", "持有者", "攜帶者", "裝備者", "轉換", "選擇"))
                    and not any(k in compact for k in ("鐵砧", "軍械庫", "徽章之書", "紋章之書"))
                    and not any(t.endswith(suffixes) and t != title for t in texts[2 if split else 1:])):
                return {"kind": "equip", "name": title, "role": infer_role(joined, title), "emblem": True}
            return {"kind": "unknown", "name": texts[0], "role": "carry"}

        if matched_item is not None:
            if texts[0] == "竊賊手套" and lines[0][1] >= .85:
                return {"kind":"equip", "name":texts[0], "role":"carry", "exact_gloves_title":True}
            zh = matched_item.get("zh") or texts[0]
            return {"kind": "equip", "name": zh, "role": infer_role(joined, zh)}

        # 2. S19 屬性強化消耗品（物攻／魔攻／攻速／生命／雙防等）
        if any(k in joined for k in ("攻擊速度", "攻速")):
            return {"kind": "boost", "name": texts[0] or "攻速強化", "role": "ad"}
        if any(k in joined for k in ("物理攻擊", "物攻", "攻擊力", "暴擊")):
            return {"kind": "boost", "name": texts[0] or "物攻強化", "role": "ad"}
        if any(k in joined for k in ("法術強度", "魔攻", "魔法攻擊", "魔力")):
            return {"kind": "boost", "name": texts[0] or "魔攻強化", "role": "ap"}
        if any(k in joined for k in ("最大生命", "生命值", "生命", "護甲", "物理防禦", "魔防", "魔法防禦", "護盾")):
            return {"kind": "boost", "name": texts[0] or "防禦強化", "role": "front"}
        if any(k in joined for k in ("鐵砧", "軍械庫", "裝備砧")):
            return {"kind": "anvil", "name": texts[0] or "鐵砧", "role": "none"}
        if any(k in joined for k in ("傷害增幅", "增傷", "全能吸血", "吸血", "聖光", "神器")):
            return {"kind": "boost", "name": texts[0] or "特殊道具", "role": infer_role(joined)}
        return {"kind": "unknown", "name": texts[0], "role": "carry"}

    def returned_upgrade(self, item, board):
        """Only remove the original once the chosen radiant item is seen in the tray."""
        if not self.upgrade_holder or self.upgrade_holder[3] != item:
            return
        _, old, holder, _ = self.upgrade_holder
        pos = self.same_tile(old, board)
        if not pos or self.roles.get(pos) != holder or self.missing_gear_evidence(pos,holder):
            return
        rec = self.memory.lookup(pos, True, holder)
        original = item.removeprefix("聖光")
        if original == item or original not in rec.gear:
            return
        gear = list(rec.gear)
        gear.remove(original)
        self.memory.put(pos, True, replace(rec,gear=tuple(gear)))
        key = self.same_tile(pos, self.equipment_slots)
        used = self.equipment_slots.pop(key,rec.slots)
        if used > 1:
            self.equipment_slots[pos] = used-1
        else:
            self.itemized.discard(self.same_tile(pos, self.itemized))
        self.upgrade_holder = None
        print(f"[傑作升級] 道具欄確認={item} 原持有人={holder} 解除原裝備占位")
        return pos

    def gear_holders(self, item, candidates):
        def record(p):
            return self.memory.lookup(p, True, self.roles.get(p))
        route = getattr(getattr(self, "formation_coach", None), "primary", None)
        base = item.removeprefix("聖光").removeprefix("光明")
        if (route or self.guide.comp) and base != "竊賊手套":
            known = [p for p in candidates if self.roles.get(p) in self.stats]
            if known:
                candidates = known
            if base in PROXIMITY_ITEMS:
                candidates = [p for p in candidates if 0 < self.stats.get(
                    self.roles.get(p), {}).get("range", 0) <= 2 and base not in record(p).gear]
            # A short-range carry and a real tank can occupy the same row.
            # Consult this unit's builds before range or the current carry fallback.
            fits = {p: self.guide.holder_fit(base, self.roles.get(p)) for p in candidates}
            best = max(fits.values(), default=0)
            if best:
                return [p for p in candidates if fits[p] == best]
            if base in TANK_ITEMS or base in {"適性神盔", "振奮盔甲", "保衛者之誓", "皇冠守衛"}:
                tanks = [p for p in candidates if self.guide.holder_role(self.roles.get(p)) == "坦"
                         or (self._frontline_holder(self.roles.get(p))
                             and self.guide.holder_role(self.roles.get(p)) != "C")]
                if tanks or base not in TANK_ITEMS:
                    return tanks
                # Without a recommended holder keep defensive gear off unknown
                # backliners, even when the generic selector has no melee option.
                candidates = [p for p in candidates if 0 < (self.stats.get(
                    self.roles.get(p), {}).get("range") or 0) <= 2]
                if self.guide.comp:
                    candidates = [p for p in candidates if self.guide.holder_role(self.roles.get(p)) != "C"]
            elif base in {"無盡之刃", "最後耳語", "死神之刃", "海妖之怒", "鬼索的狂暴之刃"}:
                candidates = [p for p in candidates if self.guide.holder_role(self.roles.get(p)) != "坦"
                              and not any(tag in self.labels.get(self.roles.get(p), "")
                                          for tag in ("法師", "魔攻", "坦克"))]
        return gear_holders(item, candidates,
                            lambda p: self.stats.get(self.roles.get(p), {}).get("range"),
                            lambda p: record(p).gear,
                            lambda p: (record(p).slots or p in self.itemized or p in self.visible_items
                                       or self.same_tile(p, self.equipment_slots) is not None),
                            route=route,
                            identity=self.roles.get,
                            frontline=lambda p: self._frontline_holder(self.roles.get(p)))

    def _frontline_holder(self, name):
        if not name:
            return False
        info = self.stats.get(name, {})
        traits = set(info.get("traits", ()))
        return bool(traits & {"Juggernaut", "Bodyguard", "Frontman", "Bruiser", "Guardian", "Bastion"}
                    or any(k in self.labels.get(name, "") for k in ("坦克", "鬥士", "守護")))

    def pick_special_target(self, info, board, exclude=()):
        """依道具類型與攻略契合度挑選場上最佳配戴單位。"""
        if info.get("kind") == "contract":
            if not any(self.roles.get(p)=="蒙多醫生" for p in board):
                return None
            scores = {}
            for pos in board:
                name = self.roles.get(pos)
                if not name or name=="蒙多醫生" or pos in exclude or name in self.recording_artists:
                    continue
                rec = self.memory.lookup(pos,True,name)
                ranged = self.stats.get(name,{}).get("range",0) >= 3
                damage = sum(g not in FRONTLINE_ITEMS for g in rec.gear)
                scores[pos] = (ranged or pos[1]>=475,damage,rec.star or 1,
                               name in self.targets,self.priority(name))
            return max(scores,key=scores.get,default=None)
        if info.get("kind") == "masterwork":
            craftable = {r[3] for r in self.recipes}
            eligible = {}
            for pos in board:
                name = self.roles.get(pos)
                if not name or pos in exclude or self.missing_gear_evidence(pos,name):
                    continue
                rec = self.memory.lookup(pos,True,name)
                gear = craftable.intersection(rec.gear)
                if not gear or rec.part or not rec.gear_source:
                    continue
                eligible[pos] = (name in self.targets, rec.star or 1,
                                 max(self.guide.fit(g,name) for g in gear),
                                 len(rec.gear),self.priority(name))
            return max(eligible,key=eligible.get,default=None)
        if info.get("kind") == "chest":
            candidates = [p for p in board if p not in exclude and self.roles.get(p)
                          and not self._is_equip_blacklisted(p)
                          and self.memory.lookup(p, True, self.roles[p]).slots < 3]
            def priority(p):
                name = self.roles[p]
                rec = self.memory.lookup(p, True, name)
                return (name in self.targets, rec.star or 1, self.stats.get(name,{}).get("cost",0),
                        self.priority(name), -rec.slots)
            return max(candidates, key=priority, default=None)
        is_equip = info.get("kind") == "equip"
        candidates = [p for p in board if p not in exclude and not (is_equip and self.equipment_full(p))]
        if is_equip:
            candidates = self.gear_holders(info.get("name", ""), [
                p for p in candidates if not self._is_equip_blacklisted(p)
                and not self.memory.lookup(p, True, self.roles.get(p)).part])
        if info.get("name") == "虛空之門":
            # A permanent item. Avoid unidentified units and keep backline slots free.
            eligible = {}
            for pos in candidates:
                champ = self.roles.get(pos)
                if not is_equip or not champ or pos[1] >= 475 or self._is_equip_blacklisted(pos):
                    continue
                rec = self.memory.lookup(pos, True, champ)
                if pos in self.visible_items and not rec.slots:
                    continue
                if rec.slots < 3 and not rec.part and "虛空之門" not in rec.gear:
                    eligible[pos] = ("坦克" in self.labels.get(champ, ""), -rec.slots, rec.star or 1)
            return max(eligible, key=eligible.get, default=None)
        if not candidates:
            return None
        role = info.get("role", "carry")
        name = info.get("name", "")

        def score_unit(p):
            champ = self.roles.get(p)
            fit = self.guide.fit(name, champ) if (is_equip and champ) else 0
            lbl = self.labels.get(champ, "") if champ else ""
            is_front = p[1] < 475
            role_bonus = 0
            if role == "front":
                role_bonus = (2 if "坦克" in lbl else 1 if "鬥士" in lbl else 0) + (2 if is_front else 0)
            elif role == "ap":
                role_bonus = (2 if ("法師" in lbl or "魔攻" in lbl) else 0) + (2 if not is_front else 0)
            elif role == "ad":
                role_bonus = (2 if ("射手" in lbl or "刺客" in lbl) else 1 if "鬥士" in lbl else 0) + (1 if not is_front else 0)
            else:
                role_bonus = 1 if not is_front else 0
            is_target = 1 if (champ and champ in self.targets) else 0
            cost = int(self.stats.get(champ, {}).get("cost", 0)) if champ else 0
            return (fit, role_bonus, is_target, cost, self.priority(champ) if champ else 0)

        return max(candidates, key=score_unit)

    def _sync_equipment_slots(self, board):
        """持裝、升星時血條會上移。只在新舊位置能一對一核對時保留格數。"""
        def nearby(pos, positions):
            return [p for p in positions if abs(p[0]-pos[0]) < 30 and abs(p[1]-pos[1]) < 45]

        updated = {}
        for old, used in self.equipment_slots.items():
            matches = nearby(old, board)
            if len(matches) != 1:
                continue
            pos = matches[0]
            if len(nearby(pos, self.equipment_slots)) != 1:
                continue
            if old in self.roles and pos in self.roles and self.roles[old] != self.roles[pos]:
                continue
            updated[pos] = used
        self.equipment_slots = updated

    def equipment_full(self, pos):
        tile = self.same_tile(pos, self.equipment_slots)
        return tile is not None and self.equipment_slots[tile] >= 3

    def reserve_chest_slot(self, pos):
        """Reserve capacity after two-frame consumption, without inventing a gear name."""
        prior = self.same_tile(pos, self.equipment_slots)
        known = self.memory.lookup(pos, True, self.roles.get(pos)).slots
        used = max(known, self.equipment_slots.pop(prior, 0))
        self.equipment_slots[pos] = min(3, used + 1)
        self.itemized.add(pos)

    def record_completed_item(self, pos, name):
        """只記錄已驗證的成裝。竊賊手套會佔用全部三格。"""
        old = self.same_tile(pos, self.equipment_slots)
        used = self.equipment_slots.pop(old, 0)
        if used < 3:
            record = self.memory.lookup(pos, True, self.roles.get(self.same_tile(pos, self.roles)))
            gear = (name,) if name == "竊賊手套" else (*record.gear, name)
            self.memory.put(pos, True, replace(record, gear=gear[:3], part=None, equipped=monotonic(),
                                               gear_source="verified"))
            self.itemized.add(pos)
        self.equipment_slots[pos] = 3 if name == "竊賊手套" else min(3, used + 1)

    def verify_special_slots(self, target, name, y, before_tile, first, second, *, record_item=True):
        """整件穿戴只在原格持續改變、同一目標仍可見時記帳。"""
        if not name or name in COMPONENT_ITEMS.values():
            return
        previous = None
        first_tile = first[y-15:y+15, 17:47]
        for frame in (first, second):
            board, bench = roster(frame)
            pos = self.same_tile(target, board)
            if pos is None or not bench or self.collapsed(bench):
                return
            tile = frame[y-15:y+15, 17:47]
            change = cv2.absdiff(before_tile, tile).mean()
            if change <= 8.5 or cv2.absdiff(first_tile, tile).mean() >= change:
                return
            if previous is not None and not self.same_tile(previous, [pos]):
                return
            previous = pos
        if record_item:
            self.record_completed_item(previous, name)
        return previous

    @staticmethod
    def _tray_visible(before, frame, src):
        # 整欄遮黑也會讓圖示消失。原格左右兩側的欄框必須仍在。
        sx, sy = src
        for left in (sx-30, sx+24):
            edge = np.s_[sy-18:sy+18, left:left+6]
            if cv2.absdiff(before[edge], frame[edge]).mean() > 12:
                return False
        return True

    def verify_emblem_frames(self, target, name, y, before, frames, *, record_item=True):
        """徽章或成裝離欄、其餘圖示仍在且同一目標連續可見，才登記一次穿戴。"""
        slots = self.special_item_slots(before)
        source = next((sig for row, _, sig in slots if row == y), None)
        if source is None or (record_item and self.equipment_full(target)):
            return None
        remaining = [sig for row, _, sig in slots if row != y]
        basic = [kind for kind, _ in self.components(before)]
        tile = before[y-15:y+15, 17:47]
        previous = None
        unchanged = 0
        changed = False
        for frame in frames:
            if frame is None:
                return None
            if (not self._tray_visible(before, frame, (32,y))
                    or [kind for kind, _ in self.components(frame)] != basic):
                changed = True
                previous = None
                unchanged = 0
                continue
            current = self.special_item_slots(frame)
            board, bench = roster(frame)
            if (name=="蒙多醫生的唱片合約" and not record_item and self.contract_count(source)==2
                    and len(current)==len(slots) and bench and not self.collapsed(bench)
                    and self.same_tile(target,board)
                    and all(a==b and (self.contract_count(sig)==1 if a==y else self.same_special_icon(sig,old))
                            for (a,_,sig),(b,_,old) in zip(current,slots))):
                if previous is not None and changed and self.same_tile(target,roster(previous)[0]):
                    prior = self.special_item_slots(previous)
                    if len(prior)==len(current) and all(a==b and self.same_special_icon(s,t)
                            for (a,_,s),(b,_,t) in zip(prior,current)):
                        return True
                changed = True
                previous = frame
                continue
            same = (len(current) == len(slots)
                    and all(a == b and self.same_special_icon(sig, old)
                            for (a, _, sig), (b, _, old) in zip(current, slots))
                    and cv2.absdiff(frame[y-15:y+15, 17:47], tile).mean() <= 8.5)
            changed |= not same
            unchanged = unchanged + 1 if (same and bench and not self.collapsed(bench)
                                          and self.same_tile(target, board)) else 0
            if (len(current) != len(remaining)
                    or cv2.matchTemplate(frame[y-15:y+15, 17:47], tile, cv2.TM_CCOEFF_NORMED)[0, 0] >= .90
                    or any(row == y and self.same_special_icon(sig, source) for row, _, sig in current)
                    or not all(self.same_special_icon(sig, old) for (_, _, sig), old in zip(current, remaining))):
                previous = None
                continue
            if previous is not None:
                pos = self.verify_special_slots(target, name, y, tile, previous, frame, record_item=record_item)
                if pos is not None:
                    return True
            previous = frame
        return False if unchanged >= 3 and not changed else None

    def missing_gear_evidence(self, pos, name):
        return any((not name or name == holder) and self.same_tile(pos, [p]) is not None
                   for p,(holder,_) in self.gear_caution.items())

    def _is_equip_blacklisted(self, pos):
        return self.equipment_full(pos) or self.missing_gear_evidence(pos,self.roles.get(pos)) or any(
            abs(pos[0] - bx) < 35 and abs(pos[1] - by) < 35 for bx, by in self.equip_failed_targets
        )

    def record_equip_failure(self, target_xy):
        """記錄本回合給裝失敗座標（通常已滿 3 裝或偏移），立刻換配次佳單位。"""
        bx, by = int(target_xy[0]), int(target_xy[1]) - 48
        self.equip_failed_targets.add((bx, by))
        if self.pending_pair is not None:
            _, p_pos, _ = self.pending_pair
            if abs(p_pos[0] - bx) < 35 and abs(p_pos[1] - by) < 35:
                self.pending_pair = None

    def _recipe_stamp(self, pos):
        name = self.roles.get(pos)
        rec = self.memory.lookup(pos, True, name)
        if name and rec.part and rec.gear_source == "component" and rec.equipped:
            return name, rec.part, rec.equipped

    def can_start_recipe(self, parts, board):
        """Check whether a two-drag window is useful without sampling the equipment policy."""
        holders = [p for p in board if self.roles.get(p) in self.stats
                   and not self._is_equip_blacklisted(p)
                   and not self.memory.lookup(p, True, self.roles[p]).part]
        counts = Counter(parts)
        return bool(holders) and any(
            counts[a] and counts[b] >= 1 + (a == b)
            and self.failed.get(a, 0) < 2 and self.failed.get(b, 0) < 2
            and self.gear_holders(item, holders)
            for a, b, _, item in self.recipes
        )

    def equip(self,frame,board,strict=False):
        """兩件已知組件交給同一隻棋子，第一件移出道具欄後才送第二件；已失敗目標本回合自動跳過換人。"""
        parts = self.components(frame)
        avail_board = [p for p in board if not self._is_equip_blacklisted(p)]
        if not avail_board:
            return
        counts = Counter(k for k, _ in parts)
        if self.pending_pair:
            need, pos, result = self.pending_pair
            pos = self.same_tile(pos, avail_board)
            if not pos or self.failed.get(need,0)>=2:
                return
            if not counts[need]:
                stamp = self._recipe_stamp(pos)
                if not stamp:
                    return
                # Pandora can replace the partner between rounds. Never reuse
                # the recipe by tile alone after a swap, sale or another drag.
                self.waiting_recipes[stamp] = need, result
                self.pending_pair = None
                print(f"[配裝] {stamp[0]} 暫缺{COMPONENT_ITEMS[need]}，保留{result}，檢查其他持有人")
        if not self.pending_pair and self.waiting_recipes:
            for pos in avail_board:
                stamp = self._recipe_stamp(pos)
                if stamp in self.waiting_recipes:
                    need, result = self.waiting_recipes[stamp]
                    if counts[need] and self.failed.get(need,0)<2:
                        self.pending_pair = need, pos, result
                        del self.waiting_recipes[stamp]
                        break
        if self.pending_pair:
            need, pos, result = self.pending_pair
            pos = self.same_tile(pos, avail_board)
            src = next(src for kind,src in reversed(parts) if kind==need)
            return "EQUIP",src,(pos[0],pos[1]+48),(need,None,counts[need],result)
        # 第二件未扣時，原持有人身上仍有散件。再送另一組的第一件會先與舊件合成。
        # 既有合裝的第二件在上方獨立處理，不能因散件佔第三格而擋下。
        avail_board = [p for p in avail_board
                       if not self.memory.lookup(p, True, self.roles.get(p)).part]
        if not avail_board:
            return
        policy = getattr(self, "equipment_learner", None)
        coach = getattr(self, "formation_coach", None)
        if coach and coach.primary:
            # A misplaced frontliner is still a tank. Do not give the first
            # component to an unknown holder merely because of its current row.
            known = [p for p in avail_board if self.roles.get(p) in self.stats]
            if known:
                avail_board = known
        fallback, candidates = None, []
        for a,b,front,result in sorted(self.recipes,key=lambda t:(-self.guide.fit(t[3]), -(t[3] in UNIVERSAL_SLAM_ITEMS))):
            if strict:
                comp_fit = self.guide.fit(result)
                if self.guide.comp:
                    if comp_fit <= 0 and not (len(parts) >= 5 and result in UNIVERSAL_SLAM_ITEMS):
                        continue
                elif result not in UNIVERSAL_SLAM_ITEMS and len(parts) < 5:
                    continue
            count_a = sum(kind==a for kind,_ in parts)
            count_b = sum(kind==b for kind,_ in parts)
            if count_a<1 or count_b<1+(a==b):
                continue
            if self.failed.get(a,0)<2:
                first,second,count = a,b,count_a
            elif a!=b and self.failed.get(b,0)<2:
                first,second,count = b,a,count_b
            else:
                continue
            holders = self.gear_holders(result, avail_board)
            if not holders:
                continue
            guide_targets = [p for p in holders if p in self.roles and self.guide.fit(result,self.roles[p])>0]
            row_targets = [p for p in holders if (p[1]<475)==front]
            if coach and coach.primary:
                role_targets = [p for p in holders
                                if (self.stats.get(self.roles.get(p), {}).get("range", 4) <= 2) == front]
                row_targets = role_targets or row_targets
            targets = guide_targets or row_targets or holders
            if targets:
                def role_rank(p):
                    lbl = self.labels.get(self.roles.get(p), "")
                    if front:
                        return 2 if "坦克" in lbl else 1 if "鬥士" in lbl else 0
                    if first in (5, 6) and second in (5, 6):
                        return 2 if ("法師" in lbl or "魔攻" in lbl) else 0
                    return 2 if "射手" in lbl else 1 if ("法師" in lbl or "刺客" in lbl) else 0
                def holder_rank(p):
                    champ = self.roles.get(p)
                    if not champ:
                        return 0
                    if self.guide.fit(result, champ) > 0:
                        return 3
                    if self.targets and champ not in self.targets and self.stats.get(champ, {}).get("cost", 9) <= 2:
                        return 2
                    return 1
                src = next(src for kind,src in reversed(parts) if kind==first)
                key = (first,second,count,result)
                if fallback is None:
                    x,y = max(sorted(targets),key=lambda p:(self.guide.fit(result,self.roles[p]) if p in self.roles else 0,
                                                            role_rank(p),
                                                            self.memory.lookup(p,True,self.roles.get(p)).star if coach else 0,
                                                            holder_rank(p),
                                                            self.priority(self.roles.get(p))))
                    fallback = "EQUIP",src,(x,y+48),key
                candidates.extend(("EQUIP", src, (x, y+48), key) for x,y in sorted(targets))
        if candidates and (self.guide.comp or (coach and coach.primary)):
            def preference(plan):
                x, y = plan[2]
                pos = x, y-48
                name = self.roles.get(pos)
                item = plan[3][3]
                gear = self.memory.lookup(pos, True, name).gear
                return (item not in gear, self.guide.holder_fit(item, name))
            best = max(map(preference, candidates))
            candidates = [plan for plan in candidates if preference(plan) == best]
            if fallback not in candidates:
                fallback = candidates[0]
        if policy is not None:
            try:
                return policy.choose(self, parts, candidates, fallback)
            except Exception as exc:
                self.equipment_learner = None
                print(f"[配裝學習] 選擇失敗，本場沿用原配裝流程 {exc}")
        return fallback

    def plan(self, frame, level, used, allow_swap=False):
        board, bench = roster(frame)
        if not bench or not board or not level or len(board) > level:
            return
        front = [p for p in board if p[1] < 475]
        back = [p for p in board if p[1] >= 475]
        def target():
            for x in (957, 1080, 836, 1195, 722, 1305, 607):
                if all(abs(x-u)>85 for u,v in front):
                    return (x,441)
        front_dest = target()
        if len(board) < level and has_space(frame) and used.count("BENCH") < 2:
            fit_cands = [p for p in bench if self.can_fit(self.known.get(p[0]),level,board)]
            board_names = {n for n in self.roles.values() if n}
            non_dup = [p for p in fit_cands if self.known.get(p[0]) not in board_names]
            candidates = non_dup if non_dup else fit_cands
            if candidates:
                x,y = max(candidates,key=lambda p:self.priority(self.known.get(p[0])))
                name = self.known.get(x)
                suggested = self.guide.position(name,level)
                ranged = self.stats.get(name,{}).get("range",4)>2
                place_dest = front_dest
                if ranged:
                    place_dest = next(((u,635) for u in (1305,607,1195,722,1080,836,957) if all(abs(u-v)>85 for v,_ in back)),None)
                if suggested:
                    row,col = suggested
                    if ranged and row<2:
                        row = 3
                    tx,ty = (607,722,836,957,1080,1195,1305)[col], (410,480,555,635)[row]
                    if all(abs(u-tx)>85 or abs(v+48-ty)>52 for u,v in board):
                        place_dest = tx,ty
                if not place_dest:
                    row_order = (635,555,480,410) if ranged else (441,480,555,635)
                    col_order = (1305,607,1195,722,1080,836,957) if ranged else (957,1080,836,1195,722,1305,607)
                    place_dest = next(
                        ((tx,ty) for ty in row_order for tx in col_order
                         if all(abs(u-tx)>85 or abs(v+48-ty)>52 for u,v in board)),
                        None,
                    )
                if place_dest:
                    return "BENCH", (x,y+47), place_dest, len(board)
        back = [p for p in back if self.stats.get(self.roles.get(p),{}).get("range",4)<=2]
        if len(front) < min(3, level//2) and back and front_dest and used.count("POSITION") < 2:
            x,y = min(back, key=lambda p:abs(p[0]-1000))
            return "POSITION", (x,y+48), front_dest, len(front)
        if allow_swap and len(board) == level and not self.pending_pair and used.count("SWAP") < 1:
            bench_targets = [
                p for p in bench
                if self.known.get(p[0]) in self.targets
                and self.stats.get(self.known.get(p[0]), {}).get("slots", 1) == 1
            ]
            board_fillers = [
                p for p in board
                if p in self.roles and self.roles[p] not in self.targets
                and p not in self.itemized and p not in self.visible_items
                and self.stats.get(self.roles[p], {}).get("slots", 1) == 1
                and self.stats.get(self.roles[p], {}).get("cost", 9) <= 2
            ]
            if bench_targets and board_fillers:
                bx, by = max(bench_targets, key=lambda p: self.priority(self.known.get(p[0])))
                fx, fy = min(board_fillers, key=lambda p: self.priority(self.roles[(p[0], p[1])]))
                bn, fn = self.known[bx], self.roles[(fx, fy)]
                pair_key = (bench_slot(bx), round(fx / 40), round(fy / 40))
                if (pair_key not in self.swap_failed and (pair_key,bn,fn) not in self.unchanged_swaps
                        and self.priority(bn) > self.priority(fn)):
                    return "SWAP", (bx, by + 47), (fx, fy + 48), ((fx, fy), bx, bn, fn)
        if used.count("EQUIP") < 4:
            return self.equip(frame,board,strict=bool(self.observed_stage))

    def drag_ready(self, plan, before, latest):
        """送出前只核對原指令，不重選棋子或配裝。"""
        if latest is None:
            return "回合或商店未確認"
        code, (sx, sy), (tx, ty), key = plan
        old_board, old_bench = roster(before)
        board, bench = roster(latest)
        if (not bench or self.collapsed(bench) or len(bench) != len(old_bench)
                or len(board) != len(old_board) or any(not self.same_tile(p, board) for p in old_board)):
            return "棋盤或候補變動"
        if code == "BENCH":
            if not has_space(before) or not has_space(latest):
                return "未連續確認藍色人口空位"
            origin = self.same_tile((sx, sy-47), bench)
            if (not origin or abs(origin[0]-sx) > 8 or abs(origin[1]+47-sy) > 8
                    or len(board) != key or sum(bench_slot(x) == bench_slot(sx) for x,_ in bench) != 1):
                return "候補起點或人口已變"
            if any(abs(x-tx) < 85 and abs(y+48-ty) < 55 for x,y in board):
                return "上棋落點已占用"
        elif code == "POSITION":
            source = self.same_tile((sx, sy-48), board)
            if not source or abs(source[0]-sx) > 8 or abs(source[1]+48-sy) > 8:
                return "起點已偏移"
            if any(abs(x-tx) < 70 and abs(y+48-ty) < 55 for x, y in board):
                return "落點已占用"
        elif code == "EQUIP":
            target = self.same_tile((tx, ty-48), board)
            if not target or abs(target[0]-tx) > 8 or abs(target[1]+48-ty) > 8 or self.equipment_full(target):
                return "目標偏移或滿裝"
            kind, need, count, result = key
            parts = self.components(latest)
            if (parts != self.components(before) or (kind, (sx, sy)) not in parts
                    or sum(k == kind for k, _ in parts) != count):
                return "組件位置或數量改變"
            if need is None:
                if not self.pending_pair:
                    return "無待合裝紀錄"
                expected, holder, recipe = self.pending_pair
                if expected != kind or recipe != result or self.same_tile(holder, board) != target:
                    return "待合裝目標不符"
        else:
            return "未知操作"
        return ""

    @staticmethod
    def _equip_scene_matches(before, frame, original_board, original_bench, board, bench, target):
        """只用於拖後核對。血條隱藏時檢查原格棋身，不推算候補數或可用空位。"""
        if not original_bench or len(board) != len(original_board):
            return False
        for x, y in original_board:
            if sum(abs(u-x) <= 8 and abs(v-y) <= 8 for u, v in board) != 1:
                return False
        if any(not any(abs(x-u) <= 8 and abs(y-v) <= 8 for u, v in original_bench)
               for x, y in bench):
            return False
        # 候補位置及穿裝目標都要有足夠紋理，避開血條及裝備圖示，僅容許小幅待機動畫。
        for x, y in [*original_bench, target]:
            old = before[y+24:y+68, x-24:x+24]
            area = frame[y+20:y+72, x-28:x+28]
            if cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).std() < 16:
                return False
            scores = cv2.matchTemplate(area, old, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (dx, dy) = cv2.minMaxLoc(scores)
            if peak < .90 or cv2.absdiff(old, area[dy:dy+44, dx:dx+48]).mean() > 18:
                return False
        return True

    def verify_equip_frames(self, plan, frames, *, confirmations=2, before=None):
        """只覆核同一次拖曳。穩定扣件才接續合裝，來源持續未動才計失敗。"""
        _, src, (tx, ty), (kind_id, need, count, result) = plan
        target = (tx, ty - 48)
        check_bodies = False
        if before is not None:
            original = self.components(before)
            old_board, old_bench = roster(before)
            old_target = self.same_tile(target, old_board)
            if ((kind_id, src) not in original or sum(k == kind_id for k, _ in original) != count
                    or old_target is None or self.equipment_full(old_target)):
                print("[裝備覆核] 拖前原格、數量或目標不符")
                return None
            # 只補驗已送出的第二件。候補消失時不得用此途徑放行下一次拖曳。
            if need is None and self.pending_pair and confirmations >= 2 and old_bench and not self.collapsed(old_bench):
                expected, holder, recipe = self.pending_pair
                check_bodies = (expected == kind_id and recipe == result
                                and self.same_tile(holder, old_board) == old_target)
            remaining = original.copy()
            remaining.remove((kind_id, src))
            expected_kinds = sorted(k for k, _ in remaining)
            # 同類補位時原圖不會變。依原順序推算整列前移，至少要有異種圖示移入同類舊格。
            shifted = [(k, xy) for (k, _), (_, xy) in zip(remaining, original)]
            visible_shift = any(k != kind_id and (kind_id, xy) in original
                                for k, xy in shifted if xy[1] > src[1])
            sx, sy = src
            roi = np.s_[sy-15:sy+15, sx-15:sx+15]
            source = before[roi]

        trace = []
        previous = None
        saw_drop = False
        consumed = unchanged = 0
        for frame in frames:
            if frame is None:
                print(f"[裝備覆核] 觀察中斷 前幀={trace}")
                return None
            board, bench = roster(frame)
            pos = self.same_tile(target, board)
            hidden = not bench or self.collapsed(bench)
            bench_ok = not hidden
            if pos is not None and hidden and check_bodies:
                bench_ok = self.same_tile(holder, [pos]) is not None and self._equip_scene_matches(
                    before, frame, old_board, old_bench, board, bench, old_target)
            if pos is None or not bench_ok:
                trace.append("目標不明" if pos is None else f"候補不穩({len(bench)})")
                consumed = unchanged = 0
                previous = None
                continue
            parts = self.components(frame)
            slots = [xy for i, xy in parts if i == kind_id]
            dropped = len(slots) == count - 1
            stayed = len(slots) == count and src in slots
            if before is not None:
                saw_drop |= dropped
                tile = frame[roi]
                change = cv2.absdiff(source, tile).mean()
                if not self._tray_visible(before, frame, src):
                    trace.append("欄框遮擋")
                    consumed = unchanged = 0
                    previous = None
                    continue
                # 原格變暗可能只讓組件分類器漏讀，須排除仍看得到同一圖案的情況。
                cleared = (src not in slots and change > 8.5
                           and cv2.matchTemplate(tile, source, cv2.TM_CCOEFF_NORMED)[0, 0] < .90)
                compacted = src in slots and visible_shift and parts == shifted
                dropped = dropped and sorted(k for k, _ in parts) == expected_kinds and (cleared or compacted)
                stayed = stayed and parts == original and change <= 8.5
                if previous is not None:
                    last_pos, last_parts, last_tile, last_hidden = previous
                    if (last_hidden != hidden or not self.same_tile(last_pos, [pos]) or last_parts != parts
                            or cv2.absdiff(last_tile, tile).mean() > 8.5):
                        consumed = unchanged = 0
                previous = pos, parts, tile, hidden
                if hidden:
                    # 僅接受確實清格的扣件，不以補位、原格未動或血條消失判定成功或失敗。
                    dropped = dropped and cleared
                    stayed = False
            detail = f"欄位不穩({len(slots)}/{count})"
            if before is not None and not dropped and not stayed:
                detail += f" 原格差={change:.1f} 同類位置={slots} 其餘組件吻合={sorted(k for k, _ in parts) == expected_kinds}"
            trace.append(("棋身補驗:" if hidden else "") +
                         ("扣件" if dropped else "原格未動" if stayed else detail))
            consumed = consumed + 1 if dropped else 0
            unchanged = unchanged + 1 if stayed else 0
            required = max(3, confirmations) if hidden else confirmations
            if consumed >= required:
                if before is not None:
                    print(f"[裝備覆核] 目標={pos} 逐幀={trace}")
                self.itemized.add(pos)
                completed = False
                if need and confirmations >= 2:
                    self.record_component(pos, kind_id, True)
                if need is None and self.pending_pair and confirmations >= 2:
                    expected, holder, recipe = self.pending_pair
                    if expected == kind_id and recipe == result and self.same_tile(holder, [pos]):
                        self.record_completed_item(pos, result)
                        completed = True
                self.pending_pair = (need, pos, result) if need else None
                policy = getattr(self, "equipment_learner", None)
                if policy is not None:
                    if before is not None and confirmations >= 2:
                        try:
                            policy.confirm(self, plan, pos, completed)
                        except Exception as exc:
                            self.equipment_learner = None
                            print(f"[配裝學習] 樣本登記失敗，本場沿用原配裝流程 {exc}")
                    else:
                        policy.pending = None
                return True
        # 留足道具欄更新時間，不能在前兩幀仍未更新時就判定失敗。
        if before is not None:
            print(f"[裝備覆核] 目標={target} 逐幀={trace}")
        if unchanged >= confirmations and not saw_drop:
            self.failed[kind_id] = self.failed.get(kind_id, 0) + 1
            return False
        return None

    def verify_bench_frames(self, plan, before, frames, *, inspect_slot=None, current=None, retry_drag=None):
        """核對原格、落點與棋名。只有原棋確實未移動時，才允許補拖同一筆一次。"""
        _, (sx, _), (tx, ty), count = plan
        slot = bench_slot(sx)
        original, bench = roster(before)
        slots = {bench_slot(x) for x, _ in bench}
        if len(original) != count or slot not in slots or len(slots) != len(bench):
            return None
        remaining = slots - {slot}
        keys = [k for k in self.known if bench_slot(k) == slot]
        names = {self.known[k] for k in keys}
        name = names.pop() if len(names) == 1 else None
        last_seen = None

        def observe_drop(frame):
            nonlocal last_seen
            board, bench = roster(frame)
            visible = {bench_slot(x) for x, _ in bench}
            last_seen = (len(board), sorted(visible))
            if len(visible) != len(bench):
                return "unstable", None, None
            matched = {self.same_tile(pos, board) for pos in original}
            intact = None not in matched and len(matched) == count
            source = next((p for p in bench if bench_slot(p[0]) == slot), None)
            if len(board) == count and intact and visible == slots:
                return "unchanged", None, source
            # An occupied source can also be an accidental swap into a missed
            # unit. Two names alone cannot distinguish that from a refill.
            refill = visible == slots and intact and len(slots) < 9 and has_space(before)
            # 舊棋血條短暫漏讀時仍可追蹤新落點，但不能靠候補減一就認定上棋成功。
            partial = (visible == remaining and len(board) == count
                       and None in matched and len(matched) == count)
            if not partial and (len(board) != count + 1 or (visible != remaining and not refill)):
                return "unstable", None, None
            # 只考慮落點附近唯一的新血條。不可把既有棋子或遠處新增的血條當成目標。
            added = [(x, y) for x, y in board if abs(x - tx) < 85 and abs(y + 48 - ty) < 55
                     and not any(abs(x-u) < 30 and abs(y-v) < 32 for u, v in original)]
            if len(added) != 1:
                return "unstable", None, None
            pos = added[0]
            if partial:
                return "partial", pos, None
            strict = intact and not refill and abs(pos[0] - tx) < 70
            return ("placed" if strict else "check_name"), pos, source

        def same_source(a, b):
            return a == b if a is None or b is None else self.same_tile(a, [b]) is not None

        outgoing = self.memory.lookup((sx, None), False, name)

        def replace_source(replacement):
            self.memory.put((sx, None), False, None)
            for k in keys:
                self.known.pop(k, None)
            if replacement:
                self.remember_unit((replacement[0], None), replacement[1])

        def commit(pos, replacement=None):
            self.equipment_slots.pop(self.same_tile(pos, self.equipment_slots), None)
            replace_source(replacement)
            if name:
                self._restore_unit(pos, True, outgoing)
            self.bench_failed_slots.discard(slot)
            self.capacity = len(remaining) + int(replacement is not None)
            return True

        previous = None
        unchanged = 0
        stable = False
        saw_drop = False
        for frame in frames:
            if frame is None:
                return None
            status, pos, source = observe_drop(frame)
            saw_drop |= pos is not None
            unchanged = unchanged + 1 if status == "unchanged" else 0
            stable = bool(pos and previous and self.same_tile(pos, [previous[1]])
                          and same_source(source, previous[2]))
            if stable and status == previous[0] == "placed":
                # 連拍的兩幀只驗證血條。回合與商店也要在提交記憶前重驗。
                if current is not None:
                    final = current()
                    if final is None:
                        print("[上棋覆核] 末幀回合、商店或控制未確認")
                        return None
                    final_state, dest, _ = observe_drop(final)
                    if final_state != "placed" or not self.same_tile(pos, [dest]):
                        print(f"[上棋覆核] 末幀位置變動 {pos} → {final_state} {dest}")
                        return None
                    pos = dest
                return commit(pos)
            previous = (status, pos, source) if pos else None

        if previous and not stable and name and inspect_slot and current:
            # 最後一幀才看見落點時，補看一次同回合畫面，仍須認名與關閉面板後覆核。
            late = current()
            if late is None:
                return None
            _, dest, bar = observe_drop(late)
            if dest and self.same_tile(pos, [dest]) and same_source(source, bar):
                stable, pos, source = True, dest, bar

        if stable and name and inspect_slot and current:
            print(f"[上棋覆核] 原格={slot} 目標={(tx, ty)} 新血條={pos} 原格血條={source}")
            if inspect_slot(pos[0], pos[1]+48, field=True, verify_only=True) != name:
                print(f"[上棋覆核] 原格={slot} 落點棋名未確認")
                return None
            occupant = None
            if source:
                occupant = inspect_slot(source[0], source[1]+48, verify_only=True)
                if not occupant or occupant == name:
                    print(f"[上棋覆核] 原格={slot} 補位棋名未確認")
                    return None
            final = current()
            if final is None:
                return None
            final_state, dest, bar = observe_drop(final)
            if (final_state not in ("placed", "check_name") or not self.same_tile(pos, [dest])
                    or not same_source(source, bar)):
                return None
            if bar:
                print(f"[上棋覆核] 原格={slot} 已確認補位 候補={len(slots)} 落點={dest}")
            return commit(dest, (bar[0], occupant) if bar else None)

        # 用完觀察時間且最後兩幀仍維持原狀，才認定該格沒有移動。
        if unchanged >= 2:
            if saw_drop:
                print(f"[上棋覆核] 原格={slot} 曾見新落點後消失，不補拖")
                return None
            if name and retry_drag and inspect_slot and current:
                if any(abs(x-tx) < 85 and abs(y+48-ty) < 55 for x, y in original):
                    return None
                observed = inspect_slot(source[0], source[1]+48, verify_only=True)
                if not observed:
                    print(f"[上棋覆核] 原格={slot} 原棋身分未確認，不補拖")
                    return None
                if observed != name:
                    # 關閉面板後已重認原格。末幀失效時不能保留衝突的舊身分或寫入新身分。
                    self.remember_unit(source, None)
                    print(f"[上棋覆核] 原格={slot} 記憶={name} 重讀={observed}，清除舊身分，不補拖")
                final = current()
                if final is None:
                    print(f"[上棋覆核] 原格={slot} 末幀回合或商店未確認，不補拖")
                    return None
                latest, _, bar = observe_drop(final)
                if latest != "unchanged" or not self.same_tile(source, [bar]):
                    print(f"[上棋覆核] 原格={slot} 末幀位置變動 狀態={latest} 血條={bar}，不補拖")
                    return None
                if observed != name:
                    # 原格已有不同棋子，更新觀察供下一次決策，禁止沿用舊指令。
                    replace_source((bar[0], observed))
                    print(f"[上棋覆核] 原格={slot} 棋名已變，已更新辨識，不補拖")
                    return None
                if not has_space(final):
                    print(f"[上棋覆核] 原格={slot} 末幀未確認空位，不補拖")
                    return None
                retry_frames = retry_drag(bar)
                if retry_frames is None:
                    return None
                # 不傳入第二個補拖回呼，重新驗證時仍使用原計畫與原始血條。
                return self.verify_bench_frames(plan, before, retry_frames, inspect_slot=inspect_slot,
                                                current=current)
            self.bench_failed_slots.add(slot)
            return False
        print(f"[上棋覆核] 原格={slot} 目標={(tx, ty)} 連續畫面不足或棋盤與候補不符 "
              f"原場上={count} 原候補格={sorted(slots)} 末幀場上與候補格={last_seen} 曾見落點={saw_drop}")
        return None

    def verify_position_frames(self, plan, before, frames, *, inspect_slot=None, current=None, retry_drag=None):
        """核對原格與指定落點。只有確定原棋未移動時才允許校正一次抓取點。"""
        _, (sx, sy), (tx, ty), _ = plan
        original, bench = roster(before)
        source = self.same_tile((sx, sy - 48), original)
        if source is None or not bench or self.collapsed(bench):
            print(f"[站位覆核] 原格或候補未確認 起點={(sx, sy)} 候補={len(bench)}")
            return None
        others = [p for p in original if p != source]

        def near_target(pos):
            return abs(pos[0] - tx) < 70 and abs(pos[1] + 48 - ty) < 55

        trace = []

        def locate(frame):
            if frame is None:
                return "unknown", None
            board, reserve = roster(frame)
            trace.append((len(board), len(reserve), self.same_tile(source, board),
                          [p for p in board if near_target(p)]))
            if not reserve or self.collapsed(reserve) or len(board) not in (len(original), len(original)-1):
                return "unknown", None
            # 其餘血條須逐一對回原格。只允許旁邊棋子的血條垂直偏移，落點範圍不放寬。
            matched = set()
            shifted = False
            missing = 0
            for x, y in others:
                hits = [p for p in board if abs(p[0]-x) < 30 and abs(p[1]-y) < 45]
                if not hits:
                    missing += 1
                    continue
                if len(hits) != 1 or hits[0] in matched:
                    return "unknown", None
                matched.add(hits[0])
                shifted |= abs(hits[0][1]-y) >= 32
            candidates = [p for p in board if p not in matched]
            if len(candidates) != 1:
                return "unknown", None
            pos = candidates[0]
            if self.same_tile(source, [pos]):
                if missing or shifted or any(near_target(p) for p in board):
                    return "unknown", None
                return "unchanged", pos
            if not near_target(pos) or self.same_tile(source, board):
                return "unknown", None
            # 旁邊一條血條暫失只用來追蹤落點，認名且其餘棋子全部恢復後才可提交。
            if missing:
                return "partial", pos
            return ("check_name" if shifted else "placed"), pos

        for attempt in range(2):
            previous = None
            stable = False
            saw_target = False
            for frame in frames:
                if frame is None:
                    print(f"[站位覆核] 第{attempt+1}次 觀察中斷")
                    return None
                state, pos = locate(frame)
                saw_target |= state in ("placed", "check_name", "partial")
                stable = bool(pos and previous and (state == "unchanged") == (previous[0] == "unchanged")
                              and self.same_tile(previous[1], [pos]))
                if stable and state == previous[0] == "placed":
                    # 原始連拍沒有驗證回合。記憶跟著棋子移動前，再看一次有核對 HUD 的落點。
                    if current is not None:
                        checked = current()
                        if checked is None:
                            print("[站位覆核] 回合、商店或控制未確認")
                            return None
                        latest, bar = locate(checked)
                        if latest != "placed" or not self.same_tile(pos, [bar]):
                            print(f"[站位覆核] 末幀位置變動 {pos} → {latest} {bar}")
                            return None
                        pos = bar
                    self._move_position_cache(original, source, pos)
                    return True
                previous = (state, pos) if pos else None

            if not stable:
                print(f"[站位覆核] 第{attempt+1}次 位置不連續 原格={source} 落點={(tx, ty)} 曾見落點={saw_target} "
                      f"逐幀(場上數,候補數,原格,目標區)={trace}")
                return None
            unchanged = state == "unchanged"
            if unchanged and saw_target:
                print("[站位覆核] 曾見落點後又見原格，不補拖")
                return None
            if unchanged and (attempt or not retry_drag):
                return False
            if not inspect_slot or not current:
                return None
            name = self.roles.get(self.same_tile(source, self.roles))
            if not name or inspect_slot(pos[0], pos[1]+48, field=True, verify_only=True) != name:
                print(f"[站位覆核] {state} 棋名未確認 位置={pos}")
                return None
            # 右欄關閉後重認原棋與空格，避免在辨識期間已移動或換回合。
            latest, bar = locate(current())
            if not bar or not self.same_tile(pos, [bar]):
                print(f"[站位覆核] 關閉詳情後位置未確認 {state} → {latest}")
                return None
            if not unchanged and latest in ("placed", "check_name"):
                self._move_position_cache(original, source, bar)
                return True
            if latest != "unchanged" or not unchanged:
                return None
            frames = retry_drag(bar)
            if frames is None:
                return None

    def _move_position_cache(self, original, source, dest):
        """只在移動確認後，讓棋名、持裝及待合裝紀錄跟著原棋子移動。"""
        def moved(p):
            return self.same_tile(p, original) == source

        names = set()
        for p in [p for p in self.roles if moved(p)]:
            names.add(self.roles.pop(p))
        if len(names) == 1 and all(names):
            self.roles[dest] = names.pop()
        old = self.memory.key(source, True)
        if old is not None:
            self.memory.put(dest, True, self.memory.field.pop(old))
        self.itemized = {dest if moved(p) else p for p in self.itemized}
        self.equipment_slots = {dest if moved(p) else p: used for p, used in self.equipment_slots.items()}
        if self.pending_pair:
            need, pos, result = self.pending_pair
            if moved(pos):
                self.pending_pair = (need, dest, result)

    def review_swap_slots(self, frame, stage, inspect_slot, current, used, budget):
        """Read current occupants once after a lost exchange. No replay or retrospective credit."""
        if not self.swap_review or budget <= 0:
            return False
        old_stage, tile, slot = self.swap_review
        self.swap_review = None
        board, bench = roster(frame)
        target = self.same_tile(tile, board)
        reserve = [p for p in bench if bench_slot(p[0]) == slot]
        if not target or len(reserve) != 1 or self.collapsed(bench):
            return False
        if old_stage == stage:
            self.swap_failed.add((slot, round(tile[0]/40), round(tile[1]/40)))
        reads = []
        for field, pos in ((True, target), (False, reserve[0])):
            if len(reads) >= budget:
                break
            if (field and pos in self.roles) or (not field and pos[0] in self.known):
                continue
            used.append("FIELD_INFO" if field else "INSPECT")
            name = inspect_slot(pos[0], pos[1]+48, field=field, verify_only=True)
            reads.append((field, name, getattr(self, "panel_star", None)))
            self.panel_star = None
        if not reads:
            return False
        latest = current()
        if latest is None:
            return True
        field_bars, bench_bars = roster(latest)
        now = self.same_tile(target, field_bars)
        matches = [p for p in bench_bars if bench_slot(p[0]) == slot]
        if (not now or len(matches) != 1 or self.collapsed(bench_bars)
                or not self.same_tile(reserve[0], matches) or len(board) != len(field_bars)
                or len(bench) != len(bench_bars)):
            return True
        for field, name, star in reads:
            pos = now if field else matches[0]
            if name:
                self.panel_star = star
                self.remember_panel(pos, name, field=field)
            print(f"[交換補認] {old_stage}→{stage} 場上={field} 位置={pos} 現在棋名={name} 不回填上次結果")
        return True

    def confirm_swap_pair(self, plan, before, inspect_slot, current):
        """只確認指定配對。兩次規劃可能使用同一筆舊棋名，必須另讀兩格詳情。"""
        board_pos, bench_x, bench_name, board_name = plan[3]
        slot = bench_slot(bench_x)

        def locate(frame):
            if frame is None:
                return None
            board, bench = roster(frame)
            field = self.same_tile(board_pos, board)
            reserve = [p for p in bench if bench_slot(p[0]) == slot]
            if field and len(reserve) == 1 and not self.collapsed(bench):
                return field, reserve[0]

        pair = locate(before)
        if not pair or not bench_name or not board_name or bench_name == board_name:
            return None, "原配對不明"
        (fx, fy), (bx, by) = pair
        reserve = inspect_slot(bx, by + 48, verify_only=True)
        if not reserve:
            # No second panel can authorize this swap. Leave the field
            # identity untouched and request a fresh review of the missing slot.
            self.remember_unit(pair[1], None)
            self.swap_review = (self.observed_stage, pair[0], slot)
            self.swap_failed.add((slot,round(board_pos[0]/40),round(board_pos[1]/40)))
            return None, "棋名不符或未讀到 候補=None 場上未開啟"
        field = inspect_slot(fx, fy + 48, field=True, verify_only=True)
        final = current()
        if final is None:
            return None, "回合、商店或控制未確認"
        latest = locate(final)
        if not latest:
            # One missing bar just after closing a panel is not a new target.
            # Confirm the same pair twice before accepting a recovered reading.
            recovered = locate(current())
            if recovered and all(self.same_tile(a, [b]) for a, b in zip(pair, recovered)):
                final = current()
                latest = locate(final)
                if not latest or not all(self.same_tile(a, [b]) for a, b in zip(recovered, latest)):
                    return None, "關閉詳情後兩格未穩定"
        if not latest or not all(self.same_tile(a, [b]) for a, b in zip(pair, latest)):
            return None, "兩格位置已變或遮擋"
        self.remember_unit(latest[1], reserve)
        self.remember_unit(latest[0], field, field=True)
        if (reserve, field) != (bench_name, board_name):
            # 只校正看見的身分，絕不把新棋名代入這筆交換指令。
            if not reserve or not field:
                # A failed preflight also needs a fresh identity. Otherwise
                # the unknown tile can hide a deployed duplicate indefinitely.
                self.swap_review=(self.observed_stage,latest[0],slot)
                self.swap_failed.add((slot,round(board_pos[0]/40),round(board_pos[1]/40)))
            return None, f"棋名不符或未讀到 候補={reserve} 場上={field}"
        if self.missing_gear_evidence(latest[0], field):
            return None, "原格持裝證據中斷"
        if (visible_item_border(final,latest[0]) and
                not self.memory.lookup(latest[0],True,field).slots):
            self.visible_items.add(latest[0])
            return None,"持裝圖示仍在，不能當作空裝過渡棋"
        return latest, "通過"

    def verify_swap_frames(self, plan, frames, inspect_slot, current, *, retry_drag=None, before=None,
                           recheck_missing=False):
        """核對原交換格。血條只用來定位，交換結果以詳情面板的棋名為準。"""
        board_pos, bench_x, bench_name, board_name = plan[3]
        slot = bench_slot(bench_x)
        tile = (round(board_pos[0] / 40), round(board_pos[1] / 40))
        original = roster(before)[0] if before is not None else []
        anchor = self.same_tile(board_pos, original)
        others = [p for p in original if p != anchor]

        def locate(frame, counts=None):
            if frame is None:
                return None
            board, bench = roster(frame)
            # 換人後身高、持裝或星級會改變血條高度。只放寬交換格的垂直範圍。
            targets = [p for p in board if abs(p[0]-board_pos[0]) < 30 and abs(p[1]-board_pos[1]) < 45]
            matches = [p for p in bench if bench_slot(p[0]) == slot]
            if counts is not None:
                counts[:] = len(board), len(bench), len(matches)
            # 血條移得更遠或上下兩排重疊時，先逐一排除其他原棋，後續還須雙向認名。
            if anchor and (len(targets) != 1 or self.same_tile(targets[0], others)):
                if len(board) != len(original):
                    return None
                kept = {self.same_tile(p, board) for p in others}
                if None in kept or len(kept) != len(others):
                    return None
                targets = [p for p in board if p not in kept and abs(p[0]-anchor[0]) < 30
                           and abs(p[1]-anchor[1]) < 60]
            if len(targets) == len(matches) == 1 and not self.collapsed(bench):
                return targets[0], matches[0]

        def same_pair(a, b):
            return a and b and all(self.same_tile(old, [new]) for old, new in zip(a, b))

        def stable_pair(samples):
            previous = None
            seen = located = gaps = 0
            counts = []
            for frame in samples:
                if frame is None:
                    print(f"[交換覆核] 觀察中斷 取樣={seen} 可定位={located}")
                    return None
                pair = locate(frame, counts)
                seen += 1
                if pair is None:
                    gaps += 1
                    if gaps >= 3:
                        previous = None
                    continue
                located += 1
                gaps = 0
                if same_pair(previous, pair):
                    return pair
                previous = pair
            print(f"[交換覆核] 無連續穩定配對 取樣={seen} 可定位={located} 最後一幀場上/候補/原格={counts}")

        # 先清除兩格的舊座標，避免血條漂移留下重複棋名，或未確認時沿用舊身分。
        benched = self.memory.lookup((bench_x, None), False, bench_name)
        deployed = self.memory.lookup(board_pos, True, board_name)
        old_slots = self.equipment_slots.pop(self.same_tile(board_pos, self.equipment_slots), None)
        self.remember_unit((bench_x, None), None)
        self.remember_unit(board_pos, None, field=True)

        if not bench_name or not board_name or bench_name == board_name:
            return None
        for attempt in range(2):
            frames = iter(frames)
            pair = stable_pair(frames)
            if not pair:
                print(f"[交換覆核] 第{attempt+1}次 原格={slot} 目標={board_pos} 兩格未連續定位或觀察中斷")
                return None
            (fx, fy), (bx, by) = pair
            bench_read = inspect_slot(bx, by + 48, verify_only=True)
            # One readable name cannot establish the identity of the other occupant.
            shifted = not self.same_tile(board_pos, [(fx, fy)])
            field_read = inspect_slot(fx, fy + 48, field=True, verify_only=True)
            # One missing label after an otherwise consistent exchange. Only
            # reopen that panel, between two checked frames, never drag again.
            if recheck_missing and ((bench_read == board_name and not field_read)
                                    or (field_read == bench_name and not bench_read)):
                fresh = locate(current())
                if not same_pair(pair, fresh):
                    return None
                if not field_read:
                    x, y = fresh[0]
                    field_read = inspect_slot(x, y + 48, field=True, verify_only=True)
                else:
                    x, y = fresh[1]
                    bench_read = inspect_slot(x, y + 48, verify_only=True)
                print(f"[交換覆核] 缺名補讀 候補={bench_read} 場上={field_read}")
            if not (bench_read and field_read):
                print(f"[交換覆核] 第{attempt+1}次 身分不足 候補={bench_read} 場上={field_read} 偏移={shifted}")
                return None
            latest_frame = current()
            latest = locate(latest_frame)
            if latest_frame is not None and not latest:
                # 詳情面板剛關閉時可能遮住血條，只沿用尚未取樣的幀補讀。
                recovered = stable_pair(frames)
                if same_pair(pair, recovered):
                    # Raw samples alone cannot prove the stage is still current.
                    latest = locate(current())
                    if not same_pair(recovered, latest):
                        return None
            if not same_pair(pair, latest):
                print(f"[交換覆核] 第{attempt+1}次 詳情關閉後位置未確認 {pair} → {latest}")
                return None

            pos, reserve = latest
            if (bench_read, field_read) == (board_name, bench_name):
                self._restore_unit(pos, True, benched)
                self._restore_unit(reserve, False, deployed)
                return True
            if (bench_read, field_read) != (bench_name, board_name):
                print(f"[交換覆核] 第{attempt+1}次 配對不符 候補={bench_read} 場上={field_read}")
                return None
            if attempt == 0 and retry_drag and bench_read == bench_name and field_read == board_name:
                frames = retry_drag(latest[1], pos)
                if frames is None:
                    return None
                # False means no second input was attempted. Both original
                # identities and locations are still known from the first try.
                if frames is not False:
                    continue
            self.swap_failed.add((slot, *tile))
            self.unchanged_swaps[((slot,*tile),bench_name,board_name)] = self.observed_stage
            self._restore_unit(pos, True, deployed)
            self._restore_unit(reserve, False, benched)
            if old_slots is not None:
                self.equipment_slots[pos] = old_slots
            return False

    def verify(self, plan, frame):
        if plan[0] == "EQUIP":
            return bool(self.verify_equip_frames(plan, (frame,), confirmations=1))
        # 單幀無法判斷棋子是否已從原格移到指定格。
        return None
