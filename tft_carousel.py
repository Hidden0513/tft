"""獨立版選秀。以轉盤上的棋子落點追蹤旋轉，拒絕一般商店畫面。"""
import math
import cv2
import numpy as np


def carousel_visible(frame):
    # 底部藍色切換棋盤按鈕，中心不是商店卡牌。
    h,w = frame.shape[:2]
    roi = frame[int(h*.863):int(h*.958), int(w*.424):int(w*.576)]
    if not roi.size:
        return False
    hue = cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hue, (86,100,40),(115,255,255))
    rh,rw = blue.shape
    middle = blue[int(.29*rh):int(.68*rh),int(.14*rw):int(.86*rw)]
    return middle.size and np.mean(middle>0)>.73 and np.mean(blue>0)>.37


def ring_units(result, size=512):
    units = []
    for b in result.boxes:
        score = float(b.conf[0])
        if result.names[int(b.cls[0])] != "carousel_unit" or score < .40:
            continue
        x1,y1,x2,y2 = [v/size for v in b.xyxy[0].tolist()]
        x,y = (x1+x2)/2,y2
        radius = math.hypot((x-.5)/.111,(y-.397)/.132)
        if .52 < radius < 1.46 and .034 < y2-y1 < .18 and .012 < x2-x1 < .11:
            units.append((x,y,score))
    return units


def angle(unit):
    return math.atan2((unit[1]-.397)/.132, (unit[0]-.5)/.111)


def tactician(frame):
    """用己方青綠血條判斷小小英雄是否已經離開下方出生區。"""
    frame = cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(frame[76:560,270:1010],cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(70,65,95),(86,230,255))
    bars = [(int(x)+270+28,int(y)+76+43) for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]
            if 8<=w<=71 and 6<=h<=11 and n>.78*w*h]
    if len(bars)==1:
        x,y = bars[0]
        return x/1280,y/720


def on_ring(player):
    # 出生點可能位於左右兩側，僅靠高度會在尚未放行時判成已出發。
    return player is not None and math.hypot((player[0]-.5)/.178,(player[1]-.397)/.223)<1


def contact(player,targets):
    return player is not None and any(math.hypot((player[0]-u[0])*1280,(player[1]-u[1])*720)<42
                                      for u in targets)


def delta(a,b):
    return math.remainder(a-b,2*math.pi)


def ring_motion(before, now, dt):
    if not before or not now or not .045<=dt<=.85:
        return
    pairs = []
    for u in now:
        a = angle(u)
        diff = min((delta(a,angle(p)) for p in before), key=abs)
        if abs(diff)<min(.48,.12+dt*1.3):
            pairs.append((u,a,diff))
    if not pairs:
        return
    if len(pairs)==1 and pairs[0][0][2]<.58:
        return
    omega = float(np.clip(np.median([p[2]/dt for p in pairs]),-.85,.85))
    return pairs, omega


def intercept(before, now, dt, heading=None, *, locked=False):
    """匹配短時間內相鄰的兩幀。優先靠近下方出生點，避免每幀更換目標。"""
    motion = ring_motion(before, now, dt)
    if not motion:
        return
    pairs, omega = motion
    desired = math.pi/2 if heading is None else heading
    if locked:
        # A nearby unmatched detection cannot vouch for a different moving unit.
        pairs = [p for p in pairs if abs(delta(p[1], desired)) < .24]
        if len(pairs) != 1:
            return
    u,a,_ = min(pairs,key=lambda p:abs(delta(p[1],desired))-.28*p[0][2])
    ahead = a+omega*.45
    x = u[0]+.111*(math.cos(ahead)-math.cos(a))
    y = u[1]+.132*(math.sin(ahead)-math.sin(a))
    if .33<x<.67 and .18<y<.61:
        return (x,y,u[2]), a+omega*.75


def should_stop_carousel(
    *,
    released: bool,
    zero_candidate_streak: int,
    ring_track_fail_sec: float,
    picked_or_transitioned: bool = False,
) -> tuple[bool, str]:
    """選秀已解鎖後之自動停手判定：避免拿到牌或轉場後仍持續右鍵亂走。"""
    if picked_or_transitioned:
        return True, "已拿牌或畫面轉場"
    if not released:
        return False, ""
    # YOLO can miss two consecutive ring frames while the CPU badge fallback
    # is still able to recover the moving unit. Give that fallback a few more
    # frames before declaring the draft unconfirmed.
    if zero_candidate_streak >= 4:
        return True, "候選連續4幀為0/0"
    if ring_track_fail_sec >= 2.5:
        return True, f"入圈追蹤連續失敗{ring_track_fail_sec:.1f}s"
    return False, ""
