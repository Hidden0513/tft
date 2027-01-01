"""衍生晶球候選區域，使用獨立小型分類器，不覆蓋原本 YOLO 權重。"""
from pathlib import Path
import tft_runtime
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def coins(frame):
    """只找場內旋轉金幣的亮黃核心，排除 HUD、邊緣利息和火盆。"""
    small = cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
    roi = small[90:506,290:992]
    b,g,r = cv2.split(roi)
    gate = ((g>=196)&(r>=232)&(b<115)&((r.astype(np.int16)-b.astype(np.int16))>=132)).astype(np.uint8)
    hits = []
    count,labels,stats,centers = cv2.connectedComponentsWithStats(gate)
    for idx in range(1,count):
        x,y,w,h,n = stats[idx]
        if not (6<=w<=48 and 15<=h<=52 and .18<=w/h<=1.55 and 60<=n<=1500):
            continue
        patch = labels[y:y+h,x:x+w]==idx
        bright = np.count_nonzero(patch & (g[y:y+h,x:x+w]>=228) & (r[y:y+h,x:x+w]>=242))
        if bright<24 or bright/n<.16:
            continue
        a,c = centers[idx]
        hits.append(((float(a)+290)/1280,(float(c)+90)/720,float(bright/n)))
    return hits


def features(images):
    x = np.stack([cv2.resize(im, (12, 12), interpolation=cv2.INTER_AREA) for im in images])
    x = x.astype(np.float32).reshape(len(images), -1)
    x -= x.mean(1, keepdims=True)
    return x / np.maximum(x.std(1, keepdims=True), 24)


def train():
    import torch
    torch.manual_seed(24)
    data = np.load(ROOT / "orb_examples.npz")
    pos, neg = data["pos"], data["neg"]
    # 第二顆被敵方裝備遮住，保留作為未見過的測試例。
    refs = pos[[0, 2, 3]]
    def variants(images):
        return [cv2.warpAffine(im, cv2.getRotationMatrix2D((38, 38), angle, scale),
                               (76, 76), borderMode=cv2.BORDER_REFLECT)
                for im in images for angle in (-16, 0, 16) for scale in (.88, 1., 1.12)]
    good = variants(refs)
    bad = list(neg[:-32]) + [np.roll(im, d, axis=ax) for im in good
                              for d in (-24, 24) for ax in (0, 1)]
    device = tft_runtime.resolve_device("cuda")
    x = torch.as_tensor(features(good + bad), device=device)
    y = torch.zeros(len(x), device=device)
    y[:len(good)] = 1
    head = torch.nn.Linear(x.shape[1], 1, device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.007)
    for _ in range(80):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            head(x).flatten(), y, pos_weight=torch.tensor([len(bad)/len(good)], device=device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = head(torch.as_tensor(features([pos[1], *neg[-32:]]), device=device)).sigmoid().cpu().numpy()
        print(device, "held-out occluded", float(pred[0,0]), "false positives", int((pred[1:]>.85).sum()), "/32")
        np.savez(ROOT / "orb_model.npz", refs=refs, weight=head.weight.cpu().numpy()[0],
                 bias=head.bias.cpu().numpy()[0])


def crossing_scene(frame):
    """One immutable observation shared by the probes for a single route."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bars = cv2.inRange(hsv, (42,105,90), (85,255,255)) | cv2.inRange(hsv,(0,145,95),(7,255,255))
    bars = cv2.morphologyEx(bars,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
    units = [(u+a//2,v+48) for u,v,a,b,n in cv2.connectedComponentsWithStats(bars)[2][1:]
             if 30<=a<=70 and 3<=b<=8 and n>.75*a*b]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray, units


def crossing(frame, ball, *, accept=None, scene=None):
    """從兩側空地穿越被擋住的球，避開血條下方的單位與棋盤邊緣。"""
    h,w = frame.shape[:2]
    x,y = round(ball[0]*w), round(ball[1]*h)
    gray, units = scene if scene is not None else crossing_scene(frame)
    routes = []
    pairs = [((x-dx,y-dy),(x+dx,y+dy)) for dx,dy in
             ((90,0),(83,32),(83,-32),(64,64),(64,-64),(0,84),(36,80),(36,-80))]
    if accept is not None and 142 < y <= 148:
        # All diagonals leave the board here. Shift just the obstructed end.
        pairs.extend(((x-left,y),(x+right,y)) for left,right in
                     ((90,120),(120,90),(90,180),(180,90)))
    if accept is not None and 1311 <= x <= 1371 and 270 <= y <= 580:
        # The right-side stand can cover the far end of a vertical crossing.
        # Shorten only the obstructed leg, preserving the through path.
        pairs.extend([((x,y-46),(x,y+84)),((x,y-84),(x,y+46))])
    if y > .59*h and accept is not None:
        # 備戰席旁一端可能連著兩條血條。另一端不動，只往外找空地。
        pairs.extend(((x-left,y),(x+right,y)) for left,right in ((72,200),(200,72)))
        # At a lower corner the short side of a diagonal can fit even
        # though neither a full-radius diagonal nor a horizontal line fits.
        if x < .30*w or x > .70*w:
            side = 1 if x < w/2 else -1
            for dx,dy in ((24,40),(26,36),(36,28),(44,16)):
                pairs.append(((x-side*dx,y+dy),(x+side*dx*3,y-dy*3)))
    for pair in pairs:
        if not all(.25*w<u<.75*w and .135*h<v<.67*h for u,v in pair):
            continue
        if any(abs(u-a)<48 and abs(v-b)<62 for u,v in pair for a,b in units):
            continue
        noise = max(gray[v-14:v+14,u-14:u+14].std() for u,v in pair)
        if noise < 36:
            corner = pair[0][1]+pair[1][1] != 2*y
            routes.append((noise + (80 if corner else 40 if pair[1][0]-pair[0][0] > 200 else 0),pair))
    # An otherwise quiet endpoint can still be occupied in the preceding frame.
    # Try the remaining orientations before giving up on this centre.
    return next((pair for _, pair in sorted(routes) if accept is None or accept(pair)), ())


class WhiteGlyphs:
    """Score the question mark inside the translucent white orb, excluding its glow."""
    def __init__(self, ref):
        self.templates = []
        # The translucent question mark tilts as it rotates. Keep the
        # original score gates and add the observed pose at its native scale.
        for size, angle in ((32,0),(36,0),(40,0),(36,-20),(36,20)):
            image = cv2.resize(ref,(size,size),interpolation=cv2.INTER_AREA)
            if angle:
                matrix = cv2.getRotationMatrix2D(((size-1)/2,)*2,angle,1.)
                image = cv2.warpAffine(image, matrix, (size,size))
            y,x = np.indices((size,size)) + .5 - size/2
            mask = x*x+y*y < (.32*size)**2
            inset = size//4
            glyph = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            self.templates.append((glyph[inset:-inset,inset:-inset], image[mask], mask))

    def find(self, frame):
        half = cv2.resize(frame,(960,528),interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(half[40:360,200:760],cv2.COLOR_BGR2GRAY)
        for glyph, ref, mask in self.templates:
            corr = cv2.matchTemplate(gray,glyph,cv2.TM_CCOEFF_NORMED)
            if cv2.minMaxLoc(corr)[1] < .64:
                continue
            candidates = (corr >= .64) & (corr == cv2.dilate(corr,np.ones((9,9),np.uint8)))
            r = len(mask)//2
            for y,x in zip(*np.where(candidates)):
                cx,cy = int(x)+200+len(glyph)//2,int(y)+40+len(glyph)//2
                if not (218 <= cx <= 742 and 56 <= cy <= 342):
                    continue
                patch = half[cy-r:cy+r,cx-r:cx+r][mask]
                if np.mean(patch.max(1)-patch.min(1)) > 46:
                    continue
                score = float(cv2.matchTemplate(patch,ref,cv2.TM_CCOEFF_NORMED)[0,0])
                if score >= .75:
                    yield cx/960,cy/528,score,r*4


def augment_strip(frame):
    """Find the dark augment icons on the home board, in canonical pixels."""
    if frame.shape[:2] != (1057, 1920):
        return
    band = frame[223:259, 452:570]
    dark = np.max(band, axis=2) < 64
    for count in (3, 2, 1):
        half = 19 * count
        if (.46 < dark[:,59-half:59+half].mean() < .95 and
                np.mean(band[:,59-half:59+half].max(2)>165) > .025 and
                min(dark[:,59-half:63-half].mean(), dark[:,55+half:59+half].mean()) > .64):
            return 511-half, 221, 511+half, 261


def augment_blue_orb(frame):
    """Require two opposing cyan arcs outside the icon row and a circular rim."""
    strip = augment_strip(frame)
    if not strip:
        return
    left, top, right, bottom = strip
    x0, y0 = left-34, top-39
    tile = frame[y0:bottom+39,x0:right+34]
    b,g,r = cv2.split(tile)
    blue = (b>185) & (g>86) & (r<130) & (b.astype(np.int16)-r>105)
    blue[top-y0:bottom-y0,left-x0:right-x0] = False
    # Keep the two largest cap fragments. Ignore isolated particles and champions.
    caps = []
    for start, end in ((top-y0-20,top-y0), (bottom-y0,bottom-y0+20)):
        part = blue[start:end].astype(np.uint8)
        if part.sum() < 65:
            return
        _, labels, stats, _ = cv2.connectedComponentsWithStats(part)
        idx = 1 + stats[1:,4].argmax()
        if stats[idx,4] < 65 or stats[idx,2] < 18:
            return
        caps.append(cv2.findNonZero((labels==idx).astype(np.uint8)) + np.int32([0,start]))
    pts = np.concatenate(caps)
    (cx,cy),radius = cv2.minEnclosingCircle(pts)
    # Trim stray pixels (e.g. the avatar's hair directly above the orb).
    ys = pts.reshape(-1,2)[:,1]
    lo, hi = np.percentile(ys, [2,98])
    if 30.5 < radius < 34 and 54 <= hi-lo <= 61:
        cy, radius = (lo+hi)/2, (hi-lo)/2+1.5
    if not (27 <= radius <= 34 and left-8 <= cx+x0 <= right+8 and abs(cy+y0-241) < 10):
        return
    yy,xx = np.ogrid[:blue.shape[0],:blue.shape[1]]
    rr = np.hypot(xx-cx,yy-cy)
    rim = (rr>radius-4) & (rr<radius)
    cyan = blue & (g>150) & (b>209)
    for side in (yy<top-y0, yy>=bottom-y0):
        arc = rim & side
        if arc.sum() < 45 or (cyan & arc).sum() < .22*arc.sum() or (blue & arc).sum() < .5*arc.sum():
            return
    visible = rim & ((yy < top-y0) | (yy >= bottom-y0))
    return round(cx+x0), round(cy+y0), float(blue[visible].mean())


class OrbDetector:
    def __init__(self):
        data = np.load(ROOT / "orb_model.npz")
        self.w, self.b = data["weight"], data["bias"]
        # The third reference is the white orb. Its translucent rim takes on
        # the arena colour and often fails the full-tile classifier.
        self.white = WhiteGlyphs(data["refs"][2])
        self.templates = [cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
                          for im in data["refs"] for size in (18, 20, 22)]
        # HSV value and saturation preserve the glyph across hue shifts.
        self.large_templates = [
            cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1:], (size, size), interpolation=cv2.INTER_AREA)
            for im in data["refs"] for size in (26, 31, 37, 44, 52)
        ]
        self.sizes = {}

    def visible_cap(self, patch, corr):
        """Only rescore an accepted blue orb with a green bar across its base."""
        n = len(patch)
        if n > 22 or not .55 <= corr < .62:
            return corr
        b,g,r = cv2.split(patch)
        cut = round(n*.6)
        bar = (g > 115) & (r < 100) & (b < 100)
        cyan = (b > 205) & (g > 155) & (r < 140)
        if bar[cut:].sum(axis=1).max() < n*.5 or cyan[:cut].mean() < .15:
            return corr
        cap = max(float(cv2.matchTemplate(patch[:cut], ref[:cut], cv2.TM_CCOEFF_NORMED)[0,0])
                  for ref in self.templates if len(ref) == n)
        return cap if cap >= .75 else corr

    def find(self, frame):
        self.sizes = {}
        small = cv2.resize(frame, (480, 264), interpolation=cv2.INTER_AREA)
        roi = small[19:180, 100:380]
        results = []
        for tpl in self.templates:
            m = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where((m > .39) & (m == cv2.dilate(m, np.ones((9, 9), np.uint8))))
            for x, y in zip(xs, ys):
                size = len(tpl)
                patch = roi[y:y+size, x:x+size]
                if m[y,x] <= .49:
                    # 被血條或裝備局部遮擋時，額外確認仍可見藍色晶球的亮色外緣。
                    b,g,r = cv2.split(patch)
                    if np.mean((b>205) & (g>155) & (r<140)) < .07:
                        continue
                results.append((float(m[y,x]), (100+x+size/2)/480, (19+y+size/2)/264, patch, False))
        # Allow the outer glow to extend outside the old crop, but keep the
        # centre inside the same play area as the smallest normal template.
        hsv = cv2.cvtColor(small[:197, 83:397], cv2.COLOR_BGR2HSV)
        value = np.ascontiguousarray(hsv[:, :, 2])
        for tpl in self.large_templates:
            size = len(tpl)
            m = cv2.matchTemplate(value, tpl[:, :, 1], cv2.TM_CCOEFF_NORMED)
            if cv2.minMaxLoc(m)[1] < .70:
                continue
            ys, xs = np.where((m >= .70) & (m == cv2.dilate(m, np.ones((9, 9), np.uint8))))
            for x, y in zip(xs, ys):
                cx, cy = x + 83 + size/2, y + size/2
                if not (109 <= cx <= 371 and 28 <= cy <= 171):
                    continue
                patch = small[y:y+size, x+83:x+83+size]
                if value[y:y+size, x:x+size].std() >= 24:
                    saturation = hsv[y:y+size, x:x+size, 1]
                    sat_match = cv2.matchTemplate(saturation, tpl[:, :, 0], cv2.TM_CCOEFF_NORMED)[0,0]
                    shape_match = m[y,x] >= .76 and sat_match >= .55
                    results.append((float(m[y,x]), cx/480, cy/264, patch, shape_match))
        scores = features([r[3] for r in results]) @ self.w + self.b if results else ()
        accepted_hits = list(self.white.find(frame))
        hidden = augment_blue_orb(frame)
        if hidden:
            x, y, rim_fraction = hidden
            accepted_hits.append((x/1920, y/1057, rim_fraction, 72))
        for i,score in enumerate(scores):
            corr, x, y, patch, shape_match = results[i]
            accepted = score > (4.5 if corr<=.49 else 1.73)
            if accepted or shape_match:
                if accepted and y > .59:
                    corr = self.visible_cap(patch, corr)
                accepted_hits.append((x,y,corr,len(patch)*4))
        keep = []
        for x,y,corr,size in sorted(accepted_hits,key=lambda hit: -hit[2]):
            if not any(abs(x-u)<.03 and abs(y-v)<.05 for u,v,_ in keep):
                point = float(x), float(y), corr
                keep.append(point)
                self.sizes[point] = size
        return keep


if __name__ == "__main__":
    train()
