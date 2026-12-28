"""Offline local telemetry only. Never infer enemy identities or wins from unchanged HP."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median, mean
import json

ROOT = Path(__file__).resolve().parent
ROUND = re.compile(r"^\[對局\] (\d)-(\d) HP=(\d+)\b")


def losses(lines):
    """Two stable opening reads per round, no skipped PvP, settlement or upward HP correction."""
    last = (None, [])
    previous = None
    readings = []
    for line in lines:
        if "場結算" in line:
            previous, readings = None, []
            continue
        m = ROUND.search(line)
        if not m:
            continue
        major, minor, hp = map(int, m.groups())
        key = major, minor
        if key != previous:
            last = previous, readings
            previous, readings = key, []
        readings.append(hp)
        if len(readings) != 2 or readings[0] != hp or not 0 < hp <= 100:
            continue
        prev, old = last
        if not prev or prev[0] != major or major < 2 or len(old) < 2:
            continue
        if {1:2, 2:3, 3:5, 5:6, 6:7}.get(prev[1]) != minor:
            continue
        drop = old[0]-hp
        if (old[0] != old[1] or old[0] > 100 or not 0 < drop <= 30 or
                any(a < b for a,b in zip(old, old[1:])) or old[-1] < hp):
            continue
        yield major, drop


def hp_samples(root):
    train, test = defaultdict(list), defaultdict(list)
    seen = set()
    for path in sorted(root.glob("pc_tft_fly_v3_yolo.202612??-??????.log")):
        date = path.name.split('.')[1][:8]
        if not "20261224" <= date <= "20261228":
            continue
        raw = path.read_bytes()
        if raw in seen:
            continue
        seen.add(raw)
        sample = test if date >= "20261227" else train
        for stage, drop in losses(raw.decode("utf8",errors="ignore").splitlines()):
            sample[stage].append(drop)
    return train,test


def geometry(root):
    """Anchor row centres, with row numbers read from the local prep screenshots.

    Frame numbers tied to this capture set. Do not reuse for another dataset.
    """
    import cv2
    from tft_board import canonical,roster
    train, test = defaultdict(list), defaultdict(list)
    anchors = {22:[0,3],30:[1,3,3],44:[1,3,3],46:[1,3,3],
               59:[2,3,3],63:[2,3,3],65:[2,3,3],104:[1,2,3,3],108:[1,1,2,3,3],
               112:[1,1,2,3,3],113:[1,1,2,3,3],127:[1,1,2,3,3],
               128:[1,1,2,3,3],129:[1,1,2,3,3],130:[1,1,2,3,3]}
    for n, rows in anchors.items():
        files = list((root/"tft_yolo_dataset/raw_images").glob(f"tft_{n:04d}_*.jpg"))
        if len(files)!=1:
            continue
        board,bench = roster(canonical(cv2.imread(str(files[0]))))
        if not bench or len(board)!=len(rows):
            continue
        sample = train if n < 112 else test
        for (_,y),row in zip(board,rows):
            sample[row].append(y)
    return train,test


def summarize(train,test,baseline,minimum):
    output = {}
    for k,prior in baseline.items():
        xs,ys = train[k], test[k]
        estimate = round(median(xs)) if len(xs)>=minimum else prior
        def mae(center):
            return round(mean(abs(v-center) for v in ys),3) if ys else None
        output[k] = dict(fit=len(xs),holdout=len(ys),prior=prior,estimate=estimate,
                         prior_mae=mae(prior),mae=mae(estimate))
    return output


def report(root=ROOT):
    hp = summarize(*hp_samples(root),{2:6,3:9,4:12,5:14,6:16},30)
    rows = summarize(*geometry(root),{0:362,1:437,2:512,3:587},3)
    return dict(loss=hp,rows=rows)


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
