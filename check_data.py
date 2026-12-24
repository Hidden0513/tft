import json
from pathlib import Path
from tft_strategy import clean

s = json.loads(Path("choko_s19_source.json").read_text("utf-8"))
m = json.loads(Path("choko_meta.json").read_text("utf-8"))
sc = {c["name"] for c in s.get("comps", [])}
print("=== 1. 陣容名稱對齊（MISS 代表裝備/站位/專屬海克斯全失效）===")
for c in m.get("comps", []):
    print(("OK  " if c["name"] in sc else "MISS"), repr(c["name"]))

champs = s.get("gamedata", {}).get("champions", [])
print("=== 2. 英雄資料欄位（確認羈絆欄位名稱）===")
if champs:
    print("欄位:", list(champs[0].keys()))
    print("範例:", {k: champs[0][k] for k in list(champs[0].keys())[:8]})

all_zh = {clean(c["zh"]) for c in champs}
print("=== 3. 關鍵字未對上清單 ===")
for c in m.get("comps", []):
    miss = [k for k in c.get("core", []) + c.get("flex", []) if clean(k) not in all_zh]
    if miss:
        print(c["name"], "未命中:", miss)

print("=== 4. 海克斯資料覆蓋 ===")
print("總陣容:", len(sc), "有海克斯資料:", sum(bool((c.get("augPicks") or {}).get("rows")) for c in s.get("comps", [])))
