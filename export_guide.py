"""輸出 S19 對局推論所需欄位。完整訓練資料保留在本機。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def keep(row, *keys):
    return {k: row[k] for k in keys if k in row}


def export(data, meta):
    allowed = {c["name"] for c in meta["comps"]}
    output = {"version":meta["meta_version"], "source":meta["source"], "comps":[]}
    output["gamedata"] = {k: data["gamedata"][k] for k in
                          ("champions","traits","items","components","extraItems")}
    for c in data["comps"]:
        if c["name"] not in allowed:
            continue
        entry = keep(c,"id","name")
        entry["boards"] = {tag:{"units":[keep(u,"key","pos") for u in board["units"]]}
                           for tag,board in (c.get("boards") or {}).items()
                           if board and board.get("units") and tag.startswith("lv")}
        entry["itemModel"] = [dict(keep(m,"key","bis","role"),
                                   builds=[keep(b,"items") for b in (m.get("builds") or [])[:3]])
                              for m in c.get("itemModel") or []]
        entry["augPicks"] = {"rows":[keep(a,"name","score","stage") for a in
                                    (c.get("augPicks") or {}).get("rows",[])]}
        output["comps"].append(entry)
    ids = {c["id"] for c in output["comps"]}
    output["artifacts19"] = {"rows":[{"key":a["key"], "uses":[keep(u,"c","h") for u in
                                      a.get("uses",[]) if u["c"] in ids]}
                                     for a in data.get("artifacts19",{}).get("rows",[])]}
    if {c["name"] for c in output["comps"]} != allowed:
        raise ValueError("攻略與原始快照不一致")
    return output


if __name__=="__main__":
    def read(name):
        return json.loads((ROOT/name).read_text(encoding="utf8"))
    result=export(read("choko_s19_source.json"),read("choko_meta.json"))
    out=ROOT/"models"/"guide.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8")
    print(len(result["comps"]),out)
