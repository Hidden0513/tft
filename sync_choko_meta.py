"""從巧克力 S19 的公開資料更新分組攻略檔。"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
SOURCE_URL = "https://www.chokomkp.com/data/s19/site-data.json"
TIER_ORDER = {"S": 0, "A": 1, "B": 2, "C": 3}


def _atomic_write_text(path: Path, content: str):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def convert(data):
    if data.get("schema") != "choko-lab/site@1" or data["patch"]["set"] != 19:
        raise ValueError("來源不是已確認的 S19 資料格式")
    update = data["times"]["dataUpdatedAt"]
    current = re.search(r"正式服\s*(19\.\d+)", data["times"]["dataStatus"])
    if current is None:
        raise ValueError("找不到目前正式服資料版本")
    patch = current.group(1)
    champions = {
        champ["key"]: champ["zh"]
        for champ in data["gamedata"]["champions"]
        if champ.get("nameStatus") == "verified" and champ.get("zh")
    }
    comps = []
    skipped = Counter()
    for comp in data["comps"]:
        if comp["status"] != "ready" or comp["tier"] not in ("S", "A", "B", "C") or comp.get("hidden"):
            skipped["未公開評級"] += 1
            continue
        if comp.get("conditional") or comp.get("required"):
            skipped["有先決條件"] += 1
            continue
        if comp.get("statsMeta", {}).get("version") != patch:
            skipped["統計版本不符"] += 1
            continue
        core = list(dict.fromkeys(champions[key] for key in comp["core"] if key in champions))
        if len(core) != len(set(comp["core"])) or not core:
            raise ValueError(f"陣容核心英雄缺少已驗證中文名：{comp['id']}")
        boards = {
            key: board for key, board in comp["boards"].items()
            if isinstance(board, dict) and board.get("status") == "ok" and board.get("units")
            and re.fullmatch(r"lv\d+", key)
        }
        if not boards:
            skipped["無可用棋盤"] += 1
            continue
        target = comp.get("rerollLevel") or 8
        board_key = min(boards, key=lambda key: (abs(int(key[2:]) - int(target)), -int(key[2:])))
        source_keys = [unit["key"] for unit in boards[board_key]["units"] if "key" in unit]
        source_keys.extend(
            key
            for alternative in (comp.get("flex") or {}).get(board_key, [])
            for key in alternative.get("in", [])
        )
        flex = list(dict.fromkeys(champions[key] for key in source_keys if key in champions and champions[key] not in core))
        comps.append(dict(name=comp["name"], tier=comp["tier"], core=core[:12], flex=flex[:max(0, 12 - len(core))]))
    if not comps:
        raise ValueError("沒有符合條件的已評級陣容，停止寫入")
    comps.sort(key=lambda comp: TIER_ORDER.get(comp["tier"], 9))
    digest = hashlib.sha256(json.dumps(comps, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "meta_version": f"choko-s19-{patch}-{update}-{digest}",
        "source": SOURCE_URL,
        "source_updated_at": update,
        "comps": comps,
    }, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, help="使用既有來源快照，省略時下載最新版")
    parser.add_argument("--source-output", type=Path, default=BASE_DIR / "choko_s19_source.json",
                        help="下載最新資料時同步更新完整攻略來源檔")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "choko_meta.json")
    args = parser.parse_args()
    raw_source = None
    if args.source_json:
        data = json.loads(args.source_json.read_bytes())
    else:
        response = requests.get(SOURCE_URL, timeout=30)
        response.raise_for_status()
        raw_source = response.text
        data = response.json()
    output, skipped = convert(data)
    if raw_source is not None and args.source_output:
        _atomic_write_text(args.source_output, raw_source)
    _atomic_write_text(args.output, json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"版本：{output['meta_version']}｜陣容：{len(output['comps'])}")
    print(f"略過：{dict(skipped)}｜輸出：{args.output}")


if __name__ == "__main__":
    main()
