"""Offline-only resource effects. A replay calls acquire() exactly on the pick;
an already-owned Context must never issue the acquisition reward again.
Items, units and speculative random choices are not converted to fake gold.
"""
from dataclasses import replace
from tft_combat_augments import BY_ID, resolve

GOLD = {
    "進階貸款":24,"進階貸款+":33,"鱗光四射+":4,"大禮包":2,"開局新手包":9,
    "打擊宣言":4,"認知超載":11,"組件任務":1,"打造夥伴":2,"暴擊符文+":14,
    "量身訂做":7,"鑄造朋友":5,"金色命運":3,"金色命運+":5,"黃金豪賭":2,
    "黃金豪賭+":3,"黃金豪賭++":6,"無盡旅程":10,"英雄禮包":6,"英雄禮包+":8,
    "英雄禮包++":14,"無限守護":5,"投資策略II":6,"投資策略":3,"鋼鐵素材":3,
    "加速開始":1,"弒君之道":1,"好運手套":4,"訂購奢侈品":5,"最大最小化":4,
    "一、二、五！":2,"潘朵拉的備戰區":1,"潘朵拉的道具II":1,"潘朵拉的道具II+":4,
    "潘朵拉的道具II++":7,"稜鏡命運":2,"稜鏡命運+":7,"接二連三":2,"版稅":2,
    "3/4拍":3,"4/4拍":4,
}


def acquire(env,title):
    from tft_augment_learning import GRANTS
    uid = resolve(title)
    if not uid:
        raise ValueError("unknown or ambiguous card")
    ctx = env.cat.combat_context
    if uid in ctx.cards:
        return False
    env.cat.combat_v2 = True
    env.cat.combat_context = replace(ctx,cards=(*ctx.cards,uid))
    name = "".join(BY_ID[uid]["name"].split())
    give_rewards(env,uid,name)
    grant = GRANTS.get(name,{})
    env.gold += grant.get("gold",GOLD.get(name,0))
    env.xp += grant.get("xp",0)
    env.free_rolls += grant.get("rolls",0)
    env.hp += grant.get("hp",0)
    if name=="認知超載":
        env.xp += 1
        env.free_rolls += 1
    if name=="打擊宣言":
        env.streak = 4
    if name in ("3/4拍","4/4拍"):
        env.hp += int(name[0])
        env.free_rolls += int(name[0])
    if name=="蘑菇大禮包II":
        for _ in range(11):
            reward = env._gear_rng.randrange(3)
            env.free_rolls += int(reward==0)
            env.xp += 2*(reward==1)
            env.hp += 3*(reward==2)
    env._level_up()
    return True


def new_round(env,major,minor):
    ctx = env.cat.combat_context
    names = ctx.names
    cap = 0 if "私房錢" in names else 10 if "避險基金" in names else 5+2*("投資策略II" in names)
    interest = min(cap,env.gold//10) if major>=2 else 0
    if not names:
        return interest
    env.cat.combat_context = replace(ctx,interest=ctx.interest+interest)
    env.gold += 7*("天外橫財" in names)+2*("版稅" in names)
    if names.intersection(("投資+","投資++")):
        env.free_rolls += min(3,max(0,(env.gold-50)//10))
    env.free_rolls += 3*("貿易核心" in names)+bool(names.intersection(("交易之星","交易之星+")))
    if minor==1:
        env.gold += 7*bool(names.intersection(("貪財","貪財+")))
        if names.intersection(("紀元","紀元+")):
            env.free_rolls += 3
            env.xp += 8 if "紀元+" in names else 4
    if env.is_carousel and "討價還價" in names:
        env.gold += 8
        env.hp += 6
    env._level_up()
    return interest


def after_pvp(env,won):
    names = env.cat.combat_context.names
    if not names:
        return
    for title, (delay, item) in FOLLOWUP.items():
        if title in env.augment_picks and env.pvp-env.augment_picks[title]==delay:
            env.augment_inventory.append(item)
    if "耐心學習" in names:
        env.xp += 2 if won else 3
    if ("思緒清晰" in names and not env.bench) or ("思緒雜亂" in names and len(env.bench)==9):
        env.xp += 3
    if won and "掌握節拍" in names:
        env.free_rolls += 1
    if not won and "這次戰敗也在計算之中" in names:
        env.free_rolls += 1
        env.gold += 2
    if env.last_battle:
        env.gold += env.last_battle.gold[0]
    env._level_up()


# Unassigned rewards stay in inventory until an explicit equip. Never credit
# an arbitrary holder or convert an item choice into guaranteed combat power.
ITEM_GRANTS = {
    "虛空之門":("虛空之門",),
    "備用弓箭":("反曲弓",),"殺出血路":("暴風之劍",),"額外扣環":("巨人腰帶",),
    "淚光閃閃":("女神之淚",),"法師弟子":("女神之淚",),"坦克弟子":("巨人腰帶",),
    "射手弟子":("反曲弓",),"鬥士弟子":("格鬥手套",),
    "一個Buff，兩個Buff":("紅Buff","藍Buff","英雄複製器"),
    "神偷軍團":("竊賊手套",),"模控機械上鏈":("女神之淚",),"模控機械移植":("暴風之劍",),
    "誓言守護":("保衛者之誓",),"更致命之刃":("死神之刃",),"致死之帽":("死亡之帽",),
    "心之抗防":("堅定之心",),"單人磐核":("石像鬼磐核",),"濃縮咖啡":("反曲弓",),
    "靈魂救贖":("振奮盔甲",),"熾天使之杖":("大天使之杖",),"淚如泉湧":("女神之淚",),
    "腰帶多多":("巨人腰帶",)*4,"刀劍湧流":("暴風之劍",)*4,"魔杖湧流":("巨型魔棒",)*4,
    "蘭頓之兆":("蘭頓之兆",),"錫柯的號角":("錫柯的號角",),"力量聖杯":("力量聖杯",),
    "全副武裝慷慨大方":("海克斯科技槍刃",),"阿福快打":("鍋鏟",),"烹飪鍋":("平底鍋",),
    "黃金巨龍":("權貴之甲",),"建立團隊":("初級英雄複製器",),
}
FOLLOWUP = {
    "法師弟子":(3,"巨型魔棒"),"坦克弟子":(3,"負極斗篷"),"射手弟子":(3,"暴風之劍"),
    "鬥士弟子":(3,"鎖子甲"),"建立團隊":(5,"初級英雄複製器"),
    "神偷軍團II":(5,"竊賊手套"),"神偷軍團II+":(5,"竊賊手套"),"神偷軍團II++":(3,"竊賊手套"),
}


def give_rewards(env,uid,name):
    from tft_evaluator import UnitState,simulate_add_unit
    env.augment_picks[name]=env.pvp
    env.augment_inventory.extend(ITEM_GRANTS.get(name,()))
    if name.startswith("神偷軍團II"):
        env.augment_inventory.extend(("竊賊手套",)*2)
    note=BY_ID[uid]["note"]
    if "配套道具及英雄（" not in note:
        return
    item,*units=note.split("（")[-1].rstrip("）").split("、")
    env.augment_inventory.extend((note.split("、")[0],"巨人腰帶" if item=="腰帶" else item))
    for raw in units:
        champion=raw.removeprefix("二星").removeprefix("兩名")
        if champion=="睿娜妲":
            champion="睿娜妲．格萊斯克"
        for _ in range(2 if raw.startswith("兩名") else 1):
            unit=UnitState(champion,2 if raw.startswith("二星") else 1)
            result=simulate_add_unit(env.board,env.bench,unit) if env.cat.get(champion) else None
            if result:
                env.board,env.bench,_=result
            else:
                env.pending_units.append(unit)


def equip_reward(env,index,item):
    from tft_combat import ITEMS
    if item not in env.augment_inventory or not 0<=index<len(env.board):
        return False
    u=env.board[index]
    component=item in ("反曲弓","暴風之劍","巨人腰帶","女神之淚","巨型魔棒","負極斗篷","鎖子甲","格鬥手套")
    if u.items>=3 or (component and u.component) or (item=="竊賊手套" and u.items):
        return False
    if not component and item not in ITEMS and item not in ("力量聖杯","蘭頓之兆","錫柯的號角","權貴之甲","無盡之力","虛空之門"):
        return False
    new=replace(u,items=3 if item=="竊賊手套" else u.items+1,
                component=item if component else u.component,
                item_names=u.item_names if component else (*u.item_names,item),
                gear_source="augment")
    env.board=env.board[:index]+(new,)+env.board[index+1:]
    env.augment_inventory.remove(item)
    return True
