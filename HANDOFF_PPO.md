# PPO 最新版交接

目前版本使用 24,576 個神經元，三層依序為 8,192、5,760、10,624。請從 [README 的權重安裝說明](README.md#ppo-24576-權重) 取得對應檔案。驗證資料與範圍見 [最新交接](HANDOFF.md)。下方保留舊版 8,192 的紀錄。

# HANDOFF — RTX 3070 PyTorch PPO（8192 神經元端到端自主決策大腦 + 9 小時實戰連戰報告）

更新：2026-12-25 11:20　工作區：`C:\Users\Admin\Downloads\tft\tft`　分支 `main`（基底 `6c8d317`，目前改動**尚未 commit / push**，`sre_gate.py verify` 94 項測試全數 **PASS**）

---

## 1. 本輪已完成目標
1. **擺脫死背攻略與格子位置**：將 8192 神經元大腦（`819 SENS -> 5734 KWinners(50%) -> 1639 DEC`）升級為**槽位共享感知 + 因子化指標決策頭（Slot-Equivariant Pointer Network）**，加入 25% 英雄 ID Dropout，並在訓練時 50% 場次完全隱藏靜態攻略表（`choko_meta.json`），讓神經網路直接看對子、直升 2★/3★、羈絆斷點邊際收益與利息區間選 136 原子動作（推論全程不經 `UnifiedEvaluator` / `StrategyWeights`）。
2. **離線 200 場同種子對照超越 CommanderFly**：去除舊版同回合無效買賣刷牌雜訊後，以多核心 BC + 3 輪漸進 DAgger + 80 輪 KL-PPO 自主強化學習訓練完成，標準與零攻略雙模式皆達成 200/200 吃雞且結算均血與適應度皆高於 `CommanderFly`。
3. **實戰橋接、線上自主學習與 3D UI 全面接通**：`tft_live_bridge.py`、`pc_tft_fly_v3_yolo.py`（預設 `--brain ppo`）與 `tft_flylock_ui.py`（1 對 1 讀取 8192 維 `PPOBrain.activity_ui()`）已接通，並實測連續穩定執行 **9 小時（16 場完賽、`.err.log` 0 bytes 零崩潰）**。

---

## 2. 新增 / 修改檔案清單（紅線檔案全程零修改）
- **紅線保護確認**：`tft_commander.py`、`tft_evaluator.py`、`tft_sim_trainer.py`、`commander_best.*`、`choko_*.json` 全程未修改。

| 檔案 | 狀態 | 內容摘要 |
|---|---|---|
| `tft_ppo_brain.py` | 新增/升級 | `PPOBrain`（嚴格維持 `819 + 5734 + 1639 = 8192` 神經元）：槽位共享編碼 + 指標動作頭 + 英雄 ID Dropout；`activity()` / `activity_ui()` 輸出 8192 維活化；`PPOOnlineLearner` 支援實戰完賽 Clipped PPO 微調與未完賽快照回滾。 |
| `tft_ppo_env.py` | 新增/升級 | `Shared.encode_obs()`（2708 維內在戰棋特徵，支援 `hide_guide=True` 零攻略自主模式）與防同回合買賣刷牌遮罩 `Shared.build_mask()`（離線與實戰 100% 共用）。 |
| `tft_ppo_train.py` | 新增/升級 | 多核心去雜訊 `AtomicTeacher` + 3 輪漸進 `DAgger` + 價值頭預訓練 + KL 退火自主 PPO 強化學習 + 標準／零攻略雙軌 200 場對照。 |
| `tft_live_bridge.py` | 修改 | `LiveCommanderBridge` 支援 `brain="ppo"|"commander"|"auto"`（預設 `ppo`，無權重自動退回 `commander`）與 `autonomous`；PPO 模式下 `choose_board_plan` 與 `decide_economy` 全程端到端推論，完賽自動線上微調並備份 `ppo_best.backup.pt`。 |
| `pc_tft_fly_v3_yolo.py` | 修改 | 新增 `--brain` 與 `--autonomous` 參數；雙幀確認完賽名次後呼叫 `live_bridge.on_match_end(end_rank)`，`F9` 退出自動 `abort_match()` 回滾；`push_flylock` 支援 8192 維神經訊號。 |
| `tft_flylock_ui.py` | 修改 | Three.js 3D 點雲直讀 8192 維 `PPOBrain.activity_ui()`（DEMO 待機模式亦自動載入 `ppo_best.pt` 展示真實推論）。 |
| `test_tft_ppo.py` | 新增/擴充 | 5 項單元測試（8192 神經元與 UI 讀出、零攻略遮罩、線上學習與快照回滾、`LiveCommanderBridge` 雙引擎決策）；全專案 **94 / 94 測試通過**。 |
| `.gitignore` | 修改 | 忽略 `ppo_*.pt`、`*.backup.pt`（約 60.7 MB，避免超過 `sre_gate` 50 MB 上限）。 |

### 本機權重檔狀態（皆被 `.gitignore` 忽略，請勿誤刪）
- `ppo_best.backup.pt`（`01:55:09`，60.7 MB）：**離線 200 場 100% 吃雞的純淨黃金權重備份**。
- `ppo_best.pt`（`11:13:44`，60.7 MB）：經徹夜 **16 場真實對戰線上更新後**的權重（`online_updates=16`）。

---

## 3. 成績紀錄（誠實對照）

### A. 離線模擬器同種子 200 場對照（種子 `700000..700199`）
| 大腦模式 | 平均名次 | 前四率 | 吃雞率 | 客觀適應度 | 結算均血 |
|---|---|---|---|---|---|
| **PPO 8192（零攻略純自主，無 `choko_meta`）** | **1.000** | **100.0%** | **100.0% (200/200)** | **15.96** | **97.6 HP** |
| **PPO 8192（標準模式）** | **1.000** | **100.0%** | **100.0% (200/200)** | **15.95** | **97.0 HP** |
| CommanderFly（`commander_best.npz`） | 1.000 | 100.0% | 100.0% | 15.84 | 92.0 HP |
| 預設權重（`StrategyWeights()`） | 3.900 | 57.0% | — | ~4.10 | — |
| 改版前從零 PPO 基線 | 7.400 | 0.0% | 0.0% | -6.50 | 0.0 HP |

### B. 徹夜 9 小時真實遊戲一般連戰（`pc_tft_fly_v3_yolo.20261225-021429.log`）
- **穩定度**：`02:14` ～ `11:16` 連續完賽 **16 場**（自動續排成功 15 次，`.err.log` **0 bytes** 零崩潰）。
- **名次分布**：`[3, 6, 7, 7, 6, 7, 2, 2, 6, 7, 6, 7, 7, 8, 6, 8]`（前 8 場含 **1 場第 3 名、連續 2 場第 2 名**；後 8 場滑落至 6～8 名，全 16 場平均 `5.94`）。
- **動作驗證成功率**：`F_LEVEL` 74/74（100%）、`SHOP_1..5` 買牌 122/128（95.3%）、棋盤與選秀共 752 次。

---

## 4. 下一個接手 AI 必看：徹夜實戰抓出的 3 個真瓶頸（衝擊高分段關鍵）

從 `pc_tft_fly_v3_yolo.20261225-021429.log` 與 `reports/sre_ticket.md` 已精確定位出為何第 9～16 場在 4 階段抱著 **120～148 金幣不花錢**而掉到後段名次：

1. **【P0 手腳 Bug】賣牌前重認座標 1 像素抖動導致滿席鎖死（共失敗 43 次）**
   - **現象**：日誌出現 43 次 `[賣出] <英雄> 本格身分無法重認，略過本格（PPO清倉/湊息）`，且 4 階段出現 `HP=14 金幣=148 候補=9/9 建議=WAIT`。
   - **根因**：PPO 大腦其實有正確下達 `SELL` 清出備戰席空位！但 `pc_tft_fly_v3_yolo.py:2009` 呼叫 `inspect_slot(sx, sy)`（未傳 `verify_only=True`），而 `inspect_slot` 第 `1398` 行寫死 `not verify_only and (x, y-48) not in roster(before)[1]` —— 實戰備戰席血條 `y` 每幀會浮動 ±3～15 px（例如 `(526, 713)` 變成 `(525, 695)`），精確 tuple 比對直接失敗返回 `None`（連右鍵都沒點），連續 2 次觸發 `SELL_MISS` 後該回合 `can_sell=False`，備戰席 9/9 徹底鎖死無法買牌！
   - **修法**：`pc_tft_fly_v3_yolo.py:2009` 改傳 `inspect_slot(sx, sy, verify_only=True)`（或將 `1398` 行改為 `bench_slot(x)` 同格容差比對）。
2. **【P0 執行節奏與線上學習防護】手腳鎖死期間的負分汙染了 `ppo_best.pt`**
   - **現象**：前 8 場拿到 `3, 2, 2` 名，但後 8 場因滿席賣不掉牌抱 140 金暴斃，線上學習把連敗負分寫入 `ppo_best.pt`（價值估計 `V` 從 `+1.25` 被壓到 `+0.73`）。此外備戰迴圈在 `INSPECT / EQUIP / FIELD_INFO` 每次成功都會 `continue` 跳過當幀底部的 `decide_economy`，壓縮了後期單回合連按 `D_REROLL` + `BUY` 的拍數。
   - **修法**：
     1. 修好賣牌 Bug 後，先將乾淨黃金備份還原：`Copy-Item ppo_best.backup.pt ppo_best.pt -Force`。
     2. 在 `LiveCommanderBridge.on_match_end` 加入防呆：若本場 `sell_misses` 過高或結算時仍殘留 `> 80` 金幣（代表視覺／手腳卡死而非策略失誤），跳過該場 `finish_episode_update`，並維持小學習率 + KL 錨點（對齊 `ppo_best.backup.pt`）防止連敗漂移。
3. **【P1 模擬器對手強度校準】讓 PPO 在離線就學會逆風大 D 鎖血**
   - 目前離線對手曲線 `ppo_bot_curve.json` 是以預設權重校準，PPO 光靠自然進牌升 9/10 等就能 100% 吃雞，因此較少在 4-1/4-2 殘血時啟動高頻 `D_REROLL`（實戰 16 場 `D_REROLL=0`）。可拉高離線訓練對手倍率（例如 1.15x～1.30x 自博弈難度），逼 PPO 大腦在離線訓練出 7/8 等大 D 搜二星四費鎖血的肌肉記憶。
   - 另可順手處理 `reports/sre_ticket.md` 第 1 項：第 16 場完賽頁連續 42 次讀為「未辨識」未點到續排（`tft_auto_queue.py` 結算頁 OCR 容錯）。

---

## 5. 常用指令速查（皆於 `C:\Users\Admin\Downloads\tft\tft` 執行）
```powershell
# 1. 一鍵啟動實戰一般連戰（預設啟用 8192 PPO 大腦 + FLYLOCK 儀表板 http://127.0.0.1:8765/）
.\Start-Normal.cmd

# 2. 若想還原徹夜連戰前的離線 100% 吃雞純淨權重
Copy-Item ppo_best.backup.pt ppo_best.pt -Force

# 3. 檢查最新實戰異常工單（省額度標準第一步）
py -3.12 -X utf8 sre_digest.py

# 4. 離線同種子 200 場對照 / 從現有權重續訓 PPO
py -3.12 -X utf8 tft_ppo_train.py --eval-only --games 200
py -3.12 -X utf8 tft_ppo_train.py --resume --updates 200

# 5. 安全閘門驗收（檢查語法、紅線、檔案大小與全部 94 項單元測試）
py -3.12 -X utf8 sre_gate.py verify
```
