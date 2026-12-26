# TFT 自動化視覺與果蠅代理 — 專案交接文件 (HANDOFF)

## AI 交接紀錄

兩邊 AI 每次訓練前先依 [AGENTS.md 第 0 節](AGENTS.md) 同步 GitHub、讀提交差異和最新交接。新紀錄加在本標題下，依日期由新到舊排列。

### 2026-12-26 19:19（UTC+8）｜棋子站位拖曳與落點覆核

- 基底為 `main` 的 `04c91fb`。先同步 GitHub、讀提交與交接，再查 `sre_digest.py` 摘要。最新批次仍是 `20261226-120238`（3,547 行、10 次開局）。海克斯、買棋、升等送出攔截已有修補，本輪只處理棋盤 POSITION。
- **已確認**　按棋盤定位事件計 12 次，7 次通過、5 次失敗。第 3、6 場的 3-5 各有兩次仍在原格，兩場的拖曳起點分別為 (558,612) 與 (963,627)。第 3 場 4-1 有一次無法確認原格和落點。五次目標均為 (722,441)，第 6 場 3-7 也有移往該處成功的紀錄。
- **待驗證**　舊摘要沒有逐幀畫面。可能影響結果的因素包括未抓到棋身、動畫尚未結束、其他棋子的血條高度改變。無法判定每次的實際原因。
- **改動**　`pc_tft_fly_v3_yolo.py` 與 `tft_board.py` 在拖後最多觀察六幀。原棋連續留在原格、棋名一致、落點仍空且回合、商店、前景等檢查通過，才沿用詳情點擊命中的棋身高度再拖一次。同回合同一原格和落點至多校正一次。其他棋子的血條僅有垂直偏移時，加驗落點棋名。原定落點容差不變，確認到位後才移轉棋名、持裝及待合裝資料。選棋、站位規劃與權重未改。
- **離線驗收**　107 項既有單元測試通過。額外以兩個失敗起點各跑 20 組合成血條圖，另測 5 組流程，涵蓋延遲到位、錯格、占位、棋名不符、偏移、回合改變、控制中斷及校正次數。比對站位決策函式未變。未啟動實戰。
- **下一步**　新批次對照 `[站位覆核]` 和相同原格、落點的 `[棋盤]` 結果，分開統計校正後到位、仍在原格與無法確認。同一回合重複嘗試需另列。

### 2026-12-26 19:10（UTC+8）｜升等送出覆核與連發防重送

- 基底為 `main` 的 `72a4cda`。同步 GitHub、閱讀近期提交與交接後，以 `sre_digest.py` 重新檢查批次 `20261226-120238`（3,547 行、10 次開局）。前兩項海克斯與商店買棋已有修補，這輪依使用者要求只處理 F_LEVEL。
- **已確認**　按送出前的略過事件計，共攔截 10 次，全部 stable=False、fg=tft，dt 為 2.5 至 15.7 秒，均未達 25 秒。送出後的驗證另有 36 筆通過、1 筆未通過，連發可合併成一筆。兩類事件分開計算。
- **待驗證**　舊版一般覆核會比較整排商店牌名，補讀與連發檢查又要求同時認出「重抽」。連發首筆檢查或扣金確認失敗後，外層可能沿用該次升等決策。舊摘要沒有各區判定或逐幀畫面，無法還原 10 次各自的原因。
- **改動**　只改 `pc_tft_fly_v3_yolo.py`。在已確認商店的前提下，單次與連發共用回合、金幣及「購買經驗值」覆核。變動區域補讀，短暫未讀到可再看一次，送出前再截圖。每次按鍵均檢查視窗、停止訊號與期限。連發輸入失敗即停，外層不重送。升等決策、預算及次數計算與正式權重均未改。
- **離線驗收**　107 項單元測試、7 組連發模擬通過。三種解析度下，以 CPU RapidOCR 辨識合成的「購買經驗值」成功。帶入 10 個舊 dt 值，僅改變牌列和重抽區時均通過，另驗換回合、金幣變動、遮擋、失焦、逾時及按鍵失敗。這是合成測試，未跑實戰。
- **下一步**　新批次分開比對 `[升等覆核]` 結果與耗時、`[略過]` 次數及 `[驗證] F_LEVEL` 扣金。這版連發攔截也會直接記錄，避免只憑總次數判斷效果。

### 2026-12-26 19:05（UTC+8）｜五格買棋送出覆核與獨立海克斯實驗

- 基底為 `main` 的 `24d9cbe`。同步後讀取近期提交、交接與 `sre_digest.py` 工單。批次仍為 `20261226-120238`（3,547 行、10 次開局），摘要首項海克斯送出已於上一版處理。依使用者要求，本輪只修下一項 SHOP 共用的買棋覆核。
- **已確認**　依略過事件計數，共 19 次 SHOP 被攔，從左至右各 6、3、6、1、3 次。全部 stable=False、fg=tft，18 次 dt 小於 25 秒，1 次 28.7 秒。原本連發與一般送出都可能重讀五格與血量。連發首筆買棋中斷後，外層有機會再次處理相同決策。
- **待驗證**　舊摘要未分列回合、遮擋、牌名、金幣或刷新原因，不能斷定 19 次全為誤攔。新版本連發攔截也會留下略過紀錄，與舊批次比較時須同時看送出數和實際購買驗證。
- **改動**　僅改 `pc_tft_fly_v3_yolo.py` 送出檢查。單次、連發共用指定格卡圖與牌名覆核，只補讀變動區域，送出前再截圖確認。可短暫補看一次，失敗不重送。保留視窗、停止、金幣、回合、商店與 25 秒保護。未改選棋、海克斯評分、訓練程式或正式權重。
- **驗收**　107 項單元測試通過。額外離線模擬 3 種解析度 × 5 格，測試其他格變動、懸停、換牌、遮擋、換回合、金幣變化、失焦、過期與點擊座標。沿用 19 個舊 dt 值套在目標不變的合成圖，18 次通過、1 次過期。未實戰。下次比對 `[買棋覆核]` 的原因、耗時與送出後扣金、空格結果。
- **另依使用者要求在專案外離線訓練**　S19 19.2b 的 [Riot 繁中清單](https://ddragon.leagueoflegends.com/cdn/16.24.1/data/zh_TW/tft-augments.json) 346 筆，加 [Tactics.tools](https://tactics.tools/tc/info/augments) 額外 34 個 ID，合併 360 個名稱，額外項目未確認均可在積分出現。辨識 CNN 最終未見字型合成圖首選 303/360。使用 [TFT Desk](https://tftdesk.com/zh-tw/augments/) 語意特徵及 [巧克力 MKP](https://www.chokomkp.com/data/s19/site-data.json) 陣容統計，排除借用與歧義後，139 個 ID 有配對。按陣容分 5 折，歷史平均名次比較答對 185/366，接近隨機，沒有證明能改善實戰。兩個模型均未接入遊戲。資料、實驗程式及權重僅留本機。

### 2026-12-26 16:36（UTC+8）｜海克斯選擇與單格重抽送出驗證

- 基底為 `main` 的 `fdb41b8`。同步後依 `sre_digest.py` 的工單與事件統計，只處理第 1 項 AUGMENT。批次 `20261226-120238` 共 3,547 行、10 次開局。以下按送出嘗試計次，同一回合可有多次嘗試。
- **已確認**　27 次選卡決策中，10 次送出後觀察到商店恢復，17 次被攔截。攔截時前景均為 TFT。只見畫面檢查未通過 8 次，只有耗時達 25 秒 2 次，兩者同時發生 7 次。舊版會重複讀牌，也可能在單格重抽送出失敗後繼續選牌。
- **待驗證**　舊紀錄的 dt 從上次更新 HUD 起算，含辨識、決策及覆核時間。缺少當時畫面，無法判斷哪些攔截是動畫、畫面切換或選擇已結束，也無法確定重抽失敗分支曾在這批發生。
- **本次改動**　僅改 `pc_tft_fly_v3_yolo.py`。合併同幀卡片 OCR，探測與判讀共用結果，略過遮住的商店和金幣。送出前比對所選格的標題筆畫、回合、商店及視窗，移除等待 0.35 秒就放行的條件。25 秒從截圖前起算。逾時不送出，只有緊接的下一幀同回合且三格標題與位置都符合時可重用文字，重新決策並覆核。重抽失敗不記為已抽，也不轉成選牌。評分、策略、模型與權重未改。
- **離線驗收**　Python 3.12 語法檢查及 Python 3.14 的 107 項單元測試通過。額外模擬 18 組卡位、探測、重抽與逾時重試，另驗換牌、失焦、回合與商店切換。用舊批次 17 個 dt 值測試相同合成畫面時，8 個低於時限通過，9 個逾時被擋。這不是實戰回放。三種解析度下，CPU RapidOCR 合併與逐卡讀取結果一致，均把合成字樣「戰鬥法師」讀成「門法師」。未啟動對局或訓練。
- **下一步**　新對局摘要按選卡與重抽分開統計，對照 `[海克斯覆核]` 的首讀、補讀、決策、覆核、畫面年齡、沿用文字、結果，以及送出後商店恢復。觀察標題誤判、逾時與同回合重試是否下降，勿將被攔截次數直接視為漏選回合數。

### 2026-12-26 16:22（UTC+8）｜積分連戰診斷，僅文件

- 基底為 `main` 的 `79b659f`，抓取後與 `origin/main` 相同。這是分析時的版本，摘要未記載每場實際載入的提交。
- 本輪只更新 `AGENTS.md` 與 `HANDOFF.md`。使用 `sre_digest.py` 摘要與事件統計，未修改遊戲、決策、模型或權重，未開啟新對局或訓練。以下問題均待處理。

#### 最新批次 20261226-120238

來源為 `pc_tft_fly_v3_yolo.20261226-120238.log` 的 3,547 行摘要統計。10 次開局、9 場有名次、8 場計入演化。第 5 場因學習器記錄 0 次決策而排除，但仍有棋盤動作。第 10 場最後記錄為 2-7，切出後安全結束，沒有名次。9 場平均第 7.44 名，前四 0 場。下表金額是最後一次可讀的對局金幣，可能早於淘汰。

| 場次 | 名次 | 學習器決策 | 海克斯送出／攔截 | 最後可讀金幣 |
|---|---:|---:|---:|---:|
| 1 | 8 | 30 | 3／0 | 15 |
| 2 | 7 | 8 | 1／2 | 94 |
| 3 | 6 | 8 | 0／4 | 153 |
| 4 | 8 | 6 | 1／2 | 136 |
| 5 | 7 | 0 | 0／2 | 165 |
| 6 | 8 | 21 | 3／0 | 89 |
| 7 | 8 | 18 | 2／1 | 46 |
| 8 | 8 | 4 | 0／3 | 100 |
| 9 | 7 | 7 | 0／2 | 106 |
| 10 | 未結算 | — | 0／1 | 41 |

**下一輪優先查海克斯送出檢查。** 全批次有 46 次動作被攔，含 19 次買牌、17 次海克斯、10 次升等。全部記錄為 `fg=tft`。海克斯有 27 次選卡決策，10 次送出後讀到商店恢復。17 次攔截中有同場同回合重試，不能當成錯過 17 個獨立選項。

| 海克斯攔截時的條件 | 次數 |
|---|---:|
| `stable=False`，距上次 HUD 時間戳不足 25 秒 | 8 |
| `stable=False`，時間已達 25 秒 | 7 |
| `stable=True`，時間已達 25 秒 | 2 |

第 9 場 4-2 的 `dt` 最長達 106.8 秒。這是距上次更新 `last_hud` 的時間，不能直接當成單次 OCR 耗時。建議在 `pc_tft_fly_v3_yolo.py` 分段量測截圖、標題初讀與補讀、決策、送出前重驗的時間，記錄商店、回合及卡框各自是否通過。以同一張卡在最新畫面仍可確認為驗收條件，保留前景及過期保護。先釐清輸入延遲，再評估高金幣與低決策次數的關聯。

其他觀察如下。

- 海克斯攻略未匹配 28 筆，含 3 個空標題卡位和 54 個有文字但未匹配的卡位。與送出攔截可能重疊，未收錄和 OCR 錯字需分開。
- 棋盤記錄有站位未通過 5 次、上棋 4 次、交換 1 次。組件穿戴確認成功 72 次，另 10 次結果不明。賣出後空位確認 8 次成功、3 次未通過。D 牌 7 次驗證均通過。
- 晶球 120 次嘗試、47 次記錄連續兩幀消失，其中 114 次嘗試前最後一個路徑點與晶球中心相同。共 11 次提示疑似獎勵無空位，311 次備戰觀察中 78 次候補達 9 格。同一顆可能重試，無法從次數推出遺失數量。

#### 前一場 20261226-112118 與玩家觀察

這場第 5 名，存活至 5-3，學習器記錄 46 次決策。以下證據獨立於上述 10 次開局。

1. 玩家看到城邦提供三件羈絆裝，只穿上一件。2-1 的「K/DA徽章」被分類為 `unknown`。2-5 的「情搖滾」被分類為 `boost`，記錄穿戴卡桑帝成功，後來相同辨識文字又出現 `unknown` 和 `ignore`。特殊道具每回合最多新掃一次，無法由此確定三件真實名稱或下落。
2. 玩家看到 True Damage 的繼續累積與收取獎勵介面無人操作。主流程和摘要未見這兩個按鈕的專用辨識或送出確認。需補畫面、按鈕文字和選擇後的狀態，保留果蠅自主選擇。
3. 玩家觀察英雄擋住晶球。21 次嘗試的路徑點都在晶球中心，7 次確認消失。程式首次直點，重試才考慮穿越路線。缺少逐幀畫面，無法逐一認定是否點到英雄。
4. 5 次提示疑似沒有獎勵空位。相同座標 (1152,184) 在 4-7、5-1、5-2、5-3 都出現且未確認消失。請分別記錄阻擋、空位、售後補位與再次拾取的結果，不用固定賣棋名單。由果蠅決定誰值得保留。

驗收依據為兩批摘要及分場事件交叉核對。後續修補請另附實測結果，勿把此次診斷列為已修復。

---

## 2026-12-24 歷史交接

> 最後更新：2026-12-24 14:15
> 主工作目錄（唯一活的開發與執行目錄）：`C:\Users\Admin\Downloads\tft\tft`
> **嚴禁在根目錄 `C:\Users\Admin\Downloads\tft\` 執行任何腳本**：根目錄皆為早期過渡快照，且根目錄 `tft_auto_queue.py` 曾被誤覆寫並含自我循環匯入。

---

## 1. 專案總覽與環境狀態
- **目標遊戲：** 《聯盟戰棋》S19 Windows **獨立版客戶端**（`TFTClient-Win64-Shipping.exe`，視窗標題 `TFT`），備戰座標以 `1920×1057` 內容區校準。
- **系統硬體：** Windows 64-bit + NVIDIA GeForce RTX 3070（8 GB VRAM，預設 `cuda:0`，支援 `--device cpu` 診斷）。
- **Python 雙版本與內嵌 GPU 環境（已就緒）：**
  - **主力環境 — Python 3.12.10（`py -3.12`）：** `Start-Normal.ps1` / `Start-Normal.cmd` 預設自動選用；透過 `tft_runtime.py` ABI 驗證掛載 `tft/` 內嵌的 4.88 GB 套件 `.cuda`（`torch 2.11.0+cu128`、`torchvision`）、`.onnx_gpu`（`onnxruntime-gpu 1.26.0`）與 `.deps`（`rapidocr-onnxruntime 1.4.4`、`opencv-python`、`numpy`、`pillow`、`pyyaml` 等），並於 Python 3.12 補裝輕量相依（`ultralytics`、`ultralytics-thop`、`ultralytics-platform`、`mss`、`psutil`、`requests`、`nvidia-ml-py`）。**YOLO（`cuda:0`）與 RapidOCR（3 個 session 全 `CUDAExecutionProvider`）皆於 GPU 執行。**
  - **備援環境 — Python 3.14.7（`py -3.14`）：** `tft_runtime.py` 自動檢查 wheel ABI tag 並略過 `cp312` 內嵌目錄，避免 DLL 衝突（YOLO 走 `cuda:0`，OCR 退回 CPU）。
  - **重要提醒：** PATH 裡的 `python.exe` 是 WindowsApps 佔位檔，請一律使用 `.\Start-Normal.cmd` 或 `py -3.12 -X utf8`（勿裸打 `python`）；**非 Git 專案**，亦無 `requirements.txt`。

---

## 2. 系統架構（`tft/` 主目錄四層模組）

1. **啟動與環境層**
   - `Start-Normal.cmd`：以 `powershell.exe -NoProfile -ExecutionPolicy Bypass` 呼叫 `Start-Normal.ps1`，繞過 Windows 預設 `Restricted` 原則，支援 `.\Start-Normal.cmd -CheckOnly`。
   - `Start-Normal.ps1`：以 `py -0p` 優先選用 Python 3.12 並透過 `tft_runtime.py cuda` 探測環境；檢查唯一獨立版 TFT 視窗取得 HWND，背景隱藏啟動 `tft_flylock_ui.py --no-yolo`（零顯存被動模式）與 `pc_tft_fly_v3_yolo.py --device cuda --normal-session <HWND>`，輸出時間戳 `.log` / `.err.log`。
   - `tft_runtime.py`：讀取各內嵌資料夾 `*.dist-info/WHEEL` Tag，只掛載與當前 CPython ABI 相容之 `.cuda` / `.onnx_gpu` / `.deps` 並提供 `probe()` 與 `resolve_device()`。

2. **感知與資料層**
   - `runs/tft_yolo/weights/best.pt`：YOLOv8n 模型（Roboflow v1，39 張標註圖、512×512 Stretch、60 epochs、`mAP50 ≈ 0.52`），偵測 `augment_card`、`carousel_unit`、`my_unit`、`enemy_unit`、`item_component`、`loot_orb`（另有多餘類別 `tft-fly`）。
   - `tft_auto_queue.py`：RapidOCR（GPU CUDA + Windows `LCMapStringEx` 簡轉繁）、大廳／模式卡片／配對確認／出局灰幕 `read_end_dialog()`／戰績頁辨識、`NormalSession`（初始 `'init'` 狀態機，支援 `'TFT 一般對戰配對中'`、直接接管配對確認與中途對局，並嚴格封鎖非一般模式）與 `AutoQueueManager`（舊版 LoL 續排）。
   - `tft_orbs.py`：`coins()` 抓場內金幣；`OrbDetector` 載入 `orb_model.npz` 偵測藍色晶球並以 `crossing()` 規劃雙點繞障拾取。
   - `sync_choko_meta.py`：由 `https://www.chokomkp.com/data/s19/site-data.json` 篩選無條件 S19 陣容並依 **`S > A > B > C`** 穩定排序寫入 `choko_meta.json`（現版 `choko-s19-19.2-2026-12-21T05:21:01+00:00-62f27f45fa68`，30 套：1 S / 15 A / 5 B / 9 C），線上下載時驗證成功後一併原子更新 `choko_s19_source.json`（保留 `--source-json` 離線模式）。
   - `match_items_1381420.json`：13 列 `6×6×3` BGR 道具特徵表 — `0` 拆卸器（排除）、`1..8` 全部 8 種基礎散裝（反曲弓／負極斗篷／鎖子甲／暴風之劍／巨型魔棒／女神之淚／巨人腰帶／格鬥手套）、`9..12` 非組件干擾項；8 散裝彼此最小距離 ≥ 40.0、36 件成裝零誤判。

3. **決策、學習與執行層**
   - `pc_tft_fly_v3_yolo.py`：主程式（支援 `--normal-session`、`--play-match`、`--test-match`、`--observe-only`、`--recycle-test`、`--resume-stage`、`--image`、`--baseline`）。
     - `ChokoMetaGuard`：自然進牌鎖單一陣容（同分優先 `S > A > B > C`）、版本指紋隔離權重至 `fly_population_choko/<sha256前16碼>/`（現版 `192718bdf124931e/`）。
     - `DrosophilaBrain`（`24 PN → 512 KC top-48 → 15 MBON`）與 `FlyPopulationManager`（4 隻族群演化）：`forward()` 傳未遮罩 `raw_mbon` 給 `_readout()` 保留真實連續放電；`commit()` 僅在實際送出且通過前景防呆後記入 eligibility；`activity()` 供非決策畫面即時讀出。
     - `extract_yolo_detections()`：維持 `dets` 3-tuple `(cx, cy, conf)` 並同步 `correct_teams` 校正後陣營外框與 TFT `capture_region` 推送至 FLYLOCK。
     - `parse_shop_and_hud()`：商店裁切校準為 `y = 0.958..0.999`、`w = 0.082`；`filter_shop_slots_for_match()` 支援滿席三合一買牌；`execute_action()`、`tap_key()`、`drag_unit()` 統一傳遞 `guard` 並回傳明確 `bool`。
   - `tft_fly_learning.py`：`NormalSessionLearner` 串接獨立版一般連戰學習與演化 — 客觀 `fitness = 名次獎勵 + 存活回合數`，回合間扣血／未扣血僅作多巴胺 `learn()` 不進 `fitness`；`awaiting_rank()` 在結算／完賽頁等待連續兩次一致名次才放行點擊離開（6 秒逾時防死鎖）；每場 `begin()` 快照 `W_kc_mbon` 與 `steps`，未完賽／決策不足 `MIN_COMMITS`／中途 `F9` `abort()` 均自動還原不汙染存檔。
   - `tft_board.py`：`BoardPlan`（`COMPONENT_ITEMS` 1..8、`build_craft_recipes()` 由 `choko_s19_source.json` 動態建立全部 36 件成裝配方、HSV 隊伍血條校正 `correct_teams`、9 格候補血條補驗、前排滿格仍可上後排／空列之 `plan()`、`can_merge_buy()`、`shop()` 括號變體名與 3 字以上中文英雄 1 字模糊容錯、`equip()` 攻略優先＋前後排與物攻／法師分流）。
   - `tft_strategy.py`：`Guide` 讀取 `choko_s19_source.json`（4.92 MB），提供 `reserve()` 利息預算、各等級棋盤站位、裝備／神器／聖光適配度與海克斯評分。
   - `tft_carousel.py`：選秀介面確認、小小英雄離巢判定、兩幀角速度估算與提前攔截右鍵點擊。
   - `tft_recycle.py`：`RecycleTrial` 賣棋裝備回收與轉交狀態機，已擴充支援全部 8 種基礎散裝與防裝／法師／射手／手套適配評分（實測證據存 `recycle_proof/`）。

4. **視覺化與離線測試層**
   - `tft_flylock_ui.py`：本機 `http://127.0.0.1:8765/` Three.js 儀表板；已啟用 `SetProcessDPIAware()`、新增 `--no-yolo` 零顯存被動模式，透過 `/api/update` 接收主程式 `capture_region` 與校正後 `boxes`，由 `resolve_capture_region()` 只擷取 TFT 客戶區並精準疊框（獨立啟動未帶 `--no-yolo` 時仍保留本地推論與 Demo 模式）。
   - **6 支離線測試共 70 項單元測試：** `test_fly_learning.py`、`test_normal_session.py`、`test_tft_board.py`、`test_tft_strategy.py`、`test_tft_carousel.py`、`test_tft_recycle.py` — 於 `py -3.12` 與 `py -3.14` 皆 **70 / 70 全數通過（OK）**。

---

## 3. 已完成修復紀錄（原 HANDOFF P0-1～P0-6、P1-7～P1-10 全數結案）
- [x] **P0-1（路線 B 果蠅演化＋3D 腦波）：** 完成 `tft_fly_learning.py` 串接、`awaiting_rank()` 雙幀名次防搶點、未完賽權重／步數快照還原、`raw_mbon` 連續 VNC 讀出、`pn[7]`／`controlling` 狀態同步與 verified `guide_hits` 統計（不混入 `fitness`）。
- [x] **P0-2（前排滿卡死後排）：** 修正 `BoardPlan.plan()` 外層 `and dest` 條件並補上滿列自動尋位備援。
- [x] **P0-3／P0-4（攻略排序與來源同步）：** `sync_choko_meta.py` 依 `S > A > B > C` 排序（已重建 `choko_meta.json`）且下載時原子更新 `choko_s19_source.json`；`ChokoMetaGuard` 同分優先高階 tier。
- [x] **P0-5（滿席三合一＋商店 OCR 容錯）：** 補上 `can_merge_buy()`、`filter_shop_slots_for_match()`、`merge_failed` 防死循環；商店裁切調整為 `y=0.958..0.999, w=0.082` 並加入 3 字以上中文英雄 1 字編輯距離唯一匹配（實圖驗證 `卡特趣娜` → `卡特蓮娜`）。
- [x] **P0-6（狀態機中途接管）：** `NormalSession` 改採 `'init'` 初始狀態並新增 `'TFT 一般對戰配對中'` 雙驗證，支援配對中／配對確認／中途對局／完賽頁接管，且 `test_excludes_other_modes` 持續封鎖積分。
- [x] **P1-7（路線 C 全 8 散裝與 36 成裝配方）：** 擴充 `match_items_1381420.json` 至全部 8 散裝（已以實圖 `tft_0051` / `tft_0096` / `tft_0114` 驗證），`tft_board.py` 動態載入全 36 件成裝配方，`tft_recycle.py` 擴充至 8 散裝評分與前後排掃描方向。
- [x] **P1-8（雙開顯存與疊框對齊）：** `tft_flylock_ui.py --no-yolo` 零顯存被動模式＋DPI 感知＋TFT 客戶區裁切與主程式校正後外框同步。
- [x] **P1-9（Python 3.12 環境與 ABI 防護）：** 已安裝 Python 3.12.10 並驗證 `Start-Normal.cmd -CheckOnly` 自動啟用 `torch cuda:0` + `OCR GPU`。
- [x] **P1-10（程式一致性）：** `execute_action()` / `tap_key()` / `drag_unit()` 統一 `guard` 與 `bool` 回傳；修齊 `test_tft_recycle.py` 模擬 `inspect()` 4 參數並補測試。

---

## 4. 下一階段待辦與優化清單

### 優先項目 1 — 新版實戰連戰驗收（高價值驗證）
- 目標：啟動 `.\Start-Normal.cmd` 跑一輪（至少 4～8 場）獨立版一般連戰，實地驗證：
  1. 新版排序陣容鎖陣、滿席三合一、商店模糊匹配、8 散裝／36 成裝合成在實戰日誌中的行為與零崩潰（`*.err.log` 維持 0 bytes）。
  2. `NormalSessionLearner` 完整結算 4 隻果蠅並生成第 2 代權重於 `fly_population_choko/192718bdf124931e/`。
  3. 記錄新版平均名次並與舊版 26 場基線（平均 `5.38`，見 `連戰實測紀錄.md`）對照。

### 優先項目 2 — YOLO 模型 v2 資料補標與重訓
- `tft_yolo_dataset/raw_images/` 已有 **130 張**原圖，但目前僅標註 39 張（`mAP50 ≈ 0.52`），且 `tft_yolo_dataset/data.yaml` 仍含多餘類別 `'tft-fly'`（`data_fixed.yaml` 殘留舊路徑 `E:\tft\tft_yolo_dataset`，執行 `train_tft_yolo.py` 時會自動覆寫 `path`，但類別表需於標註同步清理）。
- 重點補標 `enemy_unit`、`item_component`、`loot_orb`（並過濾 `raw_images/` 內誤截到的瀏覽器非遊戲圖如 `tft_0045_auto.jpg`），重訓 `best.pt` v2。

### 優先項目 3 — 進階對局感知與決策（P2 延伸）
- **星級直讀：** 目前 `can_merge_buy()` 依當場已記錄之 `known` + `roles` 同名數推算三合一，尚未直接由血條左側銅／銀／金星徽辨識二星棋，若補上星級偵測可更精準判斷追三星與避免滿席誤估。
- **高階裝備辨識：** 目前道具欄比對涵蓋 8 種基礎散裝；若實戰中鐵砧／野怪直接掉落成裝、轉職徽章、神器或聖光裝備，尚待補充道具欄高階裝備分配邏輯。

---

## 5. 必須保留的安全與防汙染原則
1. **防汙染隔離：** `choko_meta.json` 維持按陣容分組（單套上限 12 關鍵字、單場只鎖 1 套）；外部攻略權重隔離於 `fly_population_choko/<sha256前16碼>/`，不覆寫純基準 `fly_population/`；`fitness` 只看客觀名次＋存活回合，絕不灌入攻略命中微賞；未完賽／決策不足均須還原權重快照。
2. **輸入與前景防護：** 維持 64-bit `SendInput` `INPUT_UNION`（同時含 `MOUSEINPUT` 與 `KEYBDINPUT`，40 bytes）；所有點擊／拖曳／賣棋維持雙幀驗證與前景視窗（`HWND` + `client_bounds`）防呆；`F6` 立即停止接管、`F9` 安全退出。
3. **測試守門：** 任何修改後必須在 `C:\Users\Admin\Downloads\tft\tft` 執行 `py -3.12 -X utf8 -m unittest discover`（並建議兼測 `py -3.14`）全數通過，且補上對應離線測試案例。
4. **帳號風險提醒：** 自動連戰與無人看守測試僅限一般對戰或測試帳號，切勿用於本尊積分排位。

---

## 6. 常用指令速查（皆於 `C:\Users\Admin\Downloads\tft\tft` 執行）
- **檢查視窗與 GPU 環境：** `.\Start-Normal.cmd -CheckOnly`
- **一般連戰一鍵啟動：** `.\Start-Normal.cmd`（儀表板 `http://127.0.0.1:8765/`；`F6` 停控、`F9` 結束）
- **離線單元測試（主力 3.12）：** `py -3.12 -X utf8 -m unittest discover -v`
- **離線單元測試（備援 3.14）：** `py -3.14 -X utf8 -m unittest discover -v`
- **離線單圖 CUDA 冒煙測試：** `py -3.12 -X utf8 pc_tft_fly_v3_yolo.py --image tft_yolo_dataset/raw_images/tft_0096_auto.jpg --device cuda`
- **觀察最新日誌：** `Get-Content (Get-ChildItem ".\pc_tft_fly_v3_yolo.*.log" | Sort-Object LastWriteTime -Desc | Select-Object -First 1) -Wait`
- **接回中途對局：** `py -3.12 -X utf8 pc_tft_fly_v3_yolo.py --normal-session <HWND> --resume-stage <回合如3-2> --device cuda`
- **同步 S19 最新攻略與來源檔：** `py -3.12 -X utf8 sync_choko_meta.py`

---

## 7. 給下一個 AI 的第一件事
請先於 `C:\Users\Admin\Downloads\tft\tft` 執行 `py -3.12 -X utf8 -m unittest discover` 確認 **70 / 70** 基線通過，並確認使用者這輪想優先處理哪一項：
- **路線 1（實戰連戰驗收與調優）：** 以最新 `.\Start-Normal.cmd` 跑實戰一般連戰，檢視最新 `.log` 的鎖陣、滿席三合一、8 散裝／36 成裝合成、以及 `NormalSessionLearner` 跨場演化紀錄，針對實戰新出現的邊界問題微調。
- **路線 2（YOLO v2 清理與重訓）：** 過濾 `tft_yolo_dataset/raw_images/` 雜圖、清理 `data.yaml` 多餘 `'tft-fly'` 類別，補標 `enemy_unit` / `item_component` / `loot_orb` 並重訓 `best.pt` v2。
- **路線 3（進階感知 P2）：** 實作棋子血條星級（1／2／3 星）視覺偵測以強化 `can_merge_buy()` 與賣棋判斷，或擴充道具欄成裝／神器／聖光裝備識別與分配。
