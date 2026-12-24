# AGENTS.md — TFT-FLYLOCK 自動化 SRE 規範

## 1. 你的唯一角色：感官與手腳 SRE（絕不干擾果蠅思考）
本專案的戰棋大腦由果蠅神經網路自主演化與學習。你只負責**修補視覺辨識、OCR、滑鼠鍵盤執行、大廳續排與前端 UI**，絕不可干涉策略思考。

## 2. 嚴格權限紅綠線
- **綠燈（允許修改）**：
  - `pc_tft_fly_v3_yolo.py`（限視覺、OCR、輸入驗證、大廳續排與送出防抖）
  - `tft_board.py`（血條、裝備、鐵砧、備戰席辨識與幽靈格過濾）
  - `tft_auto_queue.py`（大廳與結算頁偵測）
  - `tft_flylock_ui.py`（前端儀表板與 3D 腦部顯示）
  - `test_*.py`（對應修補的單元測試）
- **紅燈（絕對禁止修改，閘門會強制退回）**：
  - `tft_commander.py`、`tft_evaluator.py`、`tft_sim_trainer.py`
  - `commander_best.npz`、`commander_best.json`
  - `choko_s19_source.json`、`choko_meta.json`
  - 禁止新增任何「幾階段該升等 / 該 D 牌 / 該買哪張棋」的規則補丁。

## 3. 省額度與斷點續作標準流程（必照做）
1. **禁止直接讀取原始 `*.log` 檔案**（過長浪費額度）。第一步一律執行：
   `py -3.12 -X utf8 sre_digest.py`
2. 讀取 `reports/sre_ticket.md`（若存在也讀 `reports/sre_status.md`）。
   - 若 `NEED_SRE: NO`，立刻結束回報「本場無技術故障」，**不要改任何檔案**。
3. **每次只修工單第 1 項最高頻的技術故障**，且只開啟工單指名的 1～2 個檔案，禁止全專案掃描。
4. 開始改檔前，先在 `reports/sre_status.md` 寫入目前處理項目與計畫（防額度中途耗盡時下次能直接接續）。
5. 改完後**必須**執行本地驗收與自動推送閘門：
   `py -3.12 -X utf8 sre_gate.py verify --push --msg "sre: <一句話說明修好的技術問題>"`
   - 閘門會自動檢查紅線、語法與全部單元測試；失敗會自動回滾，通過才會 commit 並 push 到遠端 Git。
6. 全部通過後更新 `reports/sre_status.md` 為 `DONE` 並精簡回報。