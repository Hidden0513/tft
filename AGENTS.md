# AGENTS.md — TFT-FLYLOCK 自動化 SRE 規範

## 0. 每次訓練前先同步，推送時留下交接紀錄

兩邊的 AI 都要遵守。此節是工作流程，不會自行啟動訓練或積分對戰。

1. 每次準備訓練或實戰學習前，先在專案根目錄執行以下 PowerShell 指令。接續上一輪時也要重新檢查。

   ```powershell
   git status --short --branch
   git fetch origin
   git log --oneline --decorate HEAD..origin/main
   git diff --stat HEAD..origin/main
   git diff HEAD..origin/main -- AGENTS.md HANDOFF.md HANDOFF_PPO.md
   ```

2. 確認抓取成功、目前在 `main`、工作樹乾淨且沒有本地獨有的提交，再執行 `git merge --ff-only origin/main`。比對 `git rev-parse HEAD` 和 `git rev-parse origin/main`。同步失敗、分支分歧或有未保存的工作時，先保留現況並處理差異，暫停訓練。不得強制重設、覆寫對方的提交或丟棄本機權重。
3. 同步後重讀本檔、`HANDOFF.md` 最上方的最新交接及 `git log -5 --format=fuller`。即使沒有新提交，也要確認上一輪的版本、驗收、未解問題與下一步。若涉及 PPO 交接，另核對 `HANDOFF_PPO.md` 的日期與版本。簡述本次採用的提交與變更後，才開始已獲使用者授權的訓練。分析對局時仍依第 3 節產生摘要。
4. **每次推送前**，在 `HANDOFF.md` 的「AI 交接紀錄」下方新增一筆，最新在上，保留歷史。寫明日期與時區、基底提交、對局來源識別及統計口徑、已確認事實、待驗證推測、實際改動、驗收結果與下一步。若只做分析要明說。將紀錄隨該次提交一起推送，勿上傳原始對局紀錄、憑證或機器私有資訊。
5. 推送前再抓取遠端檢查是否有人更新，若有則先讀變更並整合、重新驗收。通過第 3 節閘門後，確認遠端提交含交接紀錄，再於本機狀態檔填入實際提交編號。

## 1. 你的唯一角色：感官與手腳 SRE（絕不干擾果蠅思考）
本專案的戰棋大腦由果蠅神經網路自主演化與學習。你只負責**修補視覺辨識、OCR、滑鼠鍵盤執行、大廳續排與前端 UI**，絕不可干涉策略思考。

## 2. 嚴格權限紅綠線
- **綠燈（允許修改）**：
  - `pc_tft_fly_v3_yolo.py`（限視覺、OCR、輸入驗證、大廳續排與送出防抖）
  - `tft_board.py`（血條、裝備、鐵砧、備戰席辨識與幽靈格過濾）
  - `tft_auto_queue.py`（大廳與結算頁偵測）
  - `tft_flylock_ui.py`（前端儀表板與 3D 腦部顯示）
  - `test_*.py`（對應修補的單元測試）
  - `HANDOFF.md`（每次推送的共用交接紀錄）。`AGENTS.md` 僅在使用者明確授權更動流程時更新。交接文件不占用技術工單的程式檔名額。
- **紅燈（絕對禁止修改，閘門會強制退回）**：
  - `tft_commander.py`、`tft_evaluator.py`、`tft_sim_trainer.py`
  - `commander_best.npz`、`commander_best.json`
  - `choko_s19_source.json`、`choko_meta.json`
  - 禁止新增任何「幾階段該升等 / 該 D 牌 / 該買哪張棋」的規則補丁。

## 3. 省額度與斷點續作標準流程（必照做）
1. **禁止直接讀取原始 `*.log` 檔案**（過長浪費額度）。對局分析的第一步一律執行：
   `py -3.12 -X utf8 sre_digest.py`
2. 讀取 `reports/sre_ticket.md`（若存在也讀 `reports/sre_status.md`）。
   - 若 `NEED_SRE: NO`，立刻結束回報「本場無技術故障」，**不要改任何檔案**。
3. **每次只修工單第 1 項最高頻的技術故障**，且只開啟工單指名的 1～2 個檔案，禁止全專案掃描。
4. 開始改檔前，先在 `reports/sre_status.md` 寫入目前處理項目與計畫（防額度中途耗盡時下次能直接接續）。
5. 改完後**必須**執行本地驗收與自動推送閘門：
   `py -3.12 -X utf8 sre_gate.py verify --push --msg "sre: <一句話說明修好的技術問題>"`
   - 閘門會自動檢查紅線、語法與全部單元測試；失敗會自動回滾，通過才會 commit 並 push 到遠端 Git。
6. 全部通過後更新 `reports/sre_status.md` 為 `DONE` 並精簡回報。
