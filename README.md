# TFT 果蠅代理

Windows 上的獨立版 TFT 畫面辨識與決策專案。YOLO 偵測物件，RapidOCR 讀取商店和對局資訊，代理依照棋盤、攻略與經濟狀態做決策。視覺模型針對繁體中文介面校準，其他解析度或介面版本仍須驗證。

## PPO 24576 權重

這一版的感知、隱藏和決策層各有 8,192、5,760、10,624 個神經元。程式碼、解鎖、配裝、海克斯與升級偏好模型都在 Git 內。大型 [PPO 權重](https://github.com/Hidden0513/tft/releases/download/ppo-24576-e9dc70b2/ppo_best.pt) 放在 [GitHub Release](https://github.com/Hidden0513/tft/releases/tag/ppo-24576-e9dc70b2)，單獨執行 git pull 不會更新本機的 ppo_best.pt。

各版使用獨立標籤，方便在相同環境比較。版本名稱取自檔案 SHA-256 的前八碼。

| 版本 | SHA-256 |
| --- | --- |
| [09889e00 獨立快照](https://github.com/Hidden0513/tft/releases/tag/ppo-24576-09889e00) | `09889e00ff38d33b73ec759d6dfb087463b5c43c4cfed3c0c7f982c2a3b86866` |
| [A6322 正式版](https://github.com/Hidden0513/tft/releases/tag/ppo-24576-e9dc70b2) | `e9dc70b24ff5e617c5c3def8e6f6778a1d8a9ea13595006467e54830b7ba5373` |

在專案根目錄執行下列 PowerShell 指令，預設下載正式版 A6322（`e9dc70b2`）。要下載其他版本，先將 `$expected` 換成該列完整雜湊。若已有訓練成果，先關閉代理並另行保存舊權重。指令會保留已有的同名檔案。

```powershell
$expected = 'e9dc70b24ff5e617c5c3def8e6f6778a1d8a9ea13595006467e54830b7ba5373'
if (Test-Path -LiteralPath './ppo_best.pt') { throw '已有 ppo_best.pt，請先另存現有權重。' }
$tmp = Join-Path (Get-Location) ([guid]::NewGuid().ToString() + '.tmp')
try {
    $tag = 'ppo-24576-' + $expected.Substring(0, 8)
    Invoke-WebRequest -Uri "https://github.com/Hidden0513/tft/releases/download/$tag/ppo_best.pt" -OutFile $tmp
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $tmp).Hash -ne $expected) { throw 'SHA-256 不符，下載中止。' }
    Move-Item -LiteralPath $tmp -Destination './ppo_best.pt' -ErrorAction Stop
} finally {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
}
```

## 正式版模型與驗證

一般及積分啟動腳本預設使用自主 PPO，加上 `-Guided` 可沿用攻略模式。兩者都會啟動實際對戰流程。缺少相容的 `ppo_best.pt` 時程式可能退回 Commander，請核對啟動訊息和儀表板的模型名稱。活化率按當次輸出的非零值計算。

- **解鎖**　PPO 24576 啟動時核對 [32 個門檻與 12 個專項模型](models/unlocks/manifest.json)。儀表板分列推定解鎖和商店複讀，顯示載入的單步與多回合模型數。候選動作各自針對一種解鎖目標，僅供參考，不會改寫 PPO 的動作或獎勵。
- **資料限制**　瑟菈紛使用已確認重抽次數。阿卡莉兩種型態、魔鬥凱薩及提摩需要可辨識的棋盤和候補。對星等或裝備未知的加總特徵，僅顯示保守估算仍能提升專項分數的交換。斯米奇的合作名單、巴龍的樂器商店及塔莉雅的海灘格需要額外資料，目前在離線情境驗證。實戰畫面的預設一星不能用來確認升星。
- **海克斯**　[效果讀取](AUGMENT_OFFLINE.md)與[情境評分](AUGMENT_POLICY_OFFLINE.md)在卡名可核對、最近一回合內有可用棋盤時提供估計。使用模擬對手曲線與近似裝備數，不預支換位或買賣收益。選牌與輸入確認沿用原流程。
- **站位及升級**　站位模型在啟動時由 S19 資料擬合，升級偏好沿用 `level_prior_s19.npz`。配裝資料和更新條件見下文。

執行 `py -3.12 -X utf8 eval_unlock_models.py` 重播 8 隻各 192 組固定測試。輸出兩個數字，依序為達標次數及其中跨回合才達標的次數。這些情境以部分成形陣容開始，包含模擬的戰鬥事件、站位與樂器交易。結果用於檢查版本一致性，無法推算完整對局勝率。

## 安裝與觀察

已使用 Windows、Python 3.12 和 NVIDIA CUDA 環境測試。使用符合本機驅動的 PyTorch 版本，開發環境使用 torch 2.11.0 和 torchvision 0.26.0 的 cu128 版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover
python -X utf8 pc_tft_fly_v3_yolo.py --device cuda --observe-only
```

如已安裝 CPU 版的 ONNX Runtime，請確認同一環境中的 GPU 版可載入 CUDAExecutionProvider。使用 `--device cpu` 可在無 CUDA 的環境診斷。程式會優先讀取專案下的 `.cuda`、`.onnx_gpu` 及 `.deps`。

另開終端執行 `python -X utf8 tft_flylock_ui.py --device cuda`，瀏覽 [本機儀表板](http://127.0.0.1:8765/)。觀察模式停用鍵鼠接管。一般連戰腳本會控制滑鼠、鍵盤及配對，只在允許自動操作的環境使用。`Start-Normal.ps1 -CheckOnly` 僅檢查視窗和程序，F6 停止接管，F9 結束代理。

## 模組與資料

| 檔案 | 用途 |
|---|---|
| `pc_tft_fly_v3_yolo.py` | 對局主程式與果蠅決策 |
| `tft_board.py`、`tft_recycle.py` | 備戰席、站位、組件合成與賣棋回收驗證 |
| `tft_auto_queue.py`、`tft_carousel.py`、`tft_orbs.py` | 大廳、選秀與拾取 |
| `runs/tft_yolo/weights/best.pt` | YOLO 物件辨識權重 |
| `choko_s19_source.json`、`choko_meta.json` | S19 對局所需資料與 30 套分組攻略 |
| [棋子與推薦裝備](models/items/champions.csv) | 每個定位各列一行，含費用、射程、人口、羈絆代號與前三件推薦裝備 |
| [配裝訓練報告](models/items/report.json) | 資料摘要、驗證組、基準分數與缺少資料的棋子 |

攻略欄位取自[巧克力 S19 資料](https://www.chokomkp.com/data/s19/site-data.json)。來源內容可能更新，請保留要重現的快照。

視覺模型使用 [Ultralytics](https://github.com/ultralytics/ultralytics) 與 [tft-fly v1](https://universe.roboflow.com/lanpas-workspace/tft-fly/dataset/1)。重新訓練需要將授權資料置於 `tft_yolo_dataset` 後執行 `python train_tft_yolo.py --device cuda`。原始截圖、完整資料集、個人日誌、第三方網站程式及本機套件不納入儲存庫。缺少本機截圖或晶球訓練樣本時，四項相關測試會跳過。

## 配裝訓練與驗證

完整自主連戰使用本機配裝學生，首次可從已校驗的 `models/items/rankings.json` 建立。一般場只讀取評分，選擇可用候選中分數最高的方案。積分場保留原本的抽樣與完賽學習流程。已有學生存檔時優先使用，校驗失敗則回到原有配裝流程。中途接管及基準模式不更新學生。模型評估 36 件成裝，實際操作仍受畫面辨識與可用合成配方限制。

S19 19.2 快照有 94 位棋子，其中 88 位有本版配裝資料。銳空只有 19.1 資料，法洛士、卡蜜兒、睿娜妲．格萊斯克、煞蜜拉與索娜只有模型推估。代理會略過這六位的模型分數。攻略時間或版本與模型不符時，代理會沿用原有規則。

如需從完整攻略重新訓練，請在專案根目錄執行下列指令。原始快照的 SHA-256 記錄在訓練報告中。

```powershell
python -X utf8 train_tft_items.py --device cuda --output reports/items-candidate
python -X utf8 -m unittest discover
```

訓練使用棋子身分、費用、射程、人口、解鎖條件、羈絆與定位。依攻略的推薦、樣本量、排名與名次變化計算各裝備權重，去除同棋子同定位的重複分布。模型分數佔 65%，同棋子同定位的平均分布佔 35%。缺少該組資料時只採模型推估。驗證後以全部 672 筆樣本重新訓練並儲存 `weights.npz`。

以陣容主力棋子分組，保留 10 組共 132 筆驗證，其他 540 筆用於訓練。其他位置的棋子可跨組出現。模型前三名含攻略權重最高裝備的比例為 70.45%，同棋子同定位平均法為 69.70%，相差一筆。這項測試衡量與攻略的一致性，尚未驗證對實戰勝率的影響。
