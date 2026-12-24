# TFT 果蠅代理

Windows 上的獨立版 TFT 畫面辨識與決策專案。YOLO 偵測物件，RapidOCR 讀取商店和對局資訊，代理依照棋盤、攻略與經濟狀態做決策。視覺模型針對繁體中文介面校準，其他解析度或介面版本仍須驗證。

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
| `models/vision/best.pt` | 可攜版 YOLO 權重。優先使用本機 `runs/tft_yolo/weights/best.pt` |
| `models/guide.json`、`choko_meta.json` | S19 對局所需資料與 30 套分組攻略 |

攻略欄位取自[巧克力 S19 資料](https://www.chokomkp.com/data/s19/site-data.json)。如需重建，先執行 `python sync_choko_meta.py --save-source choko_s19_source.json`，再執行 `python export_guide.py`。來源內容可能更新，請保留要重現的快照。

視覺模型使用 [Ultralytics](https://github.com/ultralytics/ultralytics) 與 [tft-fly v1](https://universe.roboflow.com/lanpas-workspace/tft-fly/dataset/1)。重新訓練需要將授權資料置於 `tft_yolo_dataset` 後執行 `python train_tft_yolo.py --device cuda`。原始截圖、完整資料集、個人日誌、第三方網站程式及本機套件不納入儲存庫。缺少本機截圖或晶球訓練樣本時，四項相關測試會跳過。
