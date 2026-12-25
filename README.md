# 草書單字辨識 API

上傳一張已裁切的單字圖片，取得 985 類中的前五名。使用本機可信的 best.pt，沿用 predict_summary.py 的 Ultralytics 分類流程，省略掃描資料夾與產生報表的步驟。

## 從 GitHub 下載後啟動

這份程式碼不含研究權重、資料集或本機設定。若沒有權重，可啟動服務並執行錯誤處理測試。實際辨識需要相容且可信的 985 類 Ultralytics 分類權重。

在 Windows PowerShell 使用 Python 3.10 建立獨立環境。將範例路徑改成自己的檔案位置。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-full.txt
$env:CURSIVE_MODEL = "模型資料夾\best.pt"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

在第二個 PowerShell 執行以下指令。若未設定 CURSIVE_IMAGE，會略過真實推論測試。測試圖的父資料夾名稱須為預期的第一名代碼。

```powershell
$env:CURSIVE_IMAGE = "測試資料夾\cw0000\sample.jpg"
$env:CURSIVE_MODEL = "模型資料夾\best.pt"
.\.venv\Scripts\python.exe -m unittest -v
curl.exe -F "file=@$env:CURSIVE_IMAGE" http://127.0.0.1:8000/predict
```

## 原開發環境啟動方式（已備有 local.ps1）

在 cursive-api 資料夾開啟 PowerShell。已安裝專案依賴，直接執行以下兩行。第一行最前面的點和空格都要保留。

```powershell
. .\local.ps1
& $python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

local.ps1 設定目前終端機的 Python、依賴、權重和範例圖片路徑。服務啟動時載入一次權重，按 Ctrl+C 停止。若路徑改變，更新 local.ps1 後重新執行兩行。只載入自己信任的 .pt。因 Ultralytics 會移除路徑內的單引號，遇到這類路徑時會暫存權重副本，載入完即清除。

本機使用 yolov11_cuda 的 Python 3.10.19、PyTorch、OpenCV、NumPy 和 Ultralytics。requirements.txt 僅列額外 API 與測試依賴。若 .deps 不存在，先載入 local.ps1，再執行 `& $python -m pip install --target .deps -r requirements.txt`。local.ps1 和研究材料不納入 Git。其他電腦需自行設定 Python、PYTHONPATH、CURSIVE_MODEL 和 CURSIVE_IMAGE，測試圖需放在以真實類別代碼命名的資料夾內。

## 上傳一張圖

開啟 http://127.0.0.1:8000/docs，展開 POST /predict，按 Try it out，選取單字 JPG 或 PNG，按 Execute。也可在同一資料夾開第二個 PowerShell，直接送出本機測試圖。

```powershell
. .\local.ps1
curl.exe -F "file=@$env:CURSIVE_IMAGE" http://127.0.0.1:8000/predict
```

HTTP 200 回傳 JSON。top1 是第一名，top5 是包含第一名的五筆候選，依信心分數遞減。實測 top1 如下。

```json
{"index": 0, "label": "cw0000", "confidence": 0.9999768733978271}
```

index 是模型內部索引，label 是權重內建代碼，例如索引 41 對應 cw0049。尚無已確認的漢字對照表，不能直接由數字推算漢字。confidence 是這次預測的分數，無法代表整體準確率。

## 流程與限制

FastAPI 接收 multipart/form-data 的 file 欄位 → OpenCV 將位元組解碼為 BGR 影像 → Ultralytics 依分類流程縮放、裁切至 224×224 並轉成張量 → CPU 推論 → 取出前五名並轉為 JSON。程式不保存上傳圖片或預測報表。

只支援單字分類，沒有整頁切字、定位框或未知字拒答。即使輸入一般照片也可能得到高分。僅供本機使用，8 MiB 限制在解析上傳後檢查，未做公開服務的資源防護。

## 已驗證

載入 local.ps1 後執行 `& $python -m unittest -v` 可重跑兩組測試。

- 真實測試圖 cw0000_affine+1.jpg 在 CPU 得到 cw0000。API 與相同權重直接讀檔推論的前五名順序一致，分數比較至小數點後五位通過。另以 Uvicorn 實測 GET /docs、POST /predict 均回傳 200。
- 偽裝成 JPG 的文字與空檔回傳 400，超過 8 MiB 回傳 413，缺少 file 回傳 422。以不存在的權重路徑啟動後，上傳有效圖片回傳 503，修正路徑後須重啟。損毀或不相容的權重可能直接造成啟動失敗。
- 僅驗證一張圖片與介面行為，未重跑研究評估、GPU、ONNX 或 TorchScript。舊報表同圖的候選順序有差異，尚未確認當時是否使用相同權重。

