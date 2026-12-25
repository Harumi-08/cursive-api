# 草書單字辨識 API · Cursive Character Recognition

用一個 `POST /predict` 請求，把一張裁切好的草書單字圖轉成 **985 類中的前五名候選**。呼叫端只需要能傳送圖片、讀取 JSON。

我的碩士研究涵蓋草書資料集建置、模型訓練與跨資料集評估。研究時，我用批次程式掃描整個資料夾並輸出報表。這個專案保留原本的分類流程，改成每次處理一張圖，並用測試確認從 HTTP 上傳與直接讀檔得到相同結果。

**Python 3.10 · FastAPI · OpenCV · PyTorch · Ultralytics · CPU**

## 一次真實推論

測試圖 `cw0000_affine+1.jpg` 的標籤是 `cw0000`。以下是本機 CPU 實測的 HTTP 200 回應，分數已四捨五入。

```json
{
  "top1": {"index": 0, "label": "cw0000", "confidence": 0.99997687},
  "top5": [
    {"index": 0,   "label": "cw0000", "confidence": 0.99997687},
    {"index": 41,  "label": "cw0049", "confidence": 0.00000464},
    {"index": 553, "label": "cw0567", "confidence": 0.00000419},
    {"index": 229, "label": "cw0241", "confidence": 0.00000148},
    {"index": 977, "label": "cw1001", "confidence": 0.00000131}
  ]
}
```

第二名的索引是 `41`，類別代碼卻是 `cw0049`。因此 API 從權重內的名稱表查詢 `label`，不能直接替索引補零。尚未核對漢字映射，介面保留原始代碼。單張圖的信心分數也無法代表整體準確率。

## 請求如何處理

| 階段 | 工程決策 |
| --- | --- |
| [服務啟動](main.py) | 每個服務程序載入一次權重，檢查分類任務與類別數，避免每次上傳都重新初始化。 |
| [接收圖片](main.py) | 從 multipart 欄位 `file` 讀取最多 8 MiB 加一個位元組，依實際內容解碼為 BGR 影像。 |
| [模型推論](inference.py) | 沿用研究程式的 224 × 224 分類前處理。以鎖控制共用模型的存取，同一程序一次推論一張。 |
| [回傳與驗證](test_api.py) | 依分數排序，將索引、類別代碼與分數轉為 JSON。測試逐一比對直接推論的前五名與分數。 |

## 在 Windows PowerShell 試跑

儲存庫只提供程式碼，未附研究權重、資料集或範例原圖。**沒有權重也能驗證錯誤處理**。在專案根目錄執行以下指令。

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-full.txt
& $python -m unittest -v
```

未指定 `CURSIVE_IMAGE` 時，真實推論測試會標示為 skipped。若已有相容的 PyTorch、OpenCV、NumPy 與 Ultralytics 環境，可只安裝 [API 與測試依賴](requirements.txt)。

### 使用自己的權重和圖片

將下方路徑換成可信任的 985 類 Ultralytics 分類權重與已知標籤的單字圖。測試會將圖片的父資料夾名稱視為預期類別。

```powershell
$env:CURSIVE_MODEL = ".\models\best.pt"
$env:CURSIVE_IMAGE = ".\samples\cw0000\sample.jpg"
& $python -m unittest -v
& $python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

開啟 [Swagger UI](http://127.0.0.1:8000/docs)，展開 **POST /predict → Try it out**，選取圖片後按 **Execute**。也可在專案根目錄另開 PowerShell 送出請求。

```powershell
curl.exe -F "file=@.\samples\cw0000\sample.jpg" http://127.0.0.1:8000/predict
```

<details>
<summary>原開發環境已備有 local.ps1 時</summary>

```powershell
. .\local.ps1
& $python -m unittest -v
& $python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

此檔只在本機設定解譯器、套件與研究檔案路徑。若權重路徑含單引號，載入時會暫存副本，避開 Ultralytics 移除單引號的行為，載入後自動清除。

</details>

## 失敗案例與測試範圍

將文字檔改名成 JPG 仍會收到 HTTP 400 和 `{"detail":"無法解碼圖片"}`。OpenCV 解碼失敗時，請求會在模型推論前結束。

| 已測情境 | HTTP | 處理方式 |
| --- | --- | --- |
| 有效單字圖與相容權重 | 200 | 讀取 top1 或完整 top5 |
| 空檔或無法解碼 | 400 | 改用有效圖片 |
| 檔案超過 8 MiB | 413 | 縮小圖片 |
| 缺少 file 欄位 | 422 | 檢查表單名稱 |
| 啟動時找不到權重，收到有效圖片 | 503 | 修正 CURSIVE_MODEL 後重啟服務 |

本機以 Uvicorn 驗證過 `GET /docs` 與 `POST /predict`。一張真實圖片的前五名順序與同權重直接讀檔一致，分數通過小數點後五位比對。舊研究報表的部分候選排序不同，尚未確認當時的權重版本。

## 適用範圍

- 輸入須為單字。模型不負責整頁切字、定位或拒絕未知字，非草書圖片也可能得到高分。
- 目前只驗證本機 CPU 路徑。未重新評估整份資料集，也未測試 GPU、ONNX 或 TorchScript。
- 8 MiB 限制在表單解析後才生效。服務僅供本機示範，未做公開部署的流量與解碼資源限制。
