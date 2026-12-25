import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile

from inference import classify, load_model


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model(Path(os.getenv("CURSIVE_MODEL", "best.pt")))
    yield
    app.state.model = None


app = FastAPI(title="草書單字分類", lifespan=lifespan)
LIMIT = 8 * 1024 * 1024


@app.post("/predict")
def predict(file: UploadFile):
    data = file.file.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(413, "圖片超過 8 MiB")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, "無法解碼圖片")
    if app.state.model is None:
        raise HTTPException(503, "找不到模型權重，請檢查 CURSIVE_MODEL 後重啟")
    top5 = classify(app.state.model, image)
    return {"top1": top5[0], "top5": top5}
