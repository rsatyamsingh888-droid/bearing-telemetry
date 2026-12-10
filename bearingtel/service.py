import time
from collections import deque

import numpy as np
import torch
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from bearingtel.dataset import CLASSES
from bearingtel.model import BearingCNN

WINDOW = 4096
MODEL_DIR = "runs/cnn/final"
RECENT = 10
ALARM_AT = 7

model = BearingCNN()
model.load_state_dict(torch.load(f"{MODEL_DIR}/model.pt"))
model.eval()
saved = np.load(f"{MODEL_DIR}/norm.npz")
MEAN, STD = saved["mean"][0], saved ["std"][0]

history = deque(maxlen=100)
latest_signal = []
DASHBOARD =Path(__file__).parent / "dashboard.html"
app = FastAPI(title="Bearing telemetry")


class Window(BaseModel):
    machine: str
    accelerometer: list[float]
    acoustic: list[float]


@app.post("/windows")
def receive(window: Window):
    if len(window.accelerometer) != WINDOW or len(window.acoustic) != WINDOW:
        raise HTTPException(status_code=422, detail=f"expected {WINDOW} samples per channel")


    x = np.array([window.accelerometer, window.acoustic], dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    global latest_signal
    latest_signal = x[0, ::8].round(2).tolist()
    x = (x - MEAN) / STD

    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x)[None]), dim=1)[0]
    best = int(probs.argmax())

    result = {"time": round(time.time(), 2), "machine": window.machine,
              "prediction": CLASSES[best], "confidence": round(float(probs[best]), 3)}
    history.append(result)
    return result



@app.get("/status")
def status():
    recent = list(history)[-RECENT:]
    if not recent:
        return {"status": "no data yet"}
    damaged = sum(r["prediction"] != "healthy" for r in recent)
    return {"recent_windows": len(recent), "damaged_windows": damaged,
            "alarm": damaged >= ALARM_AT, "latest": recent[-1],
            "signal": latest_signal,
            "timeline": [r["prediction"] for r in history]}

@app.get("/")
def dashboard():
    return FileResponse(DASHBOARD)
