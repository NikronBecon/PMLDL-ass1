from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Dict
import io
import json

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[2]
MODELS_DIR = ROOT / "models"

MODEL_PATH = MODELS_DIR / "model.pth"
CLASS_PATH = MODELS_DIR / "class_names.json"

# ---- та же архитектура, что в train.py ----
class TinyMinCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        return self.head(x)

# ---- загрузка артефактов ----
if not (MODEL_PATH.exists() and CLASS_PATH.exists()):
    raise RuntimeError("Model artifacts not found. Train first: `python code/models/train.py`")

ckpt = torch.load(MODEL_PATH, map_location="cpu")
class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))
img_size = int(ckpt.get("img_size", 64))  # по умолчанию 64 для нашей TinyMinCNN
arch = ckpt.get("arch", "TinyMinCNN")

model = TinyMinCNN(num_classes=len(class_names))
model.load_state_dict(ckpt["state_dict"], strict=True)
model.eval()

# тот же препроцесс, что в train: Resize + ToTensor (без ImageNet-нормализации)
preprocess = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

# ---- FastAPI ----
app = FastAPI(title="Cats vs Dogs API (TinyMinCNN)", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

class PredictResponse(BaseModel):
    predicted_index: int
    predicted_label: str
    probabilities: Dict[str, float]

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/model/metadata")
async def metadata():
    return {"classes": class_names, "img_size": img_size, "arch": arch}

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    x = preprocess(image).unsqueeze(0)
    with torch.inference_mode():
        logits = model(x)
        probs_t = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs_t).item())
    probs = probs_t.tolist()
    return PredictResponse(
        predicted_index=pred_idx,
        predicted_label=class_names[pred_idx],
        probabilities={class_names[i]: float(p) for i, p in enumerate(probs)},
    )
