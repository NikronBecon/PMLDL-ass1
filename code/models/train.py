#!/usr/bin/env python3
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed" / "catsdogs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# --- Минимальные настройки для скорости ---
IMG_SIZE = 64           # меньше размер -> быстрее
BATCH_SIZE = 64         # крупнее batch на GPU быстрее; на CPU уменьшите при необходимости
EPOCHS = 3              # быстрый прогон; можно 2
LR = 5e-4
WEIGHT_DECAY = 0.0
NUM_WORKERS = 2
LIMIT_PER_CLASS: Optional[int] = None  # например 500 для очень быстрого прогона

# ---- Сверхлёгкая CNN (~60-80k параметров) ----
class TinyMinCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        # 3x64x64 -> 8x32x32
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        # 8x32x32 -> 16x16x16
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        # 16x16x16 -> 32x8x8
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # 32x8x8 -> GAP -> 32
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        return self.head(x)

def count_params(m: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable

def maybe_limit_per_class(dataset: datasets.ImageFolder, limit: Optional[int]) -> Subset | datasets.ImageFolder:
    if not limit:
        return dataset
    # Индексы по классам
    by_class: Dict[int, List[int]] = {c: [] for c in range(len(dataset.classes))}
    for idx, (_, y) in enumerate(dataset.samples):
        if len(by_class[y]) < limit:
            by_class[y].append(idx)
        # Если уже набрали всем классам по limit — стоп
        if all(len(v) >= limit for v in by_class.values()):
            break
    indices = [i for _, idxs in by_class.items() for i in idxs]
    return Subset(dataset, indices)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Простейшие аугментации и преобразования
    train_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),  # нормализация не обязательна для своей маленькой сети
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    assert train_dir.exists() and val_dir.exists(), (
        f"Expect {train_dir} and {val_dir} (run prepare_catsdogs.py)"
    )

    # Датасеты
    base_train = datasets.ImageFolder(train_dir, transform=train_tfms)
    base_val = datasets.ImageFolder(val_dir, transform=val_tfms)
    class_names = base_train.classes

    # (опционально) ограничиваем количество картинок на класс для быстроты
    train_ds = maybe_limit_per_class(base_train, LIMIT_PER_CLASS)
    val_ds = maybe_limit_per_class(base_val, min(LIMIT_PER_CLASS or 10**9, 200))  # валидацию можно тоже подсократить

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = TinyMinCNN(num_classes=len(class_names)).to(device)
    total_p, train_p = count_params(model)
    print(f"TinyMinCNN params: total={total_p:,} | trainable={train_p:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_acc = 0.0
    best_path = MODELS_DIR / "model.pth"

    for epoch in range(EPOCHS):
        # ---- TRAIN ----
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Train {epoch+1}/{EPOCHS}", ncols=0):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # ---- VAL ----
        model.eval()
        v_correct, v_total = 0, 0
        with torch.inference_mode():
            for imgs, labels in tqdm(val_loader, desc=f" Val  {epoch+1}/{EPOCHS}", ncols=0):
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                preds = logits.argmax(dim=1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
        val_acc = v_correct / max(v_total, 1)

        print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} "
              f"| train_acc={train_acc:.3f} | val_acc={val_acc:.3f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(),
                 "class_names": class_names,
                 "img_size": IMG_SIZE,
                 "arch": "TinyMinCNN"},
                best_path,
            )

    (MODELS_DIR / "class_names.json").write_text(json.dumps(class_names), encoding="utf-8")
    print({"best_val_acc": best_acc, "model_path": str(best_path)})
