from pathlib import Path
from datasets import load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # корень репозитория
OUT = ROOT / "data" / "raw" / "catsdogs"
(OUT / "cat").mkdir(parents=True, exist_ok=True)
(OUT / "dog").mkdir(parents=True, exist_ok=True)

# Загружаем датасет
ds = load_dataset("microsoft/cats_vs_dogs")  # один сплит 'train'

# Счётчики
idx = {"cat": 0, "dog": 0}

for row in ds["train"]:
    img: Image.Image = row["image"]   # уже PIL Image
    label = row["labels"]             # 0=cat, 1=dog
    cls = "dog" if int(label) == 1 else "cat"

    out_path = OUT / cls / f"hf_{cls}_{idx[cls]:06d}.jpg"
    img.save(out_path, format="JPEG")
    idx[cls] += 1

print("Done. Saved counts:", idx, "to", OUT)
