# Cats vs Dogs — PMLDL Assignment 1

A compact, fast demo for **binary image classification (cat vs dog)** with:
- **Training:** ultra-light TinyMinCNN (from scratch) — quick on CPU/GPU.
- **API:** FastAPI endpoint (`multipart/form-data` image in → class + probabilities out).
- **UI:** Streamlit app to upload an image and see predictions.
- **Orchestration:** Two Docker containers (API + UI) via `docker compose`.

---

## 1) Project Structure

```
├── code
│   ├── datasets
│   │   └── prepare_catsdogs.py      # raw → processed split (train/val)
│   ├── deployment
│   │   ├── api
│   │   │   ├── Dockerfile
│   │   │   └── main.py              # FastAPI (TinyMinCNN inference)
│   │   └── app
│   │       ├── Dockerfile
│   │       └── main.py              # Streamlit UI
│   └── models
│       └── train.py                 # training script (TinyMinCNN)
├── data
│   ├── raw
│   │   └── catsdogs/{cat,dog}/...   # place downloaded images here
│   └── processed
│       └── catsdogs/{train,val}/{cat,dog}/...
├── models
│   ├── model.pth                    # weights after training
│   └── class_names.json             # ["cat","dog"]
├── services
│   └── airflow
│       ├── dags/train_catsdogs.py   # optional DAG skeleton
│       └── logs/                    # (usually .gitignored)
├── scripts
│   └── fetch_tfds_to_raw.py         # (optional) TFDS → data/raw
└── requirements.txt
```

---

## 2) Environment Setup

If you need to train the model on your own. Otherwise go to step 6.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3) Get the Data (choose ONE)

```bash
# creates data/raw/catsdogs/{cat,dog}
python scripts/download_hf_catsdogs.py
```

---

## 4) Create Train/Val Split

```bash
python code/datasets/prepare_catsdogs.py --val-size 0.2 --seed 42
```

This produces:
```
data/processed/catsdogs/
  ├── train/{cat,dog}/...
  └── val/{cat,dog}/...
```

---

## 5) Train the Model (TinyMinCNN)

```bash
python code/models/train.py
```

Outputs:
```
models/
  ├── model.pth            # {"state_dict","img_size","class_names","arch"}
  └── class_names.json     # ["cat","dog"]
```

> Defaults are tuned for speed: `IMG_SIZE=64`, `EPOCHS≈3`.  
> For even faster runs, set a per-class limit inside `train.py` or reduce epochs.

---

## 6) Run API + UI with Docker

From inside `code/deployment`:

```bash
# if compose warns "version is obsolete", simply remove 'version:' key in docker-compose.yml
docker compose build
docker compose up
```

Open:
- **UI (Streamlit):** http://localhost:8501  
- **API (Swagger):** http://localhost:8000/docs

> Seeing `{"detail":"Not Found"}` at `/`? That’s expected (no root route). Use `/docs`, `/health`, or `/model/metadata`.

---

## 7) API Quick Reference

**Health:**
```bash
curl http://localhost:8000/health
```

**Metadata (classes, image size, arch):**
```bash
curl http://localhost:8000/model/metadata | jq
```

**Predict:**
```bash
curl -X POST http://localhost:8000/predict   -H "Content-Type: multipart/form-data"   -F "file=@/path/to/your_image.jpg" | jq
```

---

## 8) How It Works (Under the Hood)

- **Training (`code/models/train.py`):**
  - Loads `data/processed/catsdogs/{train,val}` via `torchvision.datasets.ImageFolder`.
  - Uses **TinyMinCNN** (3 small conv blocks → global average pool → linear head).
  - Trains for a few epochs; saves the best checkpoint by `val_acc` to `models/model.pth`.
  - Also writes `class_names.json` for the API/UI.

- **API (`code/deployment/api/main.py`):**
  - Rebuilds the same TinyMinCNN architecture.
  - Loads `model.pth` and `class_names.json`.
  - Preprocess: `Resize(img_size) + ToTensor()` (no ImageNet normalization needed).
  - Endpoints: `/health`, `/model/metadata`, `/predict` (multipart image upload).

- **UI (`code/deployment/app/main.py`):**
  - Sidebar field for API URL (defaults to `http://api:8000` inside compose).
  - Loads `/model/metadata`, lets you upload an image, calls `/predict`, shows label + probabilities.

- **Docker Compose:**
  - Two services: `api` and `app`.  
  - API mounts `models/` (volume) so you can retrain without rebuilding the image.  
  - UI talks to `api` over the internal compose network.

---

## 9) Tips & Tuning

- **Faster training:** reduce `EPOCHS`, use a per-class limit, or keep `IMG_SIZE=64`.
- **Better accuracy:** increase `EPOCHS`, raise `IMG_SIZE` (96/128), add augmentations.
- **CPU memory issues:** lower `BATCH_SIZE` (e.g., 32 or 16).
- **GPU:** used automatically if available (`torch.cuda.is_available()`).

---

## 10) Troubleshooting

- **`{"detail":"Not Found"}` at `/`:** use `/docs`, `/health`, `/model/metadata`.
- **`ModuleNotFoundError: code.deployment ...` in API:**
  - Easiest fix: run Uvicorn with `--app-dir /app/code/deployment/api` and `main:app`, **or**
  - Add empty `__init__.py` files to make `code/deployment/api` a valid package.
- **Compose warning `version is obsolete`:** remove the `version:` key from `docker-compose.yml`.
- **`Model artifacts not found`:** run training first; ensure `models/` is mounted into the API container.
- **UI cannot reach API:** in Streamlit sidebar set `API URL` to `http://api:8000` (in Docker) or `http://localhost:8000` (local).

---

