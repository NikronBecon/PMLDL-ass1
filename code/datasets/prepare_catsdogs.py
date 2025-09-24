from pathlib import Path
import argparse
import random
import shutil
from typing import List, Dict

CLASSES = ["cat", "dog"]
EXTS = [".jpg", ".jpeg", ".png"]

def list_images(dir_path: Path) -> List[Path]:
    files: List[Path] = []
    for ext in EXTS:
        files.extend(dir_path.rglob(f"*{ext}"))
        files.extend(dir_path.rglob(f"*{ext.upper()}"))
    # Убираем дубликаты и сортируем для детерминизма
    return sorted(set(files))

def copy_files(files: List[Path], dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, dst_dir / src.name)
    return len(files)

def main():
    ap = argparse.ArgumentParser(
        description="Split raw cats/dogs images into processed train/val folders."
    )
    ap.add_argument("--val-size", type=float, default=0.2,
                    help="Доля изображений в валидации (0..1). По умолчанию 0.2")
    ap.add_argument("--seed", type=int, default=42,
                    help="Зерно случайности для воспроизводимости. По умолчанию 42")
    ap.add_argument("--raw-root", type=str, default=None,
                    help="Путь к raw-данным (по умолчанию: <repo>/data/raw/catsdogs)")
    ap.add_argument("--processed-root", type=str, default=None,
                    help="Путь для processed (по умолчанию: <repo>/data/processed/catsdogs)")
    args = ap.parse_args()

    # Корень репозитория = на уровень выше папки code/
    repo_root = Path(__file__).resolve().parents[2]
    raw_root = Path(args.raw_root) if args.raw_root else repo_root / "data" / "raw" / "catsdogs"
    out_root = Path(args.processed_root) if args.processed_root else repo_root / "data" / "processed" / "catsdogs"

    # Проверки наличия сырых данных
    for cls in CLASSES:
        cls_dir = raw_root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Отсутствует папка с сырыми данными: {cls_dir}. "
                f"Ожидается структура data/raw/catsdogs/{{cat,dog}}"
            )

    random.seed(args.seed)

    # Собираем списки файлов по классам
    files_by_class: Dict[str, List[Path]] = {}
    for cls in CLASSES:
        files = list_images(raw_root / cls)
        if not files:
            raise RuntimeError(f"В {raw_root/cls} не найдено изображений с расширениями {EXTS}")
        random.shuffle(files)
        files_by_class[cls] = files

    # Сплитим и копируем
    totals = {}
    for cls, files in files_by_class.items():
        n_total = len(files)
        n_val = int(n_total * args.val_size)
        val_files = files[:n_val]
        train_files = files[n_val:]

        n_train = copy_files(train_files, out_root / "train" / cls)
        n_val_c = copy_files(val_files, out_root / "val" / cls)

        totals[cls] = {"train": n_train, "val": n_val_c, "total": n_total}

    # Отчёт
    print(f"Processed split created at: {out_root}")
    for cls in CLASSES:
        t = totals[cls]
        print(f"  {cls:>3}: train={t['train']:5d} | val={t['val']:5d} | total={t['total']:5d}")
    print("Done.")

if __name__ == "__main__":
    main()
