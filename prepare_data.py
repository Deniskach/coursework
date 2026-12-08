import os
import shutil
import random
import json
import yaml
from pathlib import Path

# --- НАСТРОЙКИ ---
BASE_DIR = Path("russian-road-signs")
SPLIT_DIR = Path("data_split")
NUM_IMAGES = 4000
SEED = 42
HF_REPO = "Dognellaf/russian-road-signs"


def download_data():
    """Скачивает только нужную часть датасета, если её нет."""
    if (BASE_DIR / "images" / "part_00").exists():
        print("Датасет уже скачан, пропускаем загрузку.")
        return

    print("Скачиваем датасет с Hugging Face (это может занять время)...")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        local_dir=BASE_DIR,
        allow_patterns=["images/part_00/*", "labels/part_00/*", "classes.txt"],
    )
    print("Скачивание завершено.")


def main():
    # 1. Скачиваем данные
    download_data()

    # 2. Разбиваем
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    for split in ["train", "val", "test"]:
        (SPLIT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (SPLIT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    img_dir = BASE_DIR / "images" / "part_00"
    lbl_dir = BASE_DIR / "labels" / "part_00"

    valid_pairs = []
    if img_dir.exists():
        for f in os.listdir(img_dir):
            name, ext = os.path.splitext(f)
            img_path = img_dir / f
            lbl_path = lbl_dir / f"{name}.txt"
            if lbl_path.exists():
                valid_pairs.append((img_path, lbl_path))

    random.shuffle(valid_pairs)
    pairs = valid_pairs[:NUM_IMAGES]

    n = len(pairs)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]

    for split_name, split_pairs in [
        ("train", train_pairs),
        ("val", val_pairs),
        ("test", test_pairs),
    ]:
        for img_path, lbl_path in split_pairs:
            shutil.copy(img_path, SPLIT_DIR / "images" / split_name / img_path.name)
            shutil.copy(lbl_path, SPLIT_DIR / "labels" / split_name / lbl_path.name)

    # 3. Сохраняем data.yaml
    classes_file = BASE_DIR / "classes.txt"
    if classes_file.exists():
        with open(classes_file, "r") as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]
    else:
        classes = [str(i) for i in range(90)]

    data = {
        "path": str(SPLIT_DIR.absolute()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": classes,
    }
    with open(SPLIT_DIR / "data.yaml", "w") as f:
        yaml.dump(data, f, sort_keys=False)

    print(
        f"Готово! Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}"
    )
    print(f"Файл data.yaml создан в {SPLIT_DIR}")


if __name__ == "__main__":
    main()
