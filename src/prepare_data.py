import os, shutil, random, json, yaml

base = "/content/drive/MyDrive/CV/coursework/data"
split_base = "/content/drive/MyDrive/CV/coursework/data_split"

if os.path.exists(split_base):
    shutil.rmtree(split_base)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(split_base, "images", split), exist_ok=True)
    os.makedirs(os.path.join(split_base, "labels", split), exist_ok=True)

random.seed(42)

img_dir = os.path.join(base, "images", "part_00")
lbl_dir = os.path.join(base, "labels", "part_00")

valid_pairs = []
for f in os.listdir(img_dir):
    name, ext = os.path.splitext(f)
    img_path = os.path.join(img_dir, f)
    lbl_path = os.path.join(lbl_dir, name + ".txt")
    if os.path.exists(lbl_path):
        valid_pairs.append((img_path, lbl_path))

print(f"Валидных пар в part_00: {len(valid_pairs)}")

random.shuffle(valid_pairs)
pairs = valid_pairs[:4000]

n = len(pairs)
n_train = int(n * 0.70)
n_val = int(n * 0.15)
n_test = n - n_train - n_val

train_pairs = pairs[:n_train]
val_pairs = pairs[n_train : n_train + n_val]
test_pairs = pairs[n_train + n_val :]

print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")

for split_name, split_pairs in [
    ("train", train_pairs),
    ("val", val_pairs),
    ("test", test_pairs),
]:
    for img_path, lbl_path in split_pairs:
        shutil.copy(
            img_path,
            os.path.join(split_base, "images", split_name, os.path.basename(img_path)),
        )
        shutil.copy(
            lbl_path,
            os.path.join(split_base, "labels", split_name, os.path.basename(lbl_path)),
        )

print("Копирование завершено")
