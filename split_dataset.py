from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

ROOT = Path(r"D:\Brain-Tumor-Dataset")
ORIG_TRAIN = ROOT / "Training"
ORIG_TEST = ROOT / "Testing"

NEW_TRAIN = ROOT / "train"
NEW_VAL   = ROOT / "val"
NEW_TEST  = ROOT / "test"

def copy_files(file_paths, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in file_paths:
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

def main():
    assert ORIG_TRAIN.exists(), f"{ORIG_TRAIN} がありません"
    assert ORIG_TEST.exists(), f"{ORIG_TEST} がありません"

    # --- Train → train / val (85:15, stratified) ---
    all_paths = []
    all_labels = []

    class_names = sorted([d.name for d in ORIG_TRAIN.iterdir() if d.is_dir()])
    print("Classes:", class_names)

    for cls_idx, cls in enumerate(class_names):
        cls_dir = ORIG_TRAIN / cls
        for img_path in cls_dir.glob("*.*"):
            all_paths.append(img_path)
            all_labels.append(cls_idx)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=0.15,
        random_state=42,
        stratify=all_labels,
    )

    # コピー
    for path, label in zip(train_paths, train_labels):
        cls = class_names[label]
        dst_dir = NEW_TRAIN / cls
        copy_files([path], dst_dir)

    for path, label in zip(val_paths, val_labels):
        cls = class_names[label]
        dst_dir = NEW_VAL / cls
        copy_files([path], dst_dir)

    # --- Testing → test (そのままコピー) ---
    for cls in class_names:
        src_dir = ORIG_TEST / cls
        dst_dir = NEW_TEST / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img_path in src_dir.glob("*.*"):
            dst = dst_dir / img_path.name
            if not dst.exists():
                shutil.copy2(img_path, dst)

    print("Done. train / val / test を作成しました。")

if __name__ == "__main__":
    main()
