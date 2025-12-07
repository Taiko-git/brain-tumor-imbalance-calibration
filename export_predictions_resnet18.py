import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pathlib import Path
import pandas as pd


def get_resnet18(num_classes=4):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def main():
    # ===== パス設定 =====
    data_root = Path(r"D:\Brain-Tumor-Dataset")
    test_dir = data_root / "test"
    results_dir = data_root / "results"

    # results 直下から "resnet18_ce_ros" を含む pth を自動で探す
    pattern = "*resnet18_ce_ros*.pth"
    ckpt_candidates = list(results_dir.glob(pattern))

    if not ckpt_candidates:
        raise FileNotFoundError(
            f"No checkpoint found under {results_dir} matching pattern {pattern}.\n"
            f"Please check the exact filename in the 'results' folder."
        )

    ckpt_path = ckpt_candidates[0]
    print(f"Using checkpoint: {ckpt_path}")

    # ===== データセット =====
    input_size = 224
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5]),
    ])

    test_dataset = datasets.ImageFolder(root=str(test_dir), transform=transform)

    # ★ multiprocess エラー回避のため num_workers=0 にしておきます
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    class_names = test_dataset.classes
    print("Classes:", class_names)

    # ===== モデル読み込み =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet18(num_classes=len(class_names))
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    softmax = nn.Softmax(dim=1)

    # ===== 予測ループ =====
    records = []
    all_samples = test_dataset.samples  # list of (path, label)

    idx = 0
    with torch.no_grad():
        for images, labels in test_loader:
            batch_size = images.size(0)
            images = images.to(device)
            outputs = model(images)
            probs = softmax(outputs).cpu().numpy()
            preds = probs.argmax(axis=1)
            labels = labels.numpy()

            for i in range(batch_size):
                path, true_label = all_samples[idx]
                rec = {
                    "path": path,
                    "label": int(true_label),
                    "pred": int(preds[i]),
                }
                for c, cname in enumerate(class_names):
                    rec[f"prob_{cname}"] = float(probs[i, c])
                records.append(rec)
                idx += 1

    df = pd.DataFrame.from_records(records)
    out_csv = data_root / "resnet18_ce_ros_test_predictions.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved predictions to: {out_csv}")


if __name__ == "__main__":
    main()
