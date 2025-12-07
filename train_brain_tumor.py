import argparse
from pathlib import Path
import random
import os
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import pandas as pd
from tqdm import tqdm
from imblearn.over_sampling import RandomOverSampler
import timm


# --------------------
# Utils
# --------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------
# Focal Loss
# --------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)  # (N,)
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


# --------------------
# ECE
# --------------------
def compute_ece(probs, labels, n_bins=15):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)

    ece = 0.0
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    for i in range(n_bins):
        start = bin_boundaries[i]
        end = bin_boundaries[i + 1]
        in_bin = (confidences > start) & (confidences <= end)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            acc_in_bin = (predictions[in_bin] == labels[in_bin]).mean()
            avg_conf_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return ece


# --------------------
# モデル定義
# --------------------
def create_model(model_name: str, num_classes: int = 4):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=num_classes)
    elif model_name == "vit_tiny":
        model = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return model


# --------------------
# データローダ
# --------------------
def get_dataloaders(root_dir: Path, batch_size: int, imbalance_mode: str):
    train_dir = root_dir / "train"
    val_dir = root_dir / "val"
    test_dir = root_dir / "test"

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # ---- Train 用 augmentation（MRI 用：軽め） ----
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1)
        ),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # ---- Val/Test は augmentation なし ----
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tf = val_tf

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds   = datasets.ImageFolder(val_dir, transform=val_tf)
    test_ds  = datasets.ImageFolder(test_dir, transform=test_tf)

    # RandomOversampler（ce_ros のとき）
    if imbalance_mode == "ce_ros":
        y = np.array(train_ds.targets)
        X = np.arange(len(y)).reshape(-1, 1)
        ros = RandomOverSampler(random_state=0)
        X_res, y_res = ros.fit_resample(X, y)
        indices_resampled = X_res.squeeze()
        train_ds = Subset(train_ds, indices_resampled)
        print("RandomOversampler: from", len(y), "to", len(indices_resampled))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader, train_ds


# --------------------
# class weight
# --------------------
def get_class_weights(train_ds):
    if isinstance(train_ds, Subset):
        targets = [train_ds.dataset.targets[i] for i in train_ds.indices]
    else:
        targets = train_ds.targets
    counter = Counter(targets)
    num_classes = len(counter)
    counts = np.array([counter[i] for i in range(num_classes)], dtype=float)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


# --------------------
# 1 エポック学習
# --------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []
    softmax = nn.Softmax(dim=1)

    for imgs, labels in tqdm(loader, leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        probs = softmax(outputs).detach().cpu().numpy()
        preds = outputs.argmax(dim=1).detach().cpu().numpy()
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    epoch_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return epoch_loss, acc, macro_f1


# --------------------
# 評価
# --------------------
def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            probs = softmax(outputs).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    try:
        macro_auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except ValueError:
        macro_auc = np.nan

    cm = confusion_matrix(all_labels, all_preds)
    num_classes = cm.shape[0]
    sensitivities = []
    specificities = []
    for i in range(num_classes):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - TP - FN - FP
        sens = TP / (TP + FN) if (TP + FN) > 0 else np.nan
        spec = TN / (TN + FP) if (TN + FP) > 0 else np.nan
        sensitivities.append(sens)
        specificities.append(spec)

    ece = compute_ece(all_probs, all_labels, n_bins=15)

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "ece": ece,
        "cm": cm,
        "sensitivities": sensitivities,
        "specificities": specificities,
        "probs": all_probs,
        "labels": all_labels,
    }


# --------------------
# メイン実験
# --------------------
def run_experiment(
    data_root: Path,
    model_name: str,
    imbalance_mode: str,
    run_id: int,
    lr: float = 1e-4,
    batch_size: int = 32,
    num_epochs: int = 30,
    patience: int = 5,
    out_dir: Path = Path("results"),
):
    print(f"=== Model: {model_name}, Imbalance: {imbalance_mode}, Run: {run_id} ===")

    set_seed(42 + run_id)
    device = get_device()
    print("Device:", device)

    train_loader, val_loader, test_loader, train_ds = get_dataloaders(
        data_root, batch_size, imbalance_mode
    )

    class_weights = get_class_weights(train_ds).to(device)
    model = create_model(model_name, num_classes=4).to(device)

    if imbalance_mode == "ce":
        criterion = nn.CrossEntropyLoss()
    elif imbalance_mode == "ce_weight":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    elif imbalance_mode == "focal":
        criterion = FocalLoss(gamma=2.0, weight=None)
    elif imbalance_mode == "ce_ros":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    patience_counter = 0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        print(f"Epoch {epoch}/{num_epochs}")
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_stats = evaluate(model, val_loader, device)
        val_f1 = val_stats["macro_f1"]

        print(
            f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f} "
            f"| Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_stats = evaluate(model, test_loader, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"best_{model_name}_{imbalance_mode}_run{run_id}.pth"
    torch.save(model.state_dict(), model_path)

    num_classes = len(test_stats["sensitivities"])
    metrics = {
        "model": model_name,
        "imbalance": imbalance_mode,
        "run": run_id,
        "acc": test_stats["acc"],
        "macro_f1": test_stats["macro_f1"],
        "macro_auc": test_stats["macro_auc"],
        "ece": test_stats["ece"],
    }
    for i in range(num_classes):
        metrics[f"class{i}_sens"] = test_stats["sensitivities"][i]
        metrics[f"class{i}_spec"] = test_stats["specificities"][i]

    np.save(out_dir / f"cm_{model_name}_{imbalance_mode}_run{run_id}.npy", test_stats["cm"])
    np.save(out_dir / f"probs_{model_name}_{imbalance_mode}_run{run_id}.npy", test_stats["probs"])
    np.save(out_dir / f"labels_{model_name}_{imbalance_mode}_run{run_id}.npy", test_stats["labels"])

    return metrics


# --------------------
# main
# --------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=r"D:\Brain-Tumor-Dataset")
    parser.add_argument("--model", type=str, choices=["resnet18", "efficientnet_b0", "vit_tiny"])
    parser.add_argument("--imbalance", type=str, choices=["ce", "ce_weight", "focal", "ce_ros"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    all_metrics = []
    for run in range(args.runs):
        m = run_experiment(
            data_root=data_root,
            model_name=args.model,
            imbalance_mode=args.imbalance,
            run_id=run,
            out_dir=out_dir,
        )
        all_metrics.append(m)

    df = pd.DataFrame(all_metrics)
    csv_path = out_dir / f"metrics_{args.model}_{args.imbalance}.csv"
    df.to_csv(csv_path, index=False)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
