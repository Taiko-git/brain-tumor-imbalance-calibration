import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def get_resnet18(num_classes=4):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def main():
    data_root = Path(r"D:\Brain-Tumor-Dataset")
    results_dir = data_root / "results"

    # ===== checkpoint を自動で探す =====
    pattern = "*resnet18_ce_ros*.pth"
    ckpt_candidates = list(results_dir.glob(pattern))
    if not ckpt_candidates:
        raise FileNotFoundError(
            f"No checkpoint found under {results_dir} matching {pattern}"
        )
    ckpt_path = ckpt_candidates[0]
    print("Using checkpoint:", ckpt_path)

    # ===== クラス名は test フォルダのサブディレクトリから取得 =====
    from torchvision import datasets
    test_dir = data_root / "test"
    dummy_ds = datasets.ImageFolder(str(test_dir))
    class_names = dummy_ds.classes  # 例: ['glioma', 'meningioma', 'notumor', 'pituitary']
    num_classes = len(class_names)
    print("Classes:", class_names)

    # ===== モデル準備 =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet18(num_classes=num_classes)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # 最後の畳み込みブロックを Grad-CAM のターゲットにする
    target_layer = model.layer4[-1]

    cam = GradCAM(
        model=model,
        target_layers=[target_layer]
    )

    # ===== 前処理 =====
    input_size = 224
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5]),
    ])

    # ===== 例として選んだ画像のリストを読む =====
    csv_path = data_root / "gradcam_examples.csv"
    df = pd.read_csv(csv_path)
    if "path" not in df.columns:
        raise ValueError("gradcam_examples.csv に 'path' 列が必要です。")

    out_dir = data_root / "gradcam_outputs"
    out_dir.mkdir(exist_ok=True)
    print("Saving Grad-CAM images to:", out_dir)

    for idx, row in df.iterrows():
        img_path = Path(row["path"])
        if not img_path.exists():
            print(f"[WARN] Not found: {img_path}")
            continue

        # 元画像を読み込み（RGB, [0,1] の numpy）
        pil_img = Image.open(img_path).convert("RGB")

        # ★ Grad-CAM と同じ 224×224 にリサイズ
        pil_img_resized = pil_img.resize((input_size, input_size))

        # show_cam_on_image 用（[0,1] の numpy）
        rgb_img = np.array(pil_img_resized).astype(np.float32) / 255.0

        # モデル入力も同じリサイズ画像を使う
        input_tensor = transform(pil_img_resized).unsqueeze(0).to(device)

        # まずモデルの予測クラスを取得
        with torch.no_grad():
            logits = model(input_tensor)
            pred_class = int(logits.argmax(dim=1).item())

        pred_name = class_names[pred_class]
        print(f"[{idx}] {img_path.name} -> predicted as {pred_name} (class {pred_class})")

        # その予測クラスをターゲットとして Grad-CAM を計算
        targets = [ClassifierOutputTarget(pred_class)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]  # [H,W]

        visualization = show_cam_on_image(
            rgb_img,
            grayscale_cam,
            use_rgb=True
        )

        out_name = f"gradcam_{idx}_{pred_name}_{img_path.stem}.png"
        out_path = out_dir / out_name

        from PIL import Image as PILImage
        PILImage.fromarray(visualization).save(out_path)
        print("  saved ->", out_path)


if __name__ == "__main__":
    main()
