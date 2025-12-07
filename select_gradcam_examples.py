import pandas as pd
from pathlib import Path

data_root = Path(r"D:\Brain-Tumor-Dataset")
csv_path = data_root / "resnet18_ce_ros_test_predictions.csv"

df = pd.read_csv(csv_path)

# prob_◯◯ の列名からクラス名を取得
prob_cols = [c for c in df.columns if c.startswith("prob_")]
class_names = [c.replace("prob_", "") for c in prob_cols]
print("Classes:", class_names)

rows = []

for cname in class_names:
    col = "prob_" + cname

    # そのクラスが真のラベルで、かつ予測もそのクラス（=正解）の行だけに絞る
    class_id = class_names.index(cname)
    sub = df[(df["label"] == class_id) & (df["pred"] == class_id)].copy()

    if sub.empty:
        print(f"[WARN] no correct predictions for class {cname}")
        continue

    # 確信度（そのクラスの確率）で降順ソートして、一番上を代表画像に
    sub = sub.sort_values(col, ascending=False)
    top = sub.iloc[0]

    rows.append({
        "class_name": cname,
        "path": top["path"],
        "prob": top[col],
    })

    print(f"{cname}: {top['path']}  (p={top[col]:.3f})")

out_path = data_root / "gradcam_examples.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print("\nSaved example list to:", out_path)
