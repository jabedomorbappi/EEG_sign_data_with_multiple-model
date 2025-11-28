# 3_stress_scratch.py
# 5-fold from-scratch training on STRESS data (control experiment)

import pickle
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from core.trainer import train_job

print("Loading data...")
data = pickle.load(open("data/data.pkl", "rb"))

X = data["X_stress"]
y = data["y_stress"]
groups = data["stress_groups"]

print(f"Stress data: {X.shape} | Positive rate: {y.mean():.3f}")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results_folder = Path("results/3_stress_scratch")
results_folder.mkdir(parents=True, exist_ok=True)

print("\nStarting 5-fold FROM SCRATCH training on Stress data...\n")

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), 1):
    print(f"="*60)
    print(f"  STRESS FROM SCRATCH - FOLD {fold}/5")
    print(f"="*60)

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    train_job(
        X_tr=X_train,
        y_tr=y_train,
        X_val=X_val,
        y_val=y_val,
        folder=f"results/3_stress_scratch/fold_{fold}",
        name=f"stress_scratch_fold_{fold}",
        model_name="transformer_eeg",
        pretrained=None,           # ← FROM SCRATCH
        epochs=15,
        lr=2e-4
    )

print("Stress from-scratch training completed!")
print(f"Results: results/3_stress_scratch/")