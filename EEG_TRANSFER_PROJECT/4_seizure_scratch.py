# 4_seizure_scratch.py
# 5-fold from-scratch training on SEIZURE data (control experiment)

import pickle
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from core.trainer import train_job

print("Loading data...")
data = pickle.load(open("data/data.pkl", "rb"))

X = data["X_seizure"]
y = data["y_seizure"]
groups = data["seizure_groups"]

print(f"Seizure data: {X.shape} | Positive rate: {y.mean():.3f}")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results_folder = Path("results/4_seizure_scratch")
results_folder.mkdir(parents=True, exist_ok=True)

print("\nStarting 5-fold FROM SCRATCH training on Seizure data...\n")

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), 1):
    print(f"="*60)
    print(f"  SEIZURE FROM SCRATCH - FOLD {fold}/5")
    print(f"="*60)

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    train_job(
        X_tr=X_train,
        y_tr=y_train,
        X_val=X_val,
        y_val=y_val,
        folder=f"results/4_seizure_scratch/fold_{fold}",
        name=f"seizure_scratch_fold_{fold}",
        model_name="transformer_eeg",
        pretrained=None,           # ← FROM SCRATCH
        epochs=15,
        lr=5e-4                    # same as transfer (fair comparison)
    )

print("Seizure from-scratch training completed!")
print(f"Results: results/4_seizure_scratch/")