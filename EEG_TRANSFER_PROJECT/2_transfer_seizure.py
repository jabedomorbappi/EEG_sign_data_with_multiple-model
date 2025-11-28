# 2_transfer_seizure.py
# FINAL TRANSFER LEARNING: Stress → Seizure (5-fold)
# Uses the BEST pretrained stress encoder automatically

import pickle
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from core.trainer import train_job

# ==================== LOAD DATA ====================
print("Loading preprocessed data...")
data = pickle.load(open("data/data.pkl", "rb"))

X = data["X_seizure"]
y = data["y_seizure"]
groups = data["seizure_groups"]

# ==================== PATH TO PRETRAINED STRESS MODEL ====================
PRETRAINED_PATH = Path("results/1_pretrain/stress_pretrain_best.pth")

if not PRETRAINED_PATH.exists():
    raise FileNotFoundError(
        f"Pretrained model not found!\n"
        f"Expected: {PRETRAINED_PATH}\n"
        f"Please run 1_pretrain_stress.py first!"
    )

print(f"Found pretrained stress encoder: {PRETRAINED_PATH}")
print(f"Seizure data: {X.shape} | Positive rate: {y.mean():.3f}")

# ==================== 5-FOLD GROUP CV TRANSFER LEARNING ====================
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results_folder = Path("results/2_transfer")
results_folder.mkdir(parents=True, exist_ok=True)

print("\nStarting 5-fold transfer learning (Stress → Seizure)...\n")

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), 1):
    print(f"="*60)
    print(f"  TRANSFER FOLD {fold}/5")
    print(f"="*60)

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    fold_folder = results_folder / f"fold_{fold}"
    
    best_model_path = train_job(
        X_tr=X_train,
        y_tr=y_train,
        X_val=X_val,
        y_val=y_val,
        folder=str(fold_folder),
        name=f"transfer_seizure_fold_{fold}",
        model_name="transformer_eeg",        # uses your modular model
        pretrained=str(PRETRAINED_PATH),     # ← THIS IS THE KEY: loads stress weights
        epochs=12,                           # 10–12 is optimal for transfer
        lr=5e-4                             # higher LR for fast adaptation
    )

    print(f"Fold {fold} completed → Best model: {best_model_path}\n")

print("TRANSFER LEARNING COMPLETED!")
print(f"All results saved in: {results_folder}")
print("\nNow run analysis or ensemble the 5 folds → Nature Neuroscience ready")