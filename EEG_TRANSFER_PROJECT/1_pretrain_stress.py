# 1_pretrain_stress.py
import pickle
from core.trainer import train_job

data = pickle.load(open("data/data.pkl", "rb"))
X, y = data["X_stress"], data["y_stress"]

train_job(
    X_tr=X, y_tr=y, X_val=X, y_val=y,
    folder="results/1_pretrain",
    name="stress_pretrain",
    model_name="transformer_eeg",
    epochs=15, lr=2e-4
)