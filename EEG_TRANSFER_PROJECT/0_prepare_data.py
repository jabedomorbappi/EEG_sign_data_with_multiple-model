# 0_prepare_data.py


import numpy as np
import xarray as xr
import pickle
from pathlib import Path

# ==================== YOUR CLUSTER PATHS ====================
STRESS_PATH   = "/sc/home/alaa.noor/Merged_EEG/stress_all_30s.nc"
SEIZURE_PATH  = "/sc/projects/sci-arnrich/cogniscan/TUSZ-Bipolar/data/preprocessed_bipolar/windows_time_4ch_30.nc"

# Output location (inside your project)
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = DATA_DIR / "data.pkl"

print("Loading datasets from your cluster...")
print(f"Stress  → {STRESS_PATH}")
print(f"Seizure → {SEIZURE_PATH}")

# Load stress
stress_da = xr.open_dataarray(STRESS_PATH, engine="netcdf4")
X_stress_raw = np.transpose(stress_da.values, (0, 2, 1)).astype(np.float32)   # (N, T, 4)
y_stress = stress_da.coords["weighted_nasa_binary"].values.astype(np.float32)
stress_groups = stress_da.coords["person"].values

# Load seizure
seizure_da = xr.open_dataarray(SEIZURE_PATH, engine="netcdf4")
X_seizure_raw = np.transpose(seizure_da.values, (0, 2, 1)).astype(np.float32)
y_seizure = seizure_da.coords["label"].values.astype(np.float32)
seizure_groups = seizure_da.coords["patient_id"].values

# Global standardization (stress-based → best for transfer)
print("Applying global standardization...")
mean = X_stress_raw.mean(axis=(0, 1), keepdims=True)
std  = X_stress_raw.std(axis=(0, 1), keepdims=True) + 1e-8

X_stress  = (X_stress_raw - mean) / std
X_seizure = (X_seizure_raw - mean) / std

# Save everything
data = {
    "X_stress": X_stress,
    "y_stress": y_stress,
    "stress_groups": stress_groups,
    "X_seizure": X_seizure,
    "y_seizure": y_seizure,
    "seizure_groups": seizure_groups,
    "normalization": {"mean": mean.squeeze(), "std": std.squeeze()}
}

print(f"Saving to {OUTPUT_FILE} ...")
pickle.dump(data, open(OUTPUT_FILE, "wb"))
print("DONE!")
print(f"File created: {OUTPUT_FILE}")
print(f"Size: {OUTPUT_FILE.stat().st_size / 1e9:.2f} GB")
print("\nYou can now run any training script:")
print("  python 1_pretrain_stress.py")
print("  python 2_transfer_seizure.py")
print("  etc.")