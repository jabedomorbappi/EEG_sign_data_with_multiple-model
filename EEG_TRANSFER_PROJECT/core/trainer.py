# core/trainer.py
# PRODUCTION-GRADE MULTI-GPU TRAINING ENGINE (DDP)
# Works automatically on 1–8 GPUs | No code changes needed

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import os

# ==================== CONFIG ====================
SEQ_LEN = 64
STRIDE = 32
BATCH_SIZE_PER_GPU = 128

# ==================== DATA UTILS ====================
class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

def create_segments(X, y):
    segs, labs = [], []
    for i in range(len(X)):
        for s in range(0, X.shape[1] - SEQ_LEN + 1, STRIDE):
            segs.append(X[i, s:s + SEQ_LEN])
            labs.append(y[i])
    return np.stack(segs), np.array(labs)

# ==================== EVALUATION (rank-aware) ====================
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    crit = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += crit(logits, y).item() * y.size(0)
        all_probs.append(torch.sigmoid(logits).cpu())
        all_labels.append(y.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    preds = (probs > 0.5).astype(int)

    return {
        "loss": total_loss / len(labels),
        "acc": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "auc": roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.5
    }

# ==================== DDP TRAINING CORE ====================
def train_ddp(rank, world_size, train_args):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    # Unpack args
    X_tr, y_tr, X_val, y_val = train_args["X_tr"], train_args["y_tr"], train_args["X_val"], train_args["y_val"]
    folder = Path(train_args["folder"])
    name = train_args["name"]
    model_name = train_args["model_name"]
    epochs = train_args["epochs"]
    lr = train_args["lr"]
    pretrained = train_args["pretrained"]

    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\nStarting DDP training on {world_size} GPUs | Model: {model_name} | Job: {name}")

    # Data
    X_tr_seg, y_tr_seg = create_segments(X_tr, y_tr)
    X_val_seg, y_val_seg = create_segments(X_val, y_val)

    train_dataset = EEGDataset(X_tr_seg, y_tr_seg)
    val_dataset = EEGDataset(X_val_seg, y_val_seg)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=train_sampler,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE_PER_GPU * 2, sampler=val_sampler,
                            num_workers=4, pin_memory=True)

    # Model
    from models import get_model
    model = get_model(model_name, pretrained).cuda(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scaler = GradScaler()

    pos_weight = torch.tensor((y_tr == 0).sum() / max((y_tr == 1).sum(), 1.0)).cuda(rank)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1 = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_sampler.set_epoch(epoch)
        for x, y in train_loader:
            x, y = x.cuda(rank), y.cuda(rank)
            optimizer.zero_grad()
            with autocast('cuda'):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        # Validation
        metrics = evaluate(model, val_loader, rank)
        history.append({**metrics, "epoch": epoch})

        if rank == 0:
            is_best = metrics["f1"] > best_f1
            if is_best:
                best_f1 = metrics["f1"]
                torch.save(model.module.encoder.state_dict() if hasattr(model.module, "encoder")
                           else model.module.state_dict(),
                           folder / f"{name}_best.pth")

            print(f"Epoch {epoch:02d} | Loss: {metrics['loss']:.4f} | "
                  f"Acc: {metrics['acc']:.4f} | F1: {metrics['f1']:.4f} {'[BEST]' if is_best else ''} | "
                  f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | AUC: {metrics['auc']:.4f}")

    # Save results (only rank 0)
    if rank == 0:
        df = pd.DataFrame(history)
        df.to_csv(folder / f"{name}_history.csv", index=False)

        plt.figure(figsize=(14, 6))
        plt.subplot(1, 2, 1)
        plt.plot(df['epoch'], df['f1'], 'g-', linewidth=3, label='F1')
        plt.plot(df['epoch'], df['acc'], 'b--', linewidth=2, label='Acc')
        plt.title(f"{name} - Performance")
        plt.legend(); plt.grid(alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(df['epoch'], df['loss'], 'r-', linewidth=3)
        plt.title("Validation Loss"); plt.grid(alpha=0.3)
        plt.suptitle(f"Best F1 = {best_f1:.4f}", fontsize=16)
        plt.tight_layout()
        plt.savefig(folder / f"{name}_plot.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\nTraining completed | Best F1: {best_f1:.4f}")
        print(f"Results saved to: {folder}")

    dist.destroy_process_group()

# ==================== PUBLIC API (your scripts use this) ====================
def train_job(**kwargs):
    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(train_ddp, args=(world_size, kwargs), nprocs=world_size, join=True)
    else:
        # Single GPU fallback
        train_ddp(0, 1, kwargs)