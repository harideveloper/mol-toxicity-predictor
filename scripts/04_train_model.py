"""
Script 04 — Multi-task MLP training.
Architecture: 2048 → 1024 → 512 → 12
Loss: masked BCE (NaN labels are ignored).
Metric: mean AUC-ROC across tasks.

Usage:
    python scripts/04_train_model.py
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

FEATURE_DIR = Path("features")
MODEL_DIR   = Path("model_output")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

# Hyperparameters
BATCH_SIZE  = 256
EPOCHS      = 60
LR          = 3e-4
DROPOUT     = 0.3
PATIENCE    = 8   # early stopping


class ToxMLP(nn.Module):
    def __init__(self, n_inputs=2048, n_outputs=12, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512),      nn.BatchNorm1d(512),  nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, n_outputs),
        )

    def forward(self, x):
        return self.net(x)


def masked_bce_loss(logits, targets):
    """BCE only on non-NaN entries."""
    mask   = ~torch.isnan(targets)
    if mask.sum() == 0:
        return torch.tensor(0.0, requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(
        logits[mask], targets[mask], reduction="mean"
    )
    return loss


def mean_auc(model, X_t, y_np, device):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t.to(device))).cpu().numpy()

    aucs = []
    for i in range(len(TASKS)):
        mask = ~np.isnan(y_np[:, i])
        if mask.sum() < 2 or len(np.unique(y_np[mask, i])) < 2:
            continue
        aucs.append(roc_auc_score(y_np[mask, i], probs[mask, i]))
    return float(np.mean(aucs)) if aucs else 0.0


def main():
    print("=" * 55)
    print("Step 04 — Multi-task MLP Training")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    # Load data
    X_tr  = np.load(FEATURE_DIR / "X_train.npy")
    y_tr  = np.load(FEATURE_DIR / "y_train.npy")
    X_val = np.load(FEATURE_DIR / "X_val.npy")
    y_val = np.load(FEATURE_DIR / "y_val.npy")

    X_tr_t  = torch.tensor(X_tr,  dtype=torch.float32)
    y_tr_t  = torch.tensor(y_tr,  dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model     = ToxMLP(dropout=DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=4, factor=0.5
    )

    best_auc    = 0.0
    no_improve  = 0

    print(f"\n  {'Epoch':>6} {'Train Loss':>12} {'Val AUC':>10} {'LR':>10}")
    print(f"  {'-'*45}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = masked_bce_loss(model(Xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        val_auc  = mean_auc(model, X_val_t, y_val, device)
        scheduler.step(val_auc)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  {epoch:>6} {avg_loss:>12.4f} {val_auc:>10.4f} {lr_now:>10.2e}")

        if val_auc > best_auc:
            best_auc   = val_auc
            no_improve = 0
            torch.save(model.state_dict(), MODEL_DIR / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    print(f"\n  Best val AUC-ROC: {best_auc:.4f}")
    print(f"  Model saved to {MODEL_DIR}/best_model.pt")


if __name__ == "__main__":
    main()
