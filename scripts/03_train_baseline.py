"""
Script 03 — Baseline model (Random Forest per task).
Trains one RF classifier per toxicity task on non-NaN samples,
reports per-task and mean AUC-ROC on the validation set.

Usage:
    python scripts/03_train_baseline.py
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

FEATURE_DIR  = Path("features")
RESULTS_DIR  = Path("results")
TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def train_and_eval_task(X_tr, y_tr, X_val, y_val, task_idx):
    # Only use samples where label is not NaN
    tr_mask  = ~np.isnan(y_tr[:, task_idx])
    val_mask = ~np.isnan(y_val[:, task_idx])

    X_tr_t  = X_tr[tr_mask];   y_tr_t  = y_tr[tr_mask, task_idx]
    X_val_t = X_val[val_mask];  y_val_t = y_val[val_mask, task_idx]

    # Need both classes present to compute AUC
    if len(np.unique(y_tr_t)) < 2 or len(np.unique(y_val_t)) < 2:
        return None

    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr_t, y_tr_t)
    probs = clf.predict_proba(X_val_t)[:, 1]
    return roc_auc_score(y_val_t, probs)


def main():
    print("=" * 55)
    print("Step 03 — Random Forest Baseline")
    print("=" * 55)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_tr  = np.load(FEATURE_DIR / "X_train.npy")
    y_tr  = np.load(FEATURE_DIR / "y_train.npy")
    X_val = np.load(FEATURE_DIR / "X_val.npy")
    y_val = np.load(FEATURE_DIR / "y_val.npy")

    print(f"\nTrain: {X_tr.shape}  |  Val: {X_val.shape}")
    print(f"\n  {'Task':<20} {'Val AUC-ROC':>12}")
    print(f"  {'-'*35}")

    aucs = []
    task_aucs = {}
    for i, task in enumerate(TASKS):
        auc = train_and_eval_task(X_tr, y_tr, X_val, y_val, i)
        if auc is not None:
            aucs.append(auc)
            task_aucs[task] = auc
            print(f"  {task:<20} {auc:>11.4f}")
        else:
            print(f"  {task:<20} {'N/A':>12}")

    if aucs:
        mean = float(np.mean(aucs))
        print(f"\n  Mean AUC-ROC: {mean:.4f}")
        print(f"  → Beat this with the MLP in Step 04.")

        lines = ["Random Forest Baseline — Val AUC-ROC", ""]
        for task, auc in task_aucs.items():
            lines.append(f"{task:<20} {auc:.4f}")
        lines.append(f"\nMean AUC-ROC: {mean:.4f}")
        (RESULTS_DIR / "baseline_report.txt").write_text("\n".join(lines))
        print(f"  Saved to results/baseline_report.txt")


if __name__ == "__main__":
    main()
