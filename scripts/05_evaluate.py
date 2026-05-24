"""
Script 05 — Evaluation on held-out test set.
Reports per-task AUC-ROC, saves a bar chart.

Usage:
    python scripts/05_evaluate.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

FEATURE_DIR  = Path("features")
MODEL_DIR    = Path("model_output")
PLOTS_DIR    = Path("plots")
RESULTS_DIR  = Path("results")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]
DROPOUT = 0.3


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


def main():
    print("=" * 55)
    print("Step 05 — Test Set Evaluation")
    print("=" * 55)

    X_test = np.load(FEATURE_DIR / "X_test.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")

    model = ToxMLP(dropout=DROPOUT)
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        X_t   = torch.tensor(X_test, dtype=torch.float32)
        probs = torch.sigmoid(model(X_t)).numpy()

    print(f"\n  {'Task':<20} {'AUC-ROC':>10} {'n_pos':>8} {'n_neg':>8}")
    print(f"  {'-'*50}")

    aucs = []
    task_aucs = {}
    for i, task in enumerate(TASKS):
        mask  = ~np.isnan(y_test[:, i])
        y_t   = y_test[mask, i]
        p_t   = probs[mask, i]
        n_pos = int((y_t == 1).sum())
        n_neg = int((y_t == 0).sum())

        if len(np.unique(y_t)) < 2:
            print(f"  {task:<20} {'N/A':>10} {n_pos:>8} {n_neg:>8}")
            continue

        auc = roc_auc_score(y_t, p_t)
        aucs.append(auc)
        task_aucs[task] = auc
        print(f"  {task:<20} {auc:>10.4f} {n_pos:>8} {n_neg:>8}")

    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    print(f"\n  Mean AUC-ROC: {mean_auc:.4f}")

    lines = ["MLP Test Evaluation — AUC-ROC per Task", ""]
    for task, auc in task_aucs.items():
        lines.append(f"{task:<20} {auc:.4f}")
    lines.append(f"\nMean AUC-ROC: {mean_auc:.4f}")
    (RESULTS_DIR / "evaluation_report.txt").write_text("\n".join(lines))
    print(f"  Saved to results/evaluation_report.txt")

    # Save bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    tasks_sorted = sorted(task_aucs, key=lambda t: task_aucs[t], reverse=True)
    vals = [task_aucs[t] for t in tasks_sorted]
    colors = ["#2e86ab" if v >= 0.7 else "#a23b72" for v in vals]
    bars = ax.barh(tasks_sorted, vals, color=colors)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Random (0.5)")
    ax.axvline(mean_auc, color="black", linestyle="-", linewidth=1.2,
               label=f"Mean ({mean_auc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC-ROC")
    ax.set_title("Toxicity Predictor — Test AUC-ROC per Task")
    ax.legend(loc="lower right")
    for bar, val in zip(bars, vals):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    out_path = PLOTS_DIR / "test_auc_per_task.png"
    plt.savefig(out_path, dpi=150)
    print(f"\n  Bar chart saved to {out_path}")


if __name__ == "__main__":
    main()
