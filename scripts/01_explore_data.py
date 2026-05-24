"""
Script 01 — Data exploration and cleaning.
Loads Tox21 from HuggingFace, reports class imbalance,
validates SMILES, creates train/val/test splits.

Usage:
    python scripts/01_explore_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]
RANDOM_SEED = 42


def validate_smiles(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["SMILES"].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None)
    dropped = (~mask).sum()
    if dropped:
        print(f"  Dropped {dropped} rows with unparseable SMILES")
    return df[mask].reset_index(drop=True)


def print_task_stats(df: pd.DataFrame, split_name: str):
    print(f"\n  {split_name} task statistics ({len(df)} molecules):")
    print(f"  {'Task':<18} {'Positive':>9} {'Negative':>9} {'Missing':>9} {'Pos rate':>9}")
    print(f"  {'-'*60}")
    pos_rates = []
    for t in TASKS:
        col = df[t]
        pos  = (col == 1).sum()
        neg  = (col == 0).sum()
        miss = col.isna().sum()
        rate = pos / (pos + neg) if (pos + neg) > 0 else 0
        pos_rates.append(rate)
        print(f"  {t:<18} {pos:>9} {neg:>9} {miss:>9} {rate:>8.1%}")
    print(f"\n  Average positive rate: {np.mean(pos_rates):.1%}")
    print(f"  → This is why we use AUC-ROC, not accuracy.")


def main():
    print("=" * 55)
    print("Step 01 — Data Exploration and Cleaning")
    print("=" * 55)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading Tox21 from HuggingFace...")
    ds  = load_dataset("scikit-fingerprints/MoleculeNet_Tox21")
    raw = ds["train"].to_pandas()

    print(f"  Raw rows: {len(raw)}")

    # Validate SMILES
    print("\nValidating SMILES...")
    raw = validate_smiles(raw)

    # Task statistics on full set before splitting
    print_task_stats(raw, "Full dataset")

    # 80 / 10 / 10 split
    train_val, test = train_test_split(raw, test_size=0.10, random_state=RANDOM_SEED)
    train_final, val = train_test_split(train_val, test_size=0.111, random_state=RANDOM_SEED)
    # 0.111 of 90% ≈ 10% of total

    train_final = train_final.reset_index(drop=True)
    val         = val.reset_index(drop=True)
    test        = test.reset_index(drop=True)

    # Save
    train_final.to_csv(DATA_DIR / "train_clean.csv", index=False)
    val.to_csv(        DATA_DIR / "val_clean.csv",   index=False)
    test.to_csv(       DATA_DIR / "test_clean.csv",  index=False)

    print(f"\nFinal split sizes (80/10/10):")
    print(f"  train: {len(train_final)}")
    print(f"  val:   {len(val)}")
    print(f"  test:  {len(test)}")
    print(f"\nSaved to {DATA_DIR}/")


if __name__ == "__main__":
    main()
