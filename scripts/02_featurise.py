"""
Script 02 — Featurisation.
Reads cleaned CSVs, computes Morgan fingerprints (ECFP4),
and saves X / y numpy arrays for train, val, and test splits.

Usage:
    python scripts/02_featurise.py
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

DATA_DIR    = Path("data")
FEATURE_DIR = Path("features")
RADIUS      = 2
N_BITS      = 2048

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)


def smiles_to_fp(smi: str) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    return np.array(_FP_GEN.GetFingerprint(mol), dtype=np.float32)


def featurise_split(df: pd.DataFrame, split_name: str):
    fps = []
    valid_idx = []
    for i, smi in enumerate(df["SMILES"]):
        fp = smiles_to_fp(smi)
        if fp is not None:
            fps.append(fp)
            valid_idx.append(i)

    skipped = len(df) - len(valid_idx)
    if skipped:
        print(f"  [{split_name}] Skipped {skipped} unparseable SMILES")

    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    X = np.stack(fps)                            # (n, 2048)
    y = df_valid[TASKS].values.astype(float)     # (n, 12) — NaN preserved as np.nan
    return X, y


def main():
    print("=" * 55)
    print("Step 02 — Featurisation")
    print("=" * 55)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        print(f"\nProcessing {split}...")
        df = pd.read_csv(DATA_DIR / f"{split}_clean.csv")
        X, y = featurise_split(df, split)

        np.save(FEATURE_DIR / f"X_{split}.npy", X)
        np.save(FEATURE_DIR / f"y_{split}.npy", y)

        nan_frac = np.isnan(y).mean()
        print(f"  X shape: {X.shape}  |  y shape: {y.shape}  |  NaN fraction: {nan_frac:.1%}")

    print(f"\nSaved feature arrays to {FEATURE_DIR}/")


if __name__ == "__main__":
    main()
