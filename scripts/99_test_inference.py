"""
Script 99 — Manual inference test on everyday molecules.
Run this before pushing to verify the model produces sensible predictions.

Usage:
    python scripts/99_test_inference.py
"""
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

MODEL_DIR = Path("model_output")
RADIUS    = 2
N_BITS    = 2048
DROPOUT   = 0.3

# (display name, SMILES, expected concern)
TEST_MOLECULES: List[Tuple[str, str, str]] = [
    # Known toxic / active in assays
    ("Bisphenol A (BPA)",       "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",   "ER, AR agonist"),
    ("Atrazine (herbicide)",    "CCNc1nc(Cl)nc(NC(C)C)n1",          "ER activity"),
    ("Aflatoxin B1 (mycotoxin)","O=c1oc2c(OC)cc3c(c2c2c1[C@@H]1C=CO[C@@H]1O2)OCO3", "DNA damage"),
    ("Tamoxifen (drug)",        "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1", "ER ligand"),
    ("Genistein (phytoestrogen)","O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "ER activity"),
    # Low / no expected toxicity
    ("Aspirin",                 "CC(=O)Oc1ccccc1C(=O)O",             "low toxicity"),
    ("Caffeine",                "Cn1c(=O)c2c(ncn2C)n(C)c1=O",        "low toxicity"),
    ("Glucose",                 "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "non-toxic"),
    ("Ethanol",                 "CCO",                                "low toxicity"),
    ("Citric acid",             "OC(CC(=O)O)(C(=O)O)CC(=O)O",        "non-toxic"),
]

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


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
    print("=" * 80)
    print("Manual Inference Test — Toxicity Predictor")
    print("=" * 80)

    model = ToxMLP(dropout=DROPOUT)
    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location="cpu"))
    model.eval()
    print(f"Model loaded — {len(TASKS)} tasks\n")

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    THRESH = 0.4

    print(f"{'Molecule':<35} {'Expected':<22} {'Active tasks (>40%)':}")
    print("-" * 100)

    for name, smiles, expected in TEST_MOLECULES:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"{name:<35} {expected:<22} INVALID SMILES")
            continue

        fp = torch.tensor([list(fp_gen.GetFingerprint(mol))], dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(model(fp)).squeeze().numpy()

        hits = [(TASKS[i], probs[i]) for i in range(len(TASKS)) if probs[i] >= THRESH]
        hits.sort(key=lambda x: -x[1])
        predicted = ", ".join(f"{t}({p:.0%})" for t, p in hits) if hits else "none"
        print(f"{name:<35} {expected:<22} {predicted}")


if __name__ == "__main__":
    main()
