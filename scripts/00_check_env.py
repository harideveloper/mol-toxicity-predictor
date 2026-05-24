"""
Script 00 — Environment check.
Verifies all dependencies and loads Tox21 from HuggingFace.

Usage:
    python scripts/00_check_env.py
"""
import sys


TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def check(name, fn):
    try:
        version = fn()
        print(f"  [OK] {name}: {version}")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main():
    print("=" * 55)
    print("Mol-Toxicity-Predictor — Environment Check")
    print("=" * 55)

    failures = []
    print("\nChecking package imports...")

    for pkg in ["torch", "sklearn", "gradio", "pandas", "numpy", "datasets", "huggingface_hub"]:
        ok = check(pkg, lambda p=pkg: __import__(p).__version__)
        if not ok:
            failures.append(pkg)

    print("\nChecking RDKit...")
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit import __version__ as rdv
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fp  = gen.GetFingerprint(mol)
        print(f"  [OK] rdkit: {rdv} | fingerprint length: {len(list(fp))}")
    except Exception as e:
        print(f"  [FAIL] rdkit: {e}")
        failures.append("rdkit")

    print("\nLoading Tox21 from HuggingFace (first run downloads ~5MB)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("scikit-fingerprints/MoleculeNet_Tox21")
        train = ds["train"].to_pandas()
        print(f"  [OK] train split: {len(train)} rows (we will create val/test ourselves)")
        print(f"  Columns: {list(train.columns)}")

        missing = [t for t in TASKS if t not in train.columns]
        if missing:
            print(f"  [WARN] Missing task columns: {missing}")
        else:
            print(f"  [OK] All 12 task columns present")

        print(f"\n  Sample row:")
        print(f"    SMILES: {train['SMILES'].iloc[0]}")
        for t in TASKS[:3]:
            print(f"    {t}: {train[t].iloc[0]}")
        print("    ...")

    except Exception as e:
        print(f"  [FAIL] Tox21 load: {e}")
        failures.append("tox21")

    print("\n" + "=" * 55)
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)
    else:
        print("All checks passed. Ready to run Step 1.")
    print("=" * 55)


if __name__ == "__main__":
    main()
