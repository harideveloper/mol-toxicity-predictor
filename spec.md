# Molecular Toxicity Predictor — Project Spec

## Summary
Build a multi-task neural network that predicts whether a compound is toxic
across 12 biological assays simultaneously. Trains on the NIH Tox21 dataset —
10,000 real compounds screened in high-throughput assays. Demonstrates
multi-task learning and handling severely imbalanced biological data.

## Use case
User enters a molecule (SMILES) →
model outputs a toxicity risk panel:
"NR-AR: HIGH RISK | NR-ER: LOW RISK | SR-HSE: MODERATE RISK ..."

## What you will learn
- Multi-task learning (one model, 12 simultaneous outputs)
- Handling missing labels (Tox21 has many NaN assay results)
- Class imbalance (toxic compounds are rare — 5–20% positive rate)
- AUC-ROC as the right metric for imbalanced binary classification
- Masked loss — ignoring missing labels during training

## Tech stack
- Python 3.9+
- datasets (HuggingFace — for Tox21 download)
- rdkit-pypi (Morgan fingerprints)
- scikit-learn (baseline, AUC-ROC)
- torch (multi-task neural network)
- gradio (demo UI)
- huggingface_hub (publish)

## Dataset
| Property | Detail |
|---|---|
| Source | NIH Tox21 Challenge via HuggingFace |
| HF repo | scikit-fingerprints/MoleculeNet_Tox21 |
| Size | ~10,000 compounds (12,060 train / 647 test) |
| Labels | 12 binary toxicity assay results (0=non-toxic, 1=toxic, NaN=not tested) |
| Format | SMILES strings + 12 binary label columns |
| License | Public domain (NIH) |

The 12 toxicity tasks:
| ID | Assay | What it tests |
|---|---|---|
| NR-AR | Androgen Receptor | Hormone disruption |
| NR-AR-LBD | Androgen Receptor LBD | Hormone disruption |
| NR-AhR | Aryl Hydrocarbon Receptor | Immune/liver toxicity |
| NR-Aromatase | Aromatase | Hormone disruption |
| NR-ER | Estrogen Receptor | Hormone disruption |
| NR-ER-LBD | Estrogen Receptor LBD | Hormone disruption |
| NR-PPAR-gamma | PPAR-gamma | Metabolic disruption |
| SR-ARE | Antioxidant Response | Oxidative stress |
| SR-ATAD5 | ATAD5 | DNA damage |
| SR-HSE | Heat Shock | Protein stress |
| SR-MMP | Mitochondrial Membrane | Mitochondrial toxicity |
| SR-p53 | p53 | DNA damage / cancer |

## HuggingFace targets
- Model: `{HF_USERNAME}/molecular-toxicity-predictor`
- Space: `{HF_USERNAME}/molecular-toxicity-demo`
(Dataset already on HF — no need to republish Tox21)

---

## Build order

### Step 1 — Environment setup
Install dependencies and verify setup.

```
pip install datasets rdkit-pypi scikit-learn torch gradio huggingface_hub pandas numpy python-dotenv
```

Write `scripts/00_check_env.py`:
- Import all packages, print versions
- Load Tox21 from HuggingFace: `load_dataset("scikit-fingerprints/MoleculeNet_Tox21")`
- Print dataset shape and first 3 rows
- Confirm 12 label columns are present

---

### Step 2 — Data exploration and cleaning
Write `scripts/01_explore_data.py`:

1. Load Tox21 train and test splits from HuggingFace
2. Print:
   - Total compounds per split
   - Per-task: count of positives, negatives, missing (NaN) values
   - Positive rate per task (expect 5–20%)
3. Validate SMILES: parse each with RDKit, count and drop unparseable rows
4. Save cleaned data:
   - `data/train_clean.csv`
   - `data/test_clean.csv`
5. Create a validation split from train: 90% train / 10% val (random split, seed=42)
   Save `data/val_clean.csv`
6. Print final dataset sizes

Key insight to print: "Average positive rate across tasks: X% — this is why we use AUC-ROC, not accuracy"

---

### Step 3 — Feature engineering
Write `scripts/02_featurise.py`:

For each split (train/val/test):
1. Generate Morgan fingerprint per molecule:
   - radius=2, nBits=2048 (ECFP4)
   - If RDKit cannot parse SMILES, skip the row (should be zero after Step 2 cleaning)
2. Build feature matrix X (n_molecules × 2048)
3. Build label matrix y (n_molecules × 12) — keep NaN as np.nan (do NOT fill with 0)
4. Save:
   - `data/features/X_train.npy`, `y_train.npy`
   - `data/features/X_val.npy`, `y_val.npy`
   - `data/features/X_test.npy`, `y_test.npy`
5. Print shapes

Note: NaN labels are kept because during training we use a masked loss
that ignores positions where the label is unknown.

---

### Step 4 — Baseline model (scikit-learn per task)
Write `scripts/03_train_baseline.py`:

For each of the 12 tasks independently:
1. Filter to rows where that task's label is not NaN
2. Train `RandomForestClassifier(n_estimators=100, class_weight='balanced')`
3. Predict probabilities on val set
4. Calculate AUC-ROC

Print per-task AUC and mean AUC across all tasks.
Save to `results/baseline_report.txt`.

This is the benchmark to beat. Mean AUC > 0.80 is a good baseline.

---

### Step 5 — Multi-task neural network (PyTorch)
Write `scripts/04_train_model.py`:

Architecture:
```
Input (2048)
  → Linear(2048 → 1024) → BatchNorm → ReLU → Dropout(0.3)
  → Linear(1024 → 512)  → BatchNorm → ReLU → Dropout(0.3)
  → Linear(512 → 12)    → Sigmoid
```

Masked loss (critical — handles missing labels):
```python
def masked_bce_loss(pred, target):
    mask = ~torch.isnan(target)
    loss = F.binary_cross_entropy(pred[mask], target[mask])
    return loss
```

Training config:
- Loss: masked BCELoss (ignore NaN positions)
- Optimiser: Adam, lr=1e-3, weight_decay=1e-5
- Epochs: 60
- Batch size: 128
- class_weight: compute pos_weight per task from training data to handle imbalance
- Best model selected by mean AUC-ROC across all tasks on val set
- Save to `model_output/best_model.pt`
- Save task names list to `model_output/tasks.json`

Print per-epoch: train loss, val mean AUC

---

### Step 6 — Evaluation
Write `scripts/05_evaluate.py`:

1. Load best model, test features, test labels
2. Generate predictions
3. For each task:
   - AUC-ROC (skip tasks where test has no positives)
   - Average Precision (AP)
   - Optimal threshold (maximise F1) and resulting F1
4. Print full table + mean AUC across tasks
5. Save to `results/evaluation_report.txt`
6. Save AUC bar chart per task to `results/auc_per_task.png`

Target: mean AUC-ROC > 0.82 on test set

---

### Step 7 — Push model to HuggingFace Hub
Write `scripts/06_push_to_hub.py`:

1. Push model weights and tasks.json to `{HF_USERNAME}/molecular-toxicity-predictor`
2. Upload model card (hf_cards/model_card.md)

Note: Tox21 dataset is already on HuggingFace — do not re-upload it.
Reference the original dataset in the model card instead.

---

### Step 8 — Gradio demo
Write `demo/app.py`:

UI layout:
- Text input: SMILES string
- Dropdown: select common molecules by name for quick testing
- Button: Predict toxicity
- Output: Table showing all 12 assays with risk level (Low / Moderate / High)
  coloured green/yellow/red based on predicted probability
- Output: Overall risk summary sentence

Common molecules to include:
| Name | SMILES | Notes |
|---|---|---|
| Aspirin | CC(=O)Oc1ccccc1C(=O)O | Generally safe drug |
| BPA (Bisphenol A) | CC(C)(c1ccc(O)cc1)c1ccc(O)cc1 | Known endocrine disruptor |
| Caffeine | Cn1cnc2c1c(=O)n(C)c(=O)n2C | Common stimulant |
| Paracetamol | CC(=O)Nc1ccc(O)cc1 | Safe at normal doses |
| Atrazine | CCNc1nc(Cl)nc(NCC)n1 | Herbicide, known disruptor |

Add disclaimer: "For educational purposes only. Not for clinical use."

Deploy to HuggingFace Spaces.

---

## Project structure
```
mol-toxicity-predictor/
├── spec.md
├── .env
├── requirements.txt
├── data/
│   ├── train_clean.csv
│   ├── val_clean.csv
│   ├── test_clean.csv
│   └── features/
│       └── X_train.npy etc.
├── model_output/
│   ├── best_model.pt
│   └── tasks.json
├── results/
│   ├── baseline_report.txt
│   ├── evaluation_report.txt
│   └── auc_per_task.png
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_explore_data.py
│   ├── 02_featurise.py
│   ├── 03_train_baseline.py
│   ├── 04_train_model.py
│   ├── 05_evaluate.py
│   └── 06_push_to_hub.py
├── demo/
│   └── app.py
└── hf_cards/
    └── model_card.md
```

## Key concepts you will learn
1. Multi-task learning — one model head per task, shared feature layers
2. Masked loss — how to train when labels are missing for some samples
3. AUC-ROC — why it is the right metric for imbalanced binary classification
4. pos_weight in BCELoss — how to compensate for rare positive examples
5. High-throughput screening data — how the pharmaceutical industry generates toxicity data
6. Biological assay interpretation — what NR (nuclear receptor) and SR (stress response) assays test
