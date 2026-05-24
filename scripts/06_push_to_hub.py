"""
Script 06 — Push model and metadata to HuggingFace Hub.
Creates / updates repo Hari5115/molecular-toxicity-predictor.

Usage:
    python scripts/06_push_to_hub.py
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, login

load_dotenv()

HF_REPO   = "Hari5115/molecular-toxicity-predictor"
MODEL_DIR = Path("model_output")
HF_CARDS  = Path("hf_cards")

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def main():
    print("=" * 55)
    print("Step 06 — Push to HuggingFace Hub")
    print("=" * 55)

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in .env")
    login(token=token)

    api = HfApi()

    # Create repo if it doesn't exist
    try:
        api.create_repo(repo_id=HF_REPO, exist_ok=True)
        print(f"\nRepo ready: https://huggingface.co/{HF_REPO}")
    except Exception as e:
        print(f"Repo create error (may already exist): {e}")

    # Write tasks.json
    tasks_path = MODEL_DIR / "tasks.json"
    tasks_path.write_text(json.dumps(TASKS, indent=2))

    # Upload files
    files_to_upload = [
        (MODEL_DIR / "best_model.pt",  "best_model.pt"),
        (MODEL_DIR / "tasks.json",     "tasks.json"),
    ]

    model_card = HF_CARDS / "model_card.md"
    if model_card.exists():
        files_to_upload.append((model_card, "README.md"))

    eval_plot = Path("plots") / "test_auc_per_task.png"
    if eval_plot.exists():
        files_to_upload.append((eval_plot, "test_auc_per_task.png"))

    for local_path, remote_path in files_to_upload:
        if not local_path.exists():
            print(f"  Skipping {local_path} (not found)")
            continue
        print(f"  Uploading {local_path} → {remote_path}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_REPO,
        )

    print(f"\nDone! View at https://huggingface.co/{HF_REPO}")


if __name__ == "__main__":
    main()
