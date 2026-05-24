"""
Script 07 — Deploy Gradio demo to HuggingFace Spaces.
Pushes demo/app.py and demo/requirements.txt to Hari5115/molecular-toxicity-demo.

Usage:
    python scripts/07_deploy_space.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo

load_dotenv()

HF_TOKEN    = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")
DEMO_DIR    = Path("demo")


def main():
    print("=" * 55)
    print("Step 07 — Deploy Gradio Space")
    print("=" * 55)

    if not HF_TOKEN or not HF_USERNAME:
        raise SystemExit("Missing HF_TOKEN or HF_USERNAME in .env")

    repo_id = f"{HF_USERNAME}/molecular-toxicity-demo"
    api     = HfApi()

    print(f"\nCreating Space: {repo_id}")
    create_repo(
        repo_id,
        repo_type="space",
        space_sdk="gradio",
        token=HF_TOKEN,
        exist_ok=True,
    )

    for fname in ("app.py", "requirements.txt"):
        path = DEMO_DIR / fname
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping")
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="space",
            token=HF_TOKEN,
        )
        print(f"  Uploaded {fname}")

    print(f"\nSpace deployed: https://huggingface.co/spaces/{repo_id}")
    print("Note: first build takes ~2-3 minutes on HuggingFace.")


if __name__ == "__main__":
    main()
