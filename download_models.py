import os
import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from huggingface_hub import snapshot_download
import argparse


def load_manifest(manifest_path: str) -> list[dict]:
    with open(manifest_path) as f:
        return list(csv.DictReader(f))


def download_single(entry: dict, models_dir: str, hf_token: str):
    hf_model = entry["hf_model"].strip()
    local_name = entry["local_name"].strip()
    target_dir = Path(models_dir) / local_name

    if target_dir.exists() and any(target_dir.iterdir()):
        return f"[SKIP]     {local_name} ({hf_model}) — already exists"

    try:
        snapshot_download(
            repo_id=hf_model,
            local_dir=str(target_dir),
            token=hf_token,
        )
        return f"[OK]       {local_name} saved to {target_dir}"
    except Exception as e:
        return f"[ERROR]    {local_name}: {e}"


def download_models(manifest_path: str, models_dir: str, max_workers: int = None):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    entries = load_manifest(manifest_path)
    print(f"Found {len(entries)} model(s) in manifest.\n")

    hf_token = os.environ.get("HF_TOKEN")

    # Default: number of CPUs, but you may want fewer for bandwidth-heavy tasks
    max_workers = max_workers or os.cpu_count()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(download_single, entry, str(models_dir), hf_token)
            for entry in entries
        ]

        for future in as_completed(futures):
            result = future.result()
            print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download models from a manifest.")
    parser.add_argument(
        "--manifest", default="models.csv", help="Path to the models manifest CSV file."
    )
    parser.add_argument(
        "--models-dir",
        default="/root/persistent/checkpoints",
        help="Directory to save the models.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Maximum number of workers for parallel downloads.",
    )

    args = parser.parse_args()

    download_models(args.manifest, args.models_dir, args.max_workers)
