#!/usr/bin/env python3
"""
Stream-sample HuggingFace datasets defined in a CSV and write to sharded JSONL.

Usage:
    python sample_datasets.py --download_dir ./data --csv_path datasets.csv [--seed 42] [--shard_size 10000] [--num_workers 4]

CSV columns: dataset_name, name, data_dir, split, num_samples, max_scan, output_dir, language
  - name     : named config / subset (e.g. "en" for allenai/c4) — passed as 2nd positional arg
  - data_dir : path-based filter within a config (e.g. "verified/hin" for ai4bharat/sangraha)
  - language : BCP-47 / free-form language tag added to every output record
"""

import argparse
import json
import logging
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


# ── Job spec ─────────────────────────────────────────────────────────────────


@dataclass
class Job:
    dataset_name: str
    name: str | None  # named config, e.g. "en" for c4
    data_dir: str | None  # path filter, e.g. "verified/hin" for sangraha
    split: str
    num_samples: int
    max_scan: int
    language: str | None
    out_dir: Path
    download_dir: str
    seed: int
    shard_size: int


# ── I/O helpers ──────────────────────────────────────────────────────────────


def output_stem(
    dataset_name: str, name: str | None, data_dir: str | None, split: str
) -> str:
    def san(s):
        return (s or "none").replace("/", "_")

    parts = [san(dataset_name), san(name or data_dir), san(split)]
    return "_".join(parts)


def json_default(obj):
    """Fallback serializer for types json.dumps can't handle (e.g. datetime)."""
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def stamp(record: dict, job: "Job") -> dict:
    """Prepend source metadata to a record."""
    meta = {
        "__source": {
            "dataset": job.dataset_name,
            "name": job.name,
            "data_dir": job.data_dir,
            "split": job.split,
            "language": job.language,
        }
    }
    return {**meta, **record}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, default=json_default) + "\n")
    log.info("  → %s  (%d records)", path, len(records))


def write_sharded(
    records: list[dict], out_dir: Path, stem: str, shard_size: int
) -> None:
    n = math.ceil(len(records) / shard_size)
    pad = len(str(n - 1))
    for i in range(n):
        write_jsonl(
            out_dir / f"{stem}_shard_{str(i).zfill(pad)}.jsonl",
            records[i * shard_size : (i + 1) * shard_size],
        )


# ── Streaming + reservoir sampling ───────────────────────────────────────────


def sample_dataset(job: Job, rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    kwargs = dict(split=job.split, streaming=True, cache_dir=job.download_dir)
    if job.data_dir:
        kwargs["data_dir"] = job.data_dir

    log.info(
        "%s  [name=%s  dir=%s  split=%s  n=%d  scan≤%d]",
        job.dataset_name,
        job.name or "—",
        job.data_dir or "—",
        job.split,
        job.num_samples,
        job.max_scan,
    )

    # name is the second positional arg (named config/subset)
    load_args = [job.dataset_name] + ([job.name] if job.name else [])
    try:
        ds = load_dataset(*load_args, **kwargs)
    except Exception as e:
        log.error("  Failed to load: %s", e)
        return []

    reservoir, scanned = [], 0
    try:
        for row in ds:
            if scanned >= job.max_scan:
                break
            scanned += 1
            row = dict(row)
            if len(reservoir) < job.num_samples:
                reservoir.append(row)
            else:
                j = rng.randint(0, scanned - 1)
                if j < job.num_samples:
                    reservoir[j] = row
    except Exception as e:
        log.warning("  Stream interrupted at row %d: %s", scanned, e)

    log.info("  Scanned %d / sampled %d", scanned, len(reservoir))
    return reservoir


# ── Worker (runs in subprocess) ───────────────────────────────────────────────


def run_job(job: Job) -> str:
    rng = random.Random(job.seed)

    if job.num_samples > job.max_scan:
        log.warning(
            "%s: num_samples > max_scan — effective sample may be smaller",
            job.dataset_name,
        )

    records = sample_dataset(job, rng)
    if not records:
        return f"SKIP  {job.dataset_name} (name={job.name} dir={job.data_dir})"

    records = [stamp(r, job) for r in records]

    stem = output_stem(job.dataset_name, job.name, job.data_dir, job.split)
    if len(records) > job.shard_size:
        write_sharded(records, job.out_dir, stem, job.shard_size)
    else:
        write_jsonl(job.out_dir / f"{stem}.jsonl", records)

    return f"OK    {job.dataset_name} (name={job.name} dir={job.data_dir})"


# ── Entry point ───────────────────────────────────────────────────────────────


def opt(row, col) -> str | None:
    """Return None for missing/NaN/empty CSV fields."""
    val = row.get(col)
    return (
        None
        if (val is None or (isinstance(val, float) and pd.isna(val)))
        else str(val).strip() or None
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download_dir", required=True)
    p.add_argument("--csv_path", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard_size", type=int, default=10_000)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    df = pd.read_csv(args.csv_path)

    jobs = [
        Job(
            dataset_name=row["dataset_name"],
            name=opt(row, "name"),
            data_dir=opt(row, "data_dir"),
            split=row["split"],
            num_samples=int(row["num_samples"]),
            max_scan=int(row["max_scan"]),
            language=opt(row, "language"),
            out_dir=Path(args.download_dir) / str(row["output_dir"]).strip("/"),
            download_dir=args.download_dir,
            seed=args.seed,
            shard_size=args.shard_size,
        )
        for _, row in df.iterrows()
    ]

    log.info("Submitting %d jobs across %d workers …", len(jobs), args.num_workers)

    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for fut in as_completed(futures):
            try:
                log.info(fut.result())
            except Exception as e:
                job = futures[fut]
                log.error(
                    "FAIL  %s (name=%s dir=%s): %s",
                    job.dataset_name,
                    job.name,
                    job.data_dir,
                    e,
                )

    log.info("Done.")


if __name__ == "__main__":
    main()
