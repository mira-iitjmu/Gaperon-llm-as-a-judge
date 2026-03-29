import argparse
import json
import random
import sys
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

# Default configuration
DEFAULT_N = 1000
DEFAULT_MAX_SCAN = 50_000
DEFAULT_LANGUAGES = ["english", "hindi", "tamil"]
DEFAULT_OUTPUT = Path("sangraha_samples/sangraha_verified_sample.jsonl")
DEFAULT_SEED = 100
DEFAULT_MAX_SHARD_SIZE = 0  # 0 = no sharding

LANGUAGE_CODES = {
    "english": "eng",
    "hindi": "hin",
    "tamil": "tam",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample records from ai4bharat/sangraha (verified subset).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--max-scan", type=int, default=DEFAULT_MAX_SCAN)
    parser.add_argument(
        "--languages",
        nargs="+",
        default=DEFAULT_LANGUAGES,
        choices=list(LANGUAGE_CODES.keys()),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-shard-size",
        type=int,
        default=DEFAULT_MAX_SHARD_SIZE,
        help="Max samples per shard. 0 disables sharding.",
    )
    return parser.parse_args()


class ShardWriter:
    def __init__(self, base_path: Path, max_shard_size: int):
        self.base_path = base_path
        self.max_shard_size = max_shard_size
        self.shard_idx = 0
        self.current_count = 0
        self.fh = None

        if max_shard_size == 0:
            self.fh = open(base_path, "w", encoding="utf-8")
        else:
            self._open_new_shard()

    def _shard_path(self) -> Path:
        stem = self.base_path.stem
        suffix = self.base_path.suffix
        return self.base_path.parent / f"{stem}_shard_{self.shard_idx:04d}{suffix}"

    def _open_new_shard(self):
        if self.fh:
            self.fh.close()
        path = self._shard_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")
        print(f"[shard] opened {path}")
        self.current_count = 0
        self.shard_idx += 1

    def write(self, line: str):
        if self.max_shard_size > 0 and self.current_count >= self.max_shard_size:
            self._open_new_shard()
        self.fh.write(line)
        self.current_count += 1

    def close(self):
        if self.fh:
            self.fh.close()


def sample_dataset(
    lang_name: str, lang_code: str, n: int, max_scan: int | None, seed: int
) -> list[dict]:
    limit_str = str(max_scan) if max_scan is not None else "unlimited"
    print(f"[{lang_name}] scan_limit={limit_str} n={n}")

    ds = load_dataset(
        "ai4bharat/sangraha",
        data_dir=f"verified/{lang_code}",
        split="train",
        streaming=True,
    )

    rng = random.Random(seed)
    reservoir: list[dict] = []

    for i, record in tqdm(enumerate(ds), total=max_scan):
        if i < n:
            reservoir.append(record)
        else:
            j = rng.randint(0, i)
            if j < n:
                reservoir[j] = record

        if max_scan is not None and (i + 1) >= max_scan:
            break

    total_scanned = i + 1
    print(f"[{lang_name}] scanned={total_scanned} sampled={min(n, total_scanned)}")

    rng.shuffle(reservoir)
    return reservoir[:n]


def write_samples(lang_name: str, samples: list[dict], writer) -> None:
    for record in samples:
        record["language"] = lang_name
        writer.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()

    max_scan = None if args.max_scan == 0 else args.max_scan

    if args.n < 1:
        print("error: --n must be at least 1", file=sys.stderr)
        sys.exit(1)

    print(
        f"n={args.n} max_scan={max_scan} seed={args.seed} "
        f"output={args.output} max_shard_size={args.max_shard_size}"
    )

    writer = ShardWriter(args.output, args.max_shard_size)
    total_written = 0

    try:
        for lang_name in args.languages:
            lang_code = LANGUAGE_CODES[lang_name]
            samples = sample_dataset(lang_name, lang_code, args.n, max_scan, args.seed)
            write_samples(lang_name, samples, writer)
            total_written += len(samples)
    finally:
        writer.close()

    print(f"done: {total_written} records written")


if __name__ == "__main__":
    main()
