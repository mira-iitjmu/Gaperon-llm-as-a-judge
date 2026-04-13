"""
Usage:
    python main.py --input-dir data/ --output-dir scored/ --text-field text
"""

import argparse
import json
from pathlib import Path
import random

import config
from judge import load_model, judge_batch
from dataclasses import asdict


def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def append_jsonl(path: Path, rows: list[dict]):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def already_done(output_path: Path) -> set:
    done = set()
    if not output_path.exists():
        return done
    for line in output_path.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["_idx"])
        except Exception:
            pass
    return done


def process_file(
    tok,
    llm,
    input_path,
    output_path,
    text_field,
    batch_size,
    save_every,
    overwrite=False,
):
    # If overwriting, delete existing output so already_done() returns empty
    if overwrite and output_path.exists():
        output_path.unlink()

    total = count_lines(input_path)
    done = already_done(output_path)
    print(f"\n  {input_path.name}: {total} samples, {len(done)} already done")

    batch_rows, batch_docs, batch_idxs = [], [], []
    pending = []
    processed = 0

    for idx, row in enumerate(iter_jsonl(input_path)):
        if idx in done:
            continue

        doc = row.get(text_field, "").strip()
        if not doc:
            row.update({"_idx": idx, "judge": None, "thinking": None})
            pending.append(row)
            continue

        batch_rows.append(row)
        batch_docs.append(doc)
        batch_idxs.append(idx)

        if len(batch_docs) < batch_size:
            continue

        results = judge_batch(tok, llm, batch_docs)
        for row_, idx_, result in zip(batch_rows, batch_idxs, results):
            d = asdict(result)
            thinking = d.pop("thinking", "")
            row_.update({"_idx": idx_, "judge": d, "thinking": thinking})
            pending.append(row_)

        processed += len(batch_docs)
        print(f"    [{input_path.name}] {processed + len(done)}/{total}")
        batch_rows, batch_docs, batch_idxs = [], [], []

        if len(pending) >= save_every:
            append_jsonl(output_path, pending)
            print(f"    Saved {len(pending)} rows → {output_path.name}")
            pending = []

    # flush remaining batch
    if batch_docs:
        results = judge_batch(tok, llm, batch_docs)
        for row_, idx_, result in zip(batch_rows, batch_idxs, results):
            d = asdict(result)
            thinking = d.pop("thinking", "")
            row_.update({"_idx": idx_, "judge": d, "thinking": thinking})
            pending.append(row_)

    if pending:
        append_jsonl(output_path, pending)
        print(f"    Saved final {len(pending)} rows → {output_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", required=True, help="Directory containing input .jsonl files"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory to write scored .jsonl files"
    )
    parser.add_argument(
        "--text-field", default="text", help="Field containing the document text"
    )
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--save-every", type=int, default=config.SAVE_EVERY)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files instead of resuming",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of input files to process (default: all)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_files = sorted(input_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {input_dir}")

    # after sorted(...)
    if args.max_files is not None:
        jsonl_files = random.sample(jsonl_files, min(args.max_files, len(jsonl_files)))

    print(f"Found {len(jsonl_files)} file(s) in {input_dir}")
    print(f"GPUs: {config.NUM_GPUS} — {config.get_parallelism_kwargs()}")

    tok, llm = load_model()

    for input_path in jsonl_files:
        output_path = output_dir / input_path.name  # mirror filename in output dir
        process_file(
            tok,
            llm,
            input_path,
            output_path,
            args.text_field,
            args.batch_size,
            args.save_every,
            args.overwrite,
        )

    print(f"\nAll done. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
