# LLM-as-a-Judge Quality Tagging

This project generates quality tags for text using an LLM as a judge.  
It evaluates content across the following dimensions:

- Grammar
- Clarity
- Coherence
- Depth of information
- Usefulness
- Overall quality

Each dimension is labeled as: `low`, `medium`, or `high`.

## Approach

- An LLM is used to label a **sample dataset**.
- A BERT model is then trained on these labels to scale tagging efficiently across larger datasets. (This is in a different repo)
- Outputs are structured with **Pydantic**, achieving >99% parsing reliability.

## Setup

If not using `sky`, install dependencies with:

```sh
pip install uv
uv sync
```

## Main Script

Processes `.jsonl` files containing a text field and adds quality tags.

Input: Directory of `.jsonl` files
Output: Tagged `.jsonl` files (same filenames)

```sh
uv run main.py \
  --input-dir <path/to/input> \
  --output-dir <path/to/output> \
  [--text-field text]
```

## Helper Scripts

- `download_data.py`

Streams and samples datasets from Hugging Face, then writes them as sharded JSONL files.

```sh
uv run download_data.py \
  --download_dir ./data \
  --csv_path datasets.csv \
  [--seed 42] \
  [--shard_size 10000] \
  [--num_workers 4]
```

- `download_models.py`

Downloads models listed in a CSV and stores them in the specified model directory.

```sh
uv run download_models.py |
    --manifest <path/to/manifest> |
    --models-dir <path/to/dir> |
    [--max-workers 4]
```

## Notes

- Designed for scalable dataset labeling workflows.
- LLM is used only for initial labeling to reduce cost and latency.
