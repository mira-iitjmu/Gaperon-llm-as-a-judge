import os
import json
from collections import Counter
import sys

# Metrics to track
METRICS = [
    "clarity",
    "coherence",
    "grammar",
    "depth",
    "usefulness",
    "overall",
]

# Allowed values
VALUES = {"low", "medium", "high", "unknown"}


def process_directory(directory_path):
    # Initialize counters
    metric_counts = {metric: Counter() for metric in METRICS}
    total_counts = {metric: 0 for metric in METRICS}

    # Iterate through all jsonl files
    for filename in os.listdir(directory_path):
        if filename.endswith(".jsonl"):
            filepath = os.path.join(directory_path, filename)

            with open(filepath, "r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, 1):
                    try:
                        data = json.loads(line)
                        if data["judge"]:
                            for metric in METRICS:
                                value = str(
                                    data["judge"].get(metric, "unknown")
                                ).lower()

                                if value not in VALUES:
                                    value = "unknown"

                                metric_counts[metric][value] += 1
                                total_counts[metric] += 1

                    except json.JSONDecodeError:
                        print(f"Skipping invalid JSON in {filename}:{line_number}")

    return metric_counts, total_counts


def compute_percentages(metric_counts, total_counts):
    percentages = {}

    for metric in METRICS:
        total = total_counts[metric]
        percentages[metric] = {}

        for value in VALUES:
            count = metric_counts[metric][value]
            percent = (count / total * 100) if total > 0 else 0.0
            percentages[metric][value] = round(percent, 2)

    return percentages


def print_table(percentages, total_counts):
    header = ["Metric", "Low (%)", "Medium (%)", "High (%)", "Unknown (%)", "Total"]
    print("{:<15} {:>10} {:>12} {:>10} {:>12} {:>8}".format(*header))
    print("-" * 70)

    for metric in METRICS:
        row = [
            metric,
            percentages[metric]["low"],
            percentages[metric]["medium"],
            percentages[metric]["high"],
            percentages[metric]["unknown"],
            total_counts[metric],
        ]
        print("{:<15} {:>10.2f} {:>12.2f} {:>10.2f} {:>12.2f} {:>8}".format(*row))


def main():
    if len(sys.argv) != 2:
        print("Usage: python check_metrics.py <directory_path>")
        sys.exit(1)

    directory_path = sys.argv[1]

    metric_counts, total_counts = process_directory(directory_path)
    percentages = compute_percentages(metric_counts, total_counts)

    # Print results
    for metric in METRICS:
        print(f"\n{metric.upper()} (total: {total_counts[metric]})")
        for value in sorted(VALUES):
            print(f"  {value:8s}: {percentages[metric][value]:6.2f}%")

    print_table(percentages, total_counts)


if __name__ == "__main__":
    main()
