"""Recompute paired EM, F1 and support differences on published question-level rows."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def read_scores(path: Path, metric: str, dataset: str | None) -> dict[tuple[str, str], float]:
    open_file = gzip.open if path.suffix == ".gz" else open
    scores = {}
    with open_file(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if dataset and row["dataset"] != dataset:
                continue
            key = (row["dataset"], row["question_id"])
            if key in scores:
                raise ValueError(f"Duplicate question in {path}: {key}")
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise ValueError(f"{metric} is outside [0, 1] for {key}")
            scores[key] = value
    if not scores:
        raise ValueError(f"No matching rows in {path}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--metric", choices=("em", "f1", "q_src", "support_src"), default="f1")
    parser.add_argument("--dataset")
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--resamples", type=int, default=20000)
    args = parser.parse_args()
    if args.resamples <= 0:
        parser.error("--resamples must be positive")
    left = read_scores(args.left, args.metric, args.dataset)
    right = read_scores(args.right, args.metric, args.dataset)
    if left.keys() != right.keys():
        raise ValueError("The inputs contain different questions")
    keys = sorted(left)
    differences = np.array([100 * (left[key] - right[key]) for key in keys])
    rng = np.random.default_rng(args.seed)
    means = np.empty(args.resamples)
    for start in range(0, args.resamples, 250):
        end = min(start + 250, args.resamples)
        indices = rng.integers(len(keys), size=(end - start, len(keys)))
        means[start:end] = differences[indices].mean(axis=1)
    ci = np.quantile(means, [0.025, 0.975])
    print(json.dumps({
        "paired_questions": len(keys),
        "metric": args.metric,
        "difference_points_left_minus_right": float(differences.mean()),
        "percentile_95_ci_points": ci.tolist(),
        "bootstrap_seed": args.seed,
        "resamples": args.resamples,
    }, indent=2))


if __name__ == "__main__":
    main()
