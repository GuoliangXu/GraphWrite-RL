#!/usr/bin/env python3
"""Analyze blinded semantic-support judgments with paired uncertainty."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any, Callable


BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_SEED = 20260719


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-map-jsonl", type=Path, required=True)
    parser.add_argument("--anthropic-jsonl", type=Path, required=True)
    parser.add_argument("--hhem-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES
    )
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    private_rows = index_unique(load_jsonl(args.private_map_jsonl), "packet_id")
    anthropic_rows = index_unique(load_jsonl(args.anthropic_jsonl), "packet_id")
    hhem_rows = index_unique(load_jsonl(args.hhem_jsonl), "packet_id")
    packet_ids = set(private_rows)
    if set(anthropic_rows) != packet_ids or set(hhem_rows) != packet_ids:
        raise ValueError("private map, Anthropic, and HHEM packet ids must match")

    merged = [
        {
            **private_rows[packet_id],
            **anthropic_rows[packet_id],
            **hhem_rows[packet_id],
            "semantic_support_strict": float(
                anthropic_rows[packet_id].get("label") == "fully_supported"
            ),
        }
        for packet_id in sorted(packet_ids)
    ]
    groups = [
        ("overall", merged),
        *[
            (dataset, [row for row in merged if row["dataset"] == dataset])
            for dataset in sorted({str(row["dataset"]) for row in merged})
        ],
    ]

    metrics_rows = []
    paired_rows = []
    rng = random.Random(args.bootstrap_seed)
    for group_name, rows in groups:
        for arm in ("full", "f1_only"):
            arm_rows = [row for row in rows if row["arm"] == arm]
            metrics_rows.append(arm_metrics(group_name, arm, arm_rows))
        paired_rows.extend(
            paired_metrics(
                group_name,
                rows,
                replicates=args.bootstrap_replicates,
                rng=rng,
            )
        )

    agreement = agreement_metrics(merged)
    lexical_calibration = lexical_calibration_metrics(merged)
    summary = {
        "n": len(merged),
        "bootstrap": {
            "method": "paired percentile bootstrap over paired_eval_key",
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
        },
        "metrics": metrics_rows,
        "paired_differences_full_minus_f1_only": paired_rows,
        "anthropic_hhem_agreement": agreement,
        "lexical_support_against_anthropic_strict": lexical_calibration,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(args.metrics_csv, metrics_rows)
    write_csv(args.paired_csv, paired_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def arm_metrics(group: str, arm: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "group": group,
        "arm": arm,
        "n": len(rows),
        "semantic_support_strict": mean(
            [float(row["semantic_support_strict"]) for row in rows]
        ),
        "hhem_consistency_score": mean(
            [float(row["hhem_consistency_score"]) for row in rows]
        ),
        "hhem_consistent_at_0_5": mean(
            [float(bool(row["hhem_consistent_at_0_5"])) for row in rows]
        ),
        "lexical_support": mean([float(row["lexical_support"]) for row in rows]),
        "anthropic_unjudgeable_rate": mean(
            [float(row["label"] == "unjudgeable") for row in rows]
        ),
    }


def paired_metrics(
    group: str,
    rows: list[dict[str, Any]],
    *,
    replicates: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault(str(row["paired_eval_key"]), {})[str(row["arm"])] = row
    if any(set(pair) != {"full", "f1_only"} for pair in by_key.values()):
        raise ValueError(f"{group} contains incomplete arm pairs")

    result = []
    specifications: list[tuple[str, Callable[[dict[str, Any]], float]]] = [
        ("semantic_support_strict", lambda row: float(row["semantic_support_strict"])),
        ("hhem_consistency_score", lambda row: float(row["hhem_consistency_score"])),
        (
            "hhem_consistent_at_0_5",
            lambda row: float(bool(row["hhem_consistent_at_0_5"])),
        ),
        ("lexical_support", lambda row: float(row["lexical_support"])),
    ]
    for metric, getter in specifications:
        deltas = [
            getter(pair["full"]) - getter(pair["f1_only"])
            for pair in by_key.values()
        ]
        low, high = paired_bootstrap_ci(deltas, replicates=replicates, rng=rng)
        result.append(
            {
                "group": group,
                "metric": metric,
                "n_pairs": len(deltas),
                "full_minus_f1_only": mean(deltas),
                "ci_95_low": low,
                "ci_95_high": high,
            }
        )
    return result


def paired_bootstrap_ci(
    deltas: list[float], *, replicates: int, rng: random.Random
) -> tuple[float, float]:
    if not deltas:
        raise ValueError("paired bootstrap requires non-empty deltas")
    n = len(deltas)
    means = sorted(
        mean([deltas[rng.randrange(n)] for _ in range(n)])
        for _ in range(replicates)
    )
    return percentile(means, 0.025), percentile(means, 0.975)


def agreement_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = [
        (
            bool(row["semantic_support_strict"]),
            bool(row["hhem_consistent_at_0_5"]),
        )
        for row in rows
    ]
    observed = mean([float(left == right) for left, right in pairs])
    left_positive = mean([float(left) for left, _ in pairs])
    right_positive = mean([float(right) for _, right in pairs])
    expected = (
        left_positive * right_positive
        + (1.0 - left_positive) * (1.0 - right_positive)
    )
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else 0.0
    return {
        "n": len(pairs),
        "observed_agreement": observed,
        "cohen_kappa": kappa,
        "anthropic_strict_positive_rate": left_positive,
        "hhem_positive_rate": right_positive,
    }


def lexical_calibration_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = bool(float(row["lexical_support"]) > 0.0)
        semantic = bool(row["semantic_support_strict"])
        if predicted and semantic:
            tp += 1
        elif predicted and not semantic:
            fp += 1
        elif not predicted and semantic:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(rows),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
    }


def index_unique(
    rows: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    result = {str(row[key]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {key} values")
    return result


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
