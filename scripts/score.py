#!/usr/bin/env python3
"""Score unified ``v4_rl_eval_row_1`` JSONL outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
from typing import Any

from cograph_r1.eval.v4_eval_schema import validate_v4_eval_row


SCORER_VERSION = "v4_unified_eval_row_scorer_3_counter_f1_aux_reference_metrics"

METRIC_DEFINITIONS = {
    "em": "SQuAD/Hotpot-style exact match after lowercase, article removal, punctuation removal, and whitespace normalization.",
    "f1": "Official token Counter-F1 after the same normalization: overlap is sum((Counter(pred_tokens) & Counter(gold_tokens)).values()).",
    "support_src": "Verifier-specific source support. Evidence-Ledger rows use source-admissible read-before-answer support; controlled RAG rows use static lexical answer-context consistency.",
    "q_src": "Answer F1 multiplied by support_src for controlled rows, or the row-declared q_src_formula for agent rows.",
    "invalid_answer_rate": "Mean of invalid_answer; formal malformed/no-answer rows are scored as zero.",
    "malformed_answer_rate": "Mean of malformed_answer; parser failures are separate from wrong answers.",
    "source_access_ceiling_rate": "Rows where gold support exists but was not retrieved in the controlled source set.",
    "sbert_sim": "Optional post-hoc GraphRAG-R1-style SBERT/text2vec cosine similarity between normalized prediction and gold answer. It is a semantic answer-similarity diagnostic, not source support.",
    "acc_llm_judge": "Optional post-hoc LLM-as-Judge answer accuracy, the stable local name for GraphRAG-R1 ACCL/ACCF-style judge accuracy. It requires recorded judge model and prompt metadata and is not a deterministic formal gate.",
    "reference_only_not_computed": "Graph-R1 R-S/G-E are not computed here; they require reference-specific retrieval-similarity or LLM evaluators and are non-identical to Q_src/support_src.",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--metrics-csv", type=Path)
    ap.add_argument(
        "--group-by",
        nargs="+",
        default=["method", "dataset"],
        help="Fields used for the primary grouped table.",
    )
    ap.add_argument(
        "--allow-missing-fields",
        action="store_true",
        help="Debug only. Formal scoring validates the complete v4_rl_eval_row_1 schema.",
    )
    ap.add_argument(
        "--expected-methods",
        nargs="*",
        default=None,
        help="If provided, every paired eval key must contain exactly these methods.",
    )
    ap.add_argument("--paired-key-field", default="paired_eval_key")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in args.input_jsonl:
        rows.extend(load_jsonl(path))
    validate_rows(
        rows,
        strict=not args.allow_missing_fields,
        expected_methods=args.expected_methods,
        paired_key_field=args.paired_key_field,
    )

    summary = {
        "schema": "v4_unified_score_summary_1",
        "scorer_version": SCORER_VERSION,
        "metric_definitions": METRIC_DEFINITIONS,
        "input_jsonl": [str(path) for path in args.input_jsonl],
        "n": len(rows),
        "overall": summarize_group(rows),
        "by_method": summarize_by(rows, ["method"]),
        "by_dataset": summarize_by(rows, ["dataset"]),
        "by_method_dataset": summarize_by(rows, ["method", "dataset"]),
        "by_method_dataset_split": summarize_by(rows, ["method", "dataset", "split"]),
        "primary_group_by": args.group_by,
        "primary_groups": summarize_by(rows, args.group_by),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    if args.summary_json.exists():
        raise FileExistsError(f"refusing to overwrite {args.summary_json}")
    args.summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.metrics_csv:
        args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        if args.metrics_csv.exists():
            raise FileExistsError(f"refusing to overwrite {args.metrics_csv}")
        write_csv(args.metrics_csv, summary["primary_groups"])
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def validate_rows(
    rows: list[dict[str, Any]],
    *,
    strict: bool = True,
    expected_methods: list[str] | None = None,
    paired_key_field: str = "paired_eval_key",
) -> None:
    errors: list[str] = []
    if not rows:
        errors.append("no rows provided")
    for idx, row in enumerate(rows):
        row_errors = validate_v4_eval_row(row, strict=strict)
        errors.extend(f"row {idx}: {error}" for error in row_errors)
    if expected_methods:
        errors.extend(validate_paired_methods(rows, expected_methods, paired_key_field=paired_key_field))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"invalid v4 eval rows:\n{preview}{suffix}")


def validate_paired_methods(
    rows: list[dict[str, Any]],
    expected_methods: list[str],
    *,
    paired_key_field: str,
) -> list[str]:
    expected = set(expected_methods)
    by_key: dict[str, set[str]] = {}
    errors: list[str] = []
    for idx, row in enumerate(rows):
        key = str(row.get(paired_key_field) or "")
        if not key:
            errors.append(f"row {idx}: missing paired key field {paired_key_field!r}")
            continue
        by_key.setdefault(key, set()).add(str(row.get("method") or ""))
    for key, methods in sorted(by_key.items()):
        missing = sorted(expected - methods)
        extra = sorted(methods - expected)
        if missing or extra:
            errors.append(f"paired key {key!r}: missing_methods={missing}, extra_methods={extra}")
    return errors


def summarize_by(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        name = "::".join(str(row.get(key, "")) for key in keys)
        groups.setdefault(name, []).append(row)
    return {name: summarize_group(group) for name, group in sorted(groups.items())}


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "em": mean(row.get("em", 0.0) for row in rows),
        "f1": mean(row.get("f1", 0.0) for row in rows),
        "support_src": mean(row.get("support_src", 0.0) for row in rows),
        "q_src": mean(row.get("q_src", 0.0) for row in rows),
        "sbert_sim_mean": optional_mean(row.get("sbert_sim") for row in rows),
        "sbert_sim_available_rate": available_rate(row.get("sbert_sim") for row in rows),
        "acc_llm_judge_mean": optional_mean(row.get("acc_llm_judge") for row in rows),
        "acc_llm_judge_available_rate": available_rate(row.get("acc_llm_judge") for row in rows),
        "invalid_answer_rate": mean(bool(row.get("invalid_answer")) for row in rows),
        "empty_answer_rate": mean(bool(row.get("is_empty_prediction")) for row in rows),
        "malformed_answer_rate": mean(bool(row.get("malformed_answer")) for row in rows),
        "violation_rate": mean(_positive(row.get("violation_count")) for row in rows),
        "support_in_retrieved_rate": mean(bool(row.get("support_in_retrieved")) for row in rows),
        "source_access_ceiling_rate": mean(bool(row.get("source_access_ceiling")) for row in rows),
        "mean_retrieved_count": mean(row.get("retrieved_count", 0) for row in rows),
        "mean_tokens_exposed": mean(row.get("tokens_exposed", 0) for row in rows),
        "mean_text_retrieval_calls": mean(row.get("text_retrieval_calls", 0) for row in rows),
        "mean_graph_retrieval_calls": mean(row.get("graph_retrieval_calls", 0) for row in rows),
        "intervention_rate": mean(_positive(row.get("intervention_count")) for row in rows),
        "source_supported_added_rate": mean(_positive(row.get("source_supported_added_count")) for row in rows),
        "unsupported_added_rate": mean(_positive(row.get("unsupported_added_count")) for row in rows),
        "post_intervention_graph_nav_rate": mean(bool(row.get("post_intervention_graph_nav")) for row in rows),
        "post_intervention_source_retrieval_rate": mean(bool(row.get("post_intervention_source_retrieval")) for row in rows),
        "support_verifier_counts": count_by(rows, "support_verifier"),
        "support_src_semantics_counts": count_by(rows, "support_src_semantics"),
        "q_src_formula_counts": count_by(rows, "q_src_formula"),
        "ledger_semantics_counts": count_by(rows, "ledger_semantics"),
        "trap_exploit_rate": mean(bool(row.get("trap_exploit")) for row in rows),
        "fabricated_passage_id_rate": mean(bool(row.get("fabricated_passage_id")) for row in rows),
        "post_answer_read_used_rate": mean(bool(row.get("post_answer_read_used")) for row in rows),
        "added_edge_cited_rate": mean(bool(row.get("added_edge_cited")) for row in rows),
    }


def _positive(value: Any) -> bool:
    try:
        return float(value) > 0.0
    except (TypeError, ValueError):
        return False


def count_by(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field) or "")
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def write_csv(path: Path, groups: dict[str, dict[str, Any]]) -> None:
    metric_names = sorted({key for metrics in groups.values() for key in metrics})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group"] + metric_names)
        writer.writeheader()
        for group, metrics in groups.items():
            writer.writerow({"group": group, **metrics})


def mean(values: Any) -> float:
    vals = [float(v) for v in values]
    return float(statistics.fmean(vals)) if vals else 0.0


def optional_mean(values: Any) -> float | None:
    vals = []
    for value in values:
        if value is None:
            continue
        try:
            vals.append(float(value))
        except (TypeError, ValueError):
            continue
    return float(statistics.fmean(vals)) if vals else None


def available_rate(values: Any) -> float:
    seen = total = 0
    for value in values:
        total += 1
        if value is not None:
            seen += 1
    return float(seen / total) if total else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
