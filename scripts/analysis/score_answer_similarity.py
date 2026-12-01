#!/usr/bin/env python3
"""Recompute final E5 PopQA English SBERT diagnostics from eval rows.

This is a post-hoc paper diagnostic. It never changes eval rows in place and
refuses to overwrite an existing output directory. The metric is intentionally
named separately from the older GraphRAG-R1/text2vec helper to avoid mixing the
Chinese text2vec diagnostic with the English MiniLM diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import string
from typing import Any


METRIC_VERSION = "sbert_english_all_minilm_l6_v2_cosine_v1"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--input", action="append", default=[], metavar="METHOD=PATH")
    ap.add_argument("--expected-sha256", action="append", default=[], metavar="METHOD=SHA256")
    ap.add_argument("--expected-n", type=int, default=1000)
    ap.add_argument("--sbert-model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=128)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output dir: {args.output_dir}")
    inputs = parse_pairs(args.input, "input")
    expected_sha = parse_pairs(args.expected_sha256, "expected-sha256")
    if not inputs:
        raise ValueError("at least one --input METHOD=PATH is required")

    rows_by_method: dict[str, list[dict[str, Any]]] = {}
    input_audit = []
    for method, path_str in inputs.items():
        path = Path(path_str)
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if method in expected_sha and sha != expected_sha[method]:
            raise ValueError(f"{method}: expected SHA256 {expected_sha[method]}, got {sha}")
        rows = load_jsonl(path)
        if len(rows) != args.expected_n:
            raise ValueError(f"{method}: expected {args.expected_n} rows, got {len(rows)}")
        rows_by_method[method] = rows
        input_audit.append(
            {
                "method": method,
                "path": str(path),
                "rows": len(rows),
                "sha256": sha,
                "expected_sha256": expected_sha.get(method),
            }
        )

    model = load_sbert(args.sbert_model)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "sbert_rows").mkdir()
    (args.output_dir / "summaries").mkdir()

    summaries = []
    row_output_audit = []
    for method, rows in rows_by_method.items():
        enriched = enrich_rows(rows, model, args.sbert_model, args.batch_size)
        row_path = args.output_dir / "sbert_rows" / f"{method}.english_sbert.jsonl"
        write_jsonl(row_path, enriched)
        row_sha = sha256_path(row_path)
        summary = build_summary(method, enriched)
        summary_path = args.output_dir / "summaries" / f"{method}.summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        summaries.append(summary)
        row_output_audit.append(
            {
                "method": method,
                "rows_path": str(row_path),
                "rows_sha256": row_sha,
                "summary_path": str(summary_path),
                "summary_sha256": sha256_path(summary_path),
            }
        )

    csv_path = args.output_dir / "e5_sbert_english_metrics.csv"
    write_metrics_csv(csv_path, summaries)
    md_path = args.output_dir / "e5_sbert_english_metrics.md"
    write_metrics_md(md_path, summaries)

    manifest = {
        "schema": "v4_e5_final_english_sbert_manifest_1",
        "metric_version": METRIC_VERSION,
        "sbert_model": args.sbert_model,
        "expected_n": args.expected_n,
        "input_audit": input_audit,
        "outputs": row_output_audit,
        "metrics_csv": str(csv_path),
        "metrics_csv_sha256": sha256_path(csv_path),
        "metrics_md": str(md_path),
        "metrics_md_sha256": sha256_path(md_path),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    audit = {
        "schema": "v4_e5_final_english_sbert_audit_1",
        "status": "pass",
        "no_overwrite": True,
        "output_dir": str(args.output_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_path(manifest_path),
        "methods": [s["method"] for s in summaries],
    }
    audit_path = args.output_dir / "post_sbert_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "metrics_csv": str(csv_path)}, indent=2))
    return 0


def parse_pairs(values: list[str], name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--{name} must be METHOD=VALUE, got {value!r}")
        key, val = value.split("=", 1)
        if not key or not val:
            raise ValueError(f"--{name} must be METHOD=VALUE, got {value!r}")
        out[key] = val
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_sbert(model_name_or_path: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence_transformers is required") from exc
    return SentenceTransformer(model_name_or_path)


def enrich_rows(
    rows: list[dict[str, Any]],
    model: Any,
    model_name_or_path: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    all_texts: list[str] = []
    normalized_pairs: list[tuple[str, list[str]]] = []
    for row in rows:
        pred = normalize_answer(row.get("prediction", ""))
        golds = [normalize_answer(gold) for gold in gold_answers(row)]
        golds = [gold for gold in golds if gold]
        normalized_pairs.append((pred, golds))
        if pred:
            all_texts.append(pred)
        all_texts.extend(golds)

    unique_texts = sorted(set(all_texts))
    embeddings = {}
    if unique_texts:
        matrix = model.encode(
            unique_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = {text: matrix[idx] for idx, text in enumerate(unique_texts)}

    enriched = []
    for row, (pred, golds) in zip(rows, normalized_pairs, strict=True):
        score = 0.0
        if pred and golds and pred in embeddings:
            pred_vec = embeddings[pred]
            score = max(float(pred_vec @ embeddings[gold]) for gold in golds if gold in embeddings)
        out = dict(row)
        out.update(
            {
                "sbert_sim": score,
                "sbert_metric_version": METRIC_VERSION,
                "sbert_model": model_name_or_path,
            }
        )
        enriched.append(out)
    return enriched


def gold_answers(row: dict[str, Any]) -> list[str]:
    for key in ("gold_answers", "answers"):
        value = row.get(key)
        if isinstance(value, list):
            return [str(x) for x in value]
    value = row.get("gold_answer")
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value or "")]


def normalize_answer(value: object) -> str:
    text = bool_mapping(value).replace("_", " ").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    exclude = set(string.punctuation + "\u2018\u2019\u00b4`")
    text = "".join(ch if ch not in exclude else " " for ch in text)
    return " ".join(text.split())


def bool_mapping(value: object) -> str:
    if value is True or value == "True":
        return "yes"
    if value is False or value == "False":
        return "no"
    return str(value or "")


def build_summary(method: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "method": method,
        "n": len(rows),
        "em": optional_mean(row.get("em") for row in rows),
        "f1": optional_mean(row.get("f1") for row in rows),
        "q_src": optional_mean(row.get("q_src") for row in rows),
        "support_src": optional_mean(row.get("support_src") for row in rows),
        "sbert_sim": optional_mean(row.get("sbert_sim") for row in rows),
        "sbert_sim_available_rate": available_rate(row.get("sbert_sim") for row in rows),
        "sbert_metric_version": METRIC_VERSION,
    }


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_metrics_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    fields = ["method", "n", "em", "f1", "q_src", "support_src", "sbert_sim", "sbert_sim_available_rate"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(summaries, key=lambda x: str(x["method"])):
            writer.writerow({field: row.get(field) for field in fields})


def write_metrics_md(path: Path, summaries: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    lines = [
        "# Final E5 PopQA-1000 English SBERT",
        "",
        f"Metric version: `{METRIC_VERSION}`.",
        "",
        "| Method | N | EM | F1 | Q_src | Support | English SBERT |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(summaries, key=lambda x: str(x["method"])):
        lines.append(
            "| {method} | {n} | {em} | {f1} | {q_src} | {support_src} | {sbert_sim} |".format(
                method=row["method"],
                n=row["n"],
                em=fmt_pct(row.get("em")),
                f1=fmt_pct(row.get("f1")),
                q_src=fmt_pct(row.get("q_src")),
                support_src=fmt_pct(row.get("support_src")),
                sbert_sim=fmt_pct(row.get("sbert_sim")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_pct(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.2f}"


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
