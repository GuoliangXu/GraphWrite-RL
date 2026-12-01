#!/usr/bin/env python3
"""Build blinded semantic-support judge packets from paired held-out runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable


SCHEMA_VERSION = "v4_semantic_support_packet_v1"
DEFAULT_SEED = 20260719


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-rows", type=Path, required=True)
    parser.add_argument("--f1-only-rows", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--packets-jsonl", type=Path, required=True)
    parser.add_argument("--private-map-jsonl", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_packets(
        full_rows_path=args.full_rows,
        f1_only_rows_path=args.f1_only_rows,
        source_root=args.source_root,
        packets_path=args.packets_jsonl,
        private_map_path=args.private_map_jsonl,
        manifest_path=args.manifest_json,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def build_packets(
    *,
    full_rows_path: Path,
    f1_only_rows_path: Path,
    source_root: Path,
    packets_path: Path,
    private_map_path: Path,
    manifest_path: Path,
    seed: int,
) -> dict[str, Any]:
    arm_rows = {
        "full": load_jsonl(full_rows_path),
        "f1_only": load_jsonl(f1_only_rows_path),
    }
    validate_paired_rows(arm_rows)
    sources = load_sources(source_root)

    rng = random.Random(seed)
    arm_key_pairs = [
        (arm, str(row["paired_eval_key"]))
        for arm, rows in arm_rows.items()
        for row in rows
    ]
    opaque_ids = {
        pair: f"ssp-{rng.getrandbits(128):032x}"
        for pair in sorted(arm_key_pairs)
    }

    packets: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    missing_source_ids: set[str] = set()
    invalid_preanswer_citations = 0
    zero_valid_source_packets = 0

    for arm, rows in arm_rows.items():
        for row in rows:
            paired_key = str(row["paired_eval_key"])
            packet_id = opaque_ids[(arm, paired_key)]
            cited_ids = unique_strings(row.get("cited_passage_ids", []))
            ledger_ids = set(unique_strings(row.get("ledger_passage_ids", [])))
            valid_ids = [source_id for source_id in cited_ids if source_id in ledger_ids]
            invalid_ids = [source_id for source_id in cited_ids if source_id not in ledger_ids]
            invalid_preanswer_citations += len(invalid_ids)
            if not valid_ids:
                zero_valid_source_packets += 1

            packet_sources = []
            for source_number, source_id in enumerate(valid_ids, start=1):
                source = sources.get(source_id)
                if source is None:
                    missing_source_ids.add(source_id)
                    continue
                packet_sources.append(
                    {
                        "source_number": source_number,
                        "title": str(source.get("title", "")),
                        "text": str(source.get("text") or source.get("passage") or ""),
                    }
                )

            packets.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "packet_id": packet_id,
                    "question": str(row.get("question", "")),
                    "model_answer": str(row.get("prediction", "")),
                    "sources": packet_sources,
                }
            )
            private_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "packet_id": packet_id,
                    "arm": arm,
                    "dataset": str(row.get("dataset", "")),
                    "paired_eval_key": paired_key,
                    "question_id": str(row.get("question_id", "")),
                    "original_cited_passage_ids": cited_ids,
                    "valid_preanswer_cited_passage_ids": valid_ids,
                    "invalid_preanswer_cited_passage_ids": invalid_ids,
                    "lexical_support": float(row.get("support_src", 0.0) or 0.0),
                    "citation_valid": bool(row.get("citation_valid", False)),
                    "em": float(row.get("em", 0.0) or 0.0),
                    "f1": float(row.get("f1", 0.0) or 0.0),
                    "source_eval_rows": str(
                        full_rows_path if arm == "full" else f1_only_rows_path
                    ),
                }
            )

    if missing_source_ids:
        preview = ", ".join(sorted(missing_source_ids)[:10])
        raise ValueError(f"{len(missing_source_ids)} cited source ids are missing: {preview}")

    rng.shuffle(packets)
    packets_path.parent.mkdir(parents=True, exist_ok=True)
    private_map_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(packets_path, packets)
    write_jsonl(private_map_path, private_rows)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "packet_count": len(packets),
        "paired_key_count": len(arm_rows["full"]),
        "arm_counts": {arm: len(rows) for arm, rows in arm_rows.items()},
        "dataset_counts_per_arm": dataset_counts(arm_rows),
        "source_index_count": len(sources),
        "invalid_preanswer_citation_count": invalid_preanswer_citations,
        "zero_valid_source_packet_count": zero_valid_source_packets,
        "packets_jsonl": str(packets_path),
        "packets_sha256": sha256_file(packets_path),
        "private_map_jsonl": str(private_map_path),
        "private_map_sha256": sha256_file(private_map_path),
        "input_files": {
            "full_rows": file_record(full_rows_path),
            "f1_only_rows": file_record(f1_only_rows_path),
            "source_files": [
                file_record(path)
                for path in sorted(source_root.glob("*/source_spans.jsonl"))
            ],
        },
        "judge_visible_fields": [
            "schema_version",
            "packet_id",
            "question",
            "model_answer",
            "sources.source_number",
            "sources.title",
            "sources.text",
        ],
        "explicitly_hidden_fields": [
            "arm",
            "gold_answer",
            "em",
            "f1",
            "q_src",
            "support_src",
            "citation_valid",
            "run_id",
            "checkpoint",
        ],
        "source_policy": (
            "Only cited passages present in the pre-answer Evidence Ledger are "
            "included in judge-visible packets."
        ),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def validate_paired_rows(arm_rows: dict[str, list[dict[str, Any]]]) -> None:
    key_sets: dict[str, set[str]] = {}
    for arm, rows in arm_rows.items():
        keys = [str(row.get("paired_eval_key", "")) for row in rows]
        if any(not key for key in keys):
            raise ValueError(f"{arm} contains an empty paired_eval_key")
        if len(keys) != len(set(keys)):
            raise ValueError(f"{arm} contains duplicate paired_eval_key values")
        key_sets[arm] = set(keys)
    if key_sets["full"] != key_sets["f1_only"]:
        only_full = sorted(key_sets["full"] - key_sets["f1_only"])[:5]
        only_f1 = sorted(key_sets["f1_only"] - key_sets["full"])[:5]
        raise ValueError(
            f"paired keys differ; only_full={only_full}, only_f1_only={only_f1}"
        )


def load_sources(source_root: Path) -> dict[str, dict[str, Any]]:
    paths = sorted(source_root.glob("*/source_spans.jsonl"))
    if not paths:
        raise ValueError(f"no source_spans.jsonl files found under {source_root}")
    sources: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in load_jsonl(path):
            source_id = str(row.get("span_id", ""))
            if not source_id:
                raise ValueError(f"source row without span_id in {path}")
            if source_id in sources:
                raise ValueError(f"duplicate span_id: {source_id}")
            sources[source_id] = row
    return sources


def dataset_counts(
    arm_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for arm, rows in arm_rows.items():
        counts: dict[str, int] = {}
        for row in rows:
            dataset = str(row.get("dataset", ""))
            counts[dataset] = counts.get(dataset, 0) + 1
        result[arm] = dict(sorted(counts.items()))
    return result


def unique_strings(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


if __name__ == "__main__":
    main()
