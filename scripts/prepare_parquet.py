#!/usr/bin/env python3
"""Build formal V4-RL verl parquets from the frozen P0 split manifest.

This replaces FE-only parquet builders for formal training preparation.  It
uses frozen ``formal_train/dev/test`` ids, supports multiple datasets, and
keeps the V3.2 open-retrieval contract: the row contains question/answer,
support ids, and metadata, but never copies raw source text or row-local oracle
answer spans into the training payload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.stage2_prepare_verl_v32_data import materialize_row
except ModuleNotFoundError:
    from stage2_prepare_verl_v32_data import materialize_row


DEFAULT_DATASETS = ("2wiki", "hotpotqa", "musique")
SPLITS = ("formal_train", "dev", "test")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--agent-name", default="cograph_v32")
    ap.add_argument("--prefix", default="v4rl_formal")
    ap.add_argument("--require-support-labels", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--allow-support-filtering",
        action="store_true",
        help="Debug only. Formal mode fails if frozen split rows lack support labels.",
    )
    ap.add_argument("--limit-formal-train-per-dataset", type=int)
    ap.add_argument("--limit-dev-per-dataset", type=int)
    ap.add_argument("--limit-test-per-dataset", type=int)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pip install pandas pyarrow") from None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_json(args.split_manifest)
    summary: dict[str, Any] = {
        "schema": "v4_formal_verl_parquets_1",
        "data_dir": str(args.data_dir),
        "split_manifest": str(args.split_manifest),
        "out_dir": str(args.out_dir),
        "datasets": {},
        "files": {},
        "splits": list(args.splits),
        "require_support_labels": bool(args.require_support_labels),
        "allow_support_filtering": bool(args.allow_support_filtering),
        "limits": {
            "formal_train": args.limit_formal_train_per_dataset,
            "dev": args.limit_dev_per_dataset,
            "test": args.limit_test_per_dataset,
        },
        "contract": (
            "formal V4-RL verl rows; payload excludes raw source text and oracle "
            "answer spans; AgentLoop loads public source_spans.jsonl by dataset"
        ),
    }
    mixed: dict[str, list[dict[str, Any]]] = {split: [] for split in args.splits}

    for dataset in args.datasets:
        if dataset not in manifest:
            raise KeyError(f"dataset {dataset!r} missing from split manifest")
        dataset_summary: dict[str, Any] = {}
        for split in args.splits:
            rows = load_dataset_split_rows(args.data_dir, dataset, split)
            selected = select_split_rows(
                rows,
                manifest=manifest[dataset],
                split=split,
                limit=limit_for_split(args, split),
                require_support=args.require_support_labels,
                allow_support_filtering=args.allow_support_filtering,
                dataset=dataset,
            )
            materialized = [
                materialize_row(
                    row,
                    data_dir=args.data_dir,
                    agent_name=args.agent_name,
                    row_index=idx,
                    source_row_index=row.get("source_row_index", row.get("row_index", idx)),
                )
                for idx, row in enumerate(selected)
            ]
            out_path = args.out_dir / f"{args.prefix}_{dataset}_{split}_n{len(materialized)}.parquet"
            write_parquet(pd, out_path, materialized)
            summary["files"][f"{dataset}_{split}"] = str(out_path)
            mixed[split].extend(materialized)
            dataset_summary[split] = {
                "available_rows": len(rows),
                "selected_rows": len(selected),
                "with_support_selected": count_with_support(selected),
                "out": str(out_path),
            }
        summary["datasets"][dataset] = dataset_summary

    for split in args.splits:
        path = args.out_dir / f"{args.prefix}_mixed_{split}_n{len(mixed[split])}.parquet"
        write_parquet(pd, path, mixed[split])
        summary["files"][f"mixed_{split}"] = str(path)
        summary[f"mixed_{split}_n"] = len(mixed[split])

    summary_path = args.out_dir / f"{args.prefix}_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def load_dataset_split_rows(data_dir: Path, dataset: str, split: str) -> list[dict[str, Any]]:
    if split == "test":
        path = data_dir / dataset / "questions_test20.jsonl"
    else:
        path = data_dir / dataset / "questions_train80.jsonl"
    rows = load_jsonl(path)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        row = dict(row)
        row.setdefault("dataset", dataset)
        row.setdefault("source_row_index", idx)
        out.append(row)
    return out


def select_split_rows(
    rows: list[dict[str, Any]],
    *,
    manifest: dict[str, Any],
    split: str,
    limit: int | None,
    require_support: bool,
    allow_support_filtering: bool,
    dataset: str,
) -> list[dict[str, Any]]:
    ids = split_ids(manifest, split)
    by_id = {row_id(row): row for row in rows}
    missing_ids = [qid for qid in ids if qid not in by_id]
    if missing_ids:
        raise ValueError(f"{dataset}/{split}: split manifest ids missing from source rows: {missing_ids[:10]}")
    selected = [by_id[qid] for qid in ids]
    if require_support:
        missing_support = [row_id(row) for row in selected if not support_span_ids(row)]
        if missing_support and not allow_support_filtering:
            raise ValueError(
                f"{dataset}/{split}: rows missing support labels under formal mode: {missing_support[:10]}"
            )
        if missing_support:
            selected = [row for row in selected if support_span_ids(row)]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"{dataset}/{split}: no rows selected after support/limit filters")
    return selected


def split_ids(manifest: dict[str, Any], split: str) -> list[str]:
    if split == "formal_train":
        return [str(x) for x in manifest["formal_train_ids"]]
    if split == "dev":
        return [str(x) for x in manifest["dev_ids"]]
    return [str(x) for x in manifest["test_ids"]]


def limit_for_split(args: argparse.Namespace, split: str) -> int | None:
    if split == "formal_train":
        return args.limit_formal_train_per_dataset
    if split == "dev":
        return args.limit_dev_per_dataset
    return args.limit_test_per_dataset


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("question_id") or row.get("qid") or row.get("id") or "")


def support_span_ids(row: dict[str, Any]) -> list[str]:
    hidden = row.get("hidden_labels") or {}
    return [str(x) for x in hidden.get("support_span_ids") or row.get("support_span_ids") or []]


def count_with_support(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if support_span_ids(row))


def write_parquet(pd: Any, path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
