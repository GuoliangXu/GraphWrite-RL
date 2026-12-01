#!/usr/bin/env python3
"""Prepare V3.2 open-retrieval rows for verl AgentLoop training/smoke.

The output uses ``agent_name=cograph_v32`` and carries a serialized ``v32_row``.
The AgentLoop reconstructs the episode from public source corpus files under:

    DATA_DIR/<dataset>/source_spans.jsonl

This script does not copy row-local answer spans into the payload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


V32_PLACEHOLDER_SYSTEM = "V3.2 open retrieval AgentLoop owns the interactive prompt."


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="2wiki")
    ap.add_argument("--split", default="train80", choices=("train80", "test20"))
    ap.add_argument("--input-jsonl", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--agent-name", default="cograph_v32")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pip install pandas pyarrow") from None

    rows = load_rows(args)
    out_rows = [
        materialize_row(
            row,
            data_dir=args.data_dir,
            agent_name=args.agent_name,
            row_index=idx,
            source_row_index=row.get("source_row_index", row.get("row_index", idx)),
        )
        for idx, row in enumerate(rows)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out_rows)
    df.to_parquet(args.out, index=False)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n": int(len(df)),
                "data_dir": str(args.data_dir),
                "dataset": args.dataset,
                "split": args.split,
                "agent_name": args.agent_name,
                "columns": list(df.columns),
                "source_contract": "V3.2 AgentLoop loads public source_spans.jsonl; v32_row does not contain oracle answer spans",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    path = args.input_jsonl or args.data_dir / args.dataset / f"questions_{args.split}.jsonl"
    rows = load_jsonl(path)
    if args.dataset:
        rows = [r for r in rows if str(r.get("dataset") or args.dataset) == args.dataset or "dataset" not in r]
    return rows[: args.limit] if args.limit is not None else rows


def materialize_row(
    row: dict[str, Any],
    *,
    data_dir: Path,
    agent_name: str,
    row_index: int | None = None,
    source_row_index: Any = None,
) -> dict[str, Any]:
    dataset = str(row.get("dataset") or "2wiki")
    question_id = str(row.get("question_id") or row.get("qid") or "")
    question = str(row.get("question") or "")
    answer = str(row.get("answer") or "")
    if not question_id or not question or not answer:
        raise ValueError(f"V3.2 row missing question_id/question/answer: {row!r}")
    payload = {
        "dataset": dataset,
        "question_id": question_id,
        "row_index": _optional_int(row_index),
        "source_row_index": _optional_int(source_row_index),
        "question": question,
        "answer": answer,
        "initial_edges": normalize_edges(row.get("initial_edges") or []),
        "support_span_ids": list((row.get("hidden_labels") or {}).get("support_span_ids") or row.get("support_span_ids") or []),
    }
    raw_prompt = compact_json(
        [
            {"role": "system", "content": V32_PLACEHOLDER_SYSTEM},
            {"role": "user", "content": question},
        ]
    )
    return {
        "qid": question_id,
        "question_id": question_id,
        "row_index": _optional_int(row_index),
        "source_row_index": _optional_int(source_row_index),
        "dataset": dataset,
        "question": question,
        "answer": answer,
        "ground_truth": answer,
        "prompt": question,
        "raw_prompt": raw_prompt,
        "agent_name": agent_name,
        "data_source": f"{dataset}_v32_open_retrieval",
        "data_dir": str(data_dir),
        "v32_row": compact_json(payload),
    }


def normalize_edges(value: Any) -> list[list[str]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    out: list[list[str]] = []
    if isinstance(value, (list, tuple)):
        for edge in value:
            if isinstance(edge, (list, tuple)) and len(edge) >= 3:
                out.append([str(edge[0]), str(edge[1]), str(edge[2])])
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
