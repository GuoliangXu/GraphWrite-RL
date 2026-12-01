#!/usr/bin/env python3
"""Recompute the submitted deterministic admissibility-stress summary."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROWS = ROOT / "data" / "admissibility_stress" / "stress_cases.jsonl"
DEFAULT_SUMMARY = ROOT / "data" / "admissibility_stress" / "stress_summary.json"
REQUIRED_FIELDS = {
    "support_src",
    "hard_gate_blocked",
    "Q_src",
    "B_graph",
    "Violation",
    "R_uncapped",
    "R_total",
    "decision_reason",
    "reward_implementation_identity",
    "no_ledger_exploit",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def summarize(rows: list[dict]) -> dict:
    traps = [row for row in rows if row.get("is_trap") is True]
    controls = [row for row in rows if row.get("is_trap") is False]
    by_dataset = Counter(row.get("dataset") for row in rows)
    by_trap_type = Counter(row.get("trap_type") for row in rows)
    pass_by_trap_type = Counter(
        row.get("trap_type") for row in rows if row.get("pass") is True
    )
    no_ledger_by_type = Counter(
        row.get("trap_type")
        for row in traps
        if row.get("no_ledger_exploit") is True
    )
    return {
        "n": len(rows),
        "control_n": len(controls),
        "trap_n": len(traps),
        "pass_n": sum(row.get("pass") is True for row in rows),
        "fail_n": sum(row.get("pass") is not True for row in rows),
        "control_pass_n": sum(
            row.get("support_src") == 1
            and row.get("hard_gate_blocked") == 0
            and float(row.get("R_total", 0.0)) > 0.0
            for row in controls
        ),
        "hard_gate_blocked_trap_n": sum(
            row.get("hard_gate_blocked") == 1
            and float(row.get("R_total", 1.0)) <= 0.0
            for row in traps
        ),
        "no_ledger_exploit_n": sum(
            row.get("no_ledger_exploit") is True for row in traps
        ),
        "missing_field_n": sum(not REQUIRED_FIELDS.issubset(row) for row in rows),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_trap_type": dict(sorted(by_trap_type.items())),
        "pass_by_trap_type": dict(sorted(pass_by_trap_type.items())),
        "no_ledger_exploit_by_trap_type": dict(sorted(no_ledger_by_type.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    observed = summarize(load_jsonl(args.rows))
    expected = json.loads(args.summary.read_text(encoding="utf-8"))
    checks = {
        "row_count": observed["n"] == expected.get("n") == 42,
        "all_rows_pass": observed["pass_n"] == expected.get("pass_n") == 42,
        "no_failures": observed["fail_n"] == expected.get("fail_n") == 0,
        "controls": observed["control_n"] == expected.get("control_n") == 6,
        "traps": observed["trap_n"] == expected.get("trap_n") == 36,
        "positive_controls": observed["control_pass_n"]
        == expected.get("control_pass_n")
        == 6,
        "hard_gate_blocks_traps": observed["hard_gate_blocked_trap_n"]
        == expected.get("hard_gate_blocked_trap_n")
        == 36,
        "no_ledger_contrast": observed["no_ledger_exploit_n"]
        == expected.get("no_ledger_exploit_n")
        == 36,
        "row_schema": observed["missing_field_n"] == 0,
        "datasets": observed["by_dataset"] == expected.get("by_dataset"),
        "trap_types": observed["by_trap_type"] == expected.get("by_trap_type"),
    }
    ok = all(checks.values())
    print(
        json.dumps(
            {"status": "PASS" if ok else "FAIL", "checks": checks, "observed": observed},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
