#!/usr/bin/env python3
"""Summarize completed controls against the original matched Table-2 rows.

Read-only inputs. A new output directory is created only after all completion,
key, trace and intervention checks pass. No partial run is a formal result.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

DATASETS = ("2wiki", "hotpotqa", "musique")
METRICS = ("em_pct", "f1_pct", "source_support_pct", "violation_rate_pct",
           "mean_exposed_source_tokens", "mean_text_retrieval_calls",
           "mean_graph_retrieval_calls", "mean_retrieval_calls")


def key(row):
    return str(row["dataset"]), str(row["question_id"])


def read_rows(path):
    rows = [json.loads(line) for line in path.open() if line.strip()]
    mapped = {key(row): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"Duplicate dataset/question_id in {path}")
    return mapped


def validate_keys(rows, label):
    counts = Counter(dataset for dataset, _ in rows)
    if len(rows) != 600 or counts != Counter({d: 200 for d in DATASETS}):
        raise ValueError(f"{label} is not the frozen 600 rows / 200 per dataset: {counts}")
    for row in rows.values():
        if row.get("split") != "test":
            raise ValueError(f"Non-test row in {label}")
        for name in ("em", "f1", "support_src"):
            value = float(row[name])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid normalized {name} in {label}")


def completed_run(directory, expected_mode, expected_drop):
    exit_path = directory / "exit_code"
    if not exit_path.is_file() or exit_path.read_text().strip() != "0":
        raise ValueError(f"Run has no successful exit_code: {directory}")
    progress = json.loads((directory / "eval_rows.progress.json").read_text())
    if progress.get("status") != "complete" or progress.get("completed") != 600:
        raise ValueError(f"Run progress is not complete: {directory}")
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("n") != 600:
        raise ValueError(f"Run summary is not n=600: {directory}")
    rows = read_rows(directory / "eval_rows.jsonl")
    traces = read_rows(directory / "eval_rows.traces.jsonl")
    validate_keys(rows, str(directory))
    if set(rows) != set(traces):
        raise ValueError(f"Trace keys do not exactly match eval keys: {directory}")
    for row in rows.values():
        control = row["rebuttal_control"]
        if control["control_mode"] != expected_mode or control["candidate_drop_rate"] != expected_drop:
            raise ValueError(f"Wrong intervention condition in {directory}")
    return rows, traces, summary


def candidate_survives(candidate, trace, control):
    values = [control["mask_seed"], str(trace["dataset"]) + ":" + str(trace["question_id"]),
              str(candidate["source_span_id"]), str(candidate["subject"]),
              str(candidate.get("relation_normalized", candidate["relation"])),
              str(candidate["object"])]
    digest = hashlib.sha256(json.dumps(values, ensure_ascii=False,
                                     separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") >= int(control["candidate_drop_rate"] * (1 << 64))


def audit_traces(rows, traces, *, heuristic):
    counts = Counter()
    actions = {}
    retained = []
    identities = set()
    for k, trace in traces.items():
        steps = trace["steps"]
        control = trace["control"]
        if not 1 <= len(steps) <= 12:
            raise ValueError(f"Action budget violation at {k}: {len(steps)}")
        if str(trace["final_answer"] or "") != str(rows[k]["prediction"] or ""):
            raise ValueError(f"Trace/eval answer mismatch at {k}")
        if len(trace["forced_actions"]) != control["forced_action_count"]:
            raise ValueError(f"Forced-action count mismatch at {k}")
        if control["model_generation_calls"] + control["forced_action_count"] != len(steps):
            raise ValueError(f"Generated and forced actions do not cover the budget: {k}")
        if control != rows[k]["rebuttal_control"]:
            raise ValueError(f"Trace/eval control metadata mismatch at {k}")
        identities.add(tuple(control[name] for name in (
            "control_mode", "candidate_drop_rate", "mask_seed",
            "base_evaluator_sha256", "control_wrapper_sha256", "control_logic_sha256")))
        actions[k] = len(steps)
        forced = {int(item["step"]): item for item in trace["forced_actions"]}
        if len(forced) != len(trace["forced_actions"]):
            raise ValueError(f"Duplicate forced-action step at {k}")
        for index, item in forced.items():
            if index >= len(steps) or steps[index]["action"] != item["action"]:
                raise ValueError(f"Forced action not present in trace at {k}:{index}")
            counts["forced_actions_checked"] += 1
            if item["action"]["type"] == "retrieve_node":
                previous = steps[index - 1] if index else None
                if (index - 1 not in forced or previous is None
                    or previous["action"]["type"] != "commit_edge"
                    or not previous["observation"].get("validated")
                    or not (previous["observation"].get("added")
                            or previous["observation"].get("already_exists"))):
                    raise ValueError(f"Forced USE lacks a successful forced WRITE: {k}:{index}")
            if item["action"]["type"] == "commit_edge":
                if 12 - index < 3:
                    raise ValueError(f"Forced write lacks USE and ANSWER slots: {k}:{index}")
                observation = steps[index]["observation"]
                if observation.get("validated") and (observation.get("added") or observation.get("already_exists")):
                    edge = list(observation["edge"])
                    following = steps[index + 1] if index + 1 < len(steps) else None
                    if following is None or following["action"] != {"type": "retrieve_node", "entity": edge[0]}:
                        raise ValueError(f"Successful forced WRITE not followed by USE: {k}:{index}")
                    if index + 1 not in forced:
                        raise ValueError(f"Forced USE not counted: {k}:{index}")
                    returned = [list(x) for x in following["observation"].get("results", [])]
                    if edge not in returned:
                        raise ValueError(f"Forced USE did not retrieve the written edge: {k}:{index}")
                    counts["successful_forced_write_use_pairs_checked"] += 1
        if not heuristic and forced:
            raise ValueError(f"Candidate-loss arm has forced actions: {k}")
        if not heuristic:
            if control["mask_seed"] != 20261026 or control["candidate_drop_rate"] != 0.5:
                raise ValueError(f"Unexpected candidate-loss definition: {k}")
            total, kept = control["bank_candidates"], control["kept_candidates"]
            if not 0 < kept < total:
                raise ValueError(f"Candidate-loss view is not a partial subset: {k}")
            retained.append(kept / total)
            for step in steps:
                for candidate in step["observation"].get("edge_candidates", []):
                    if not candidate_survives(candidate, trace, control):
                        raise ValueError(f"A deleted candidate was exposed: {k}")
                    counts["visible_candidate_hashes_checked"] += 1
        counts["trajectories_checked"] += 1
    if len(identities) != 1:
        raise ValueError("Run mixes intervention definitions or code identities")
    if heuristic and counts["successful_forced_write_use_pairs_checked"] == 0:
        raise ValueError("Heuristic check was never exercised; zero checks are not a pass")
    if not heuristic and counts["visible_candidate_hashes_checked"] == 0:
        raise ValueError("No exposed candidate hashes checked; zero checks are not a pass")
    result = {"passed": True, **dict(counts), "max_actions": max(actions.values()),
              "min_actions": min(actions.values()), "mean_actions": sum(actions.values()) / len(actions)}
    if retained:
        result.update(mean_bank_retention=sum(retained) / len(retained),
                      min_bank_retention=min(retained), max_bank_retention=max(retained))
    return result, actions


def metric_vector(row):
    text_calls = float(row["text_retrieval_calls"])
    graph_calls = float(row["graph_retrieval_calls"])
    values = [100 * float(row["em"]), 100 * float(row["f1"]),
              100 * float(row["support_src"]), 100 * float(row["violation_count"] > 0),
              float(row["tokens_exposed"]), text_calls, graph_calls, text_calls + graph_calls]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite analysis metric")
    return values


def groups(keys):
    return [("overall", sorted(keys))] + [(d, sorted(k for k in keys if k[0] == d)) for d in DATASETS]


def analyze(arms, action_counts):
    import numpy as np
    absolute, comparisons = [], []
    for arm_name, rows in arms.items():
        for dataset, keys in groups(rows):
            values = np.asarray([metric_vector(rows[k]) for k in keys], dtype=float)
            record = {"arm": arm_name, "dataset": dataset, "n": len(keys)}
            record.update(zip(METRICS, map(float, values.mean(axis=0))))
            record["mean_actions_from_trace"] = (
                float(np.mean([action_counts[arm_name][k] for k in keys]))
                if arm_name in action_counts else None)
            absolute.append(record)
    for left, right in [("heuristic", "sft"), ("full", "heuristic"), ("drop50", "full")]:
        if left not in arms or right not in arms:
            continue
        # Keep each contrast identical whether evaluated alone or together.
        rng = np.random.default_rng(20261026)
        for dataset, keys in groups(arms[left]):
            delta = np.asarray([metric_vector(arms[left][k]) for k in keys]) - np.asarray(
                [metric_vector(arms[right][k]) for k in keys])
            boot = np.empty((20000, len(METRICS)), dtype=float)
            for start in range(0, 20000, 256):
                stop = min(start + 256, 20000)
                indices = rng.integers(0, len(keys), size=(stop - start, len(keys)))
                boot[start:stop] = delta[indices].mean(axis=1)
            bounds = np.quantile(boot, [0.025, 0.975], axis=0, method="linear")
            for i, metric in enumerate(METRICS):
                comparisons.append({"left": left, "right": right, "dataset": dataset,
                                    "n_pairs": len(keys), "metric": metric,
                                    "delta_left_minus_right": float(delta[:, i].mean()),
                                    "ci95_low": float(bounds[0, i]), "ci95_high": float(bounds[1, i])})
    return absolute, comparisons


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heuristic-dir", type=Path)
    p.add_argument("--drop-dir", type=Path)
    p.add_argument("--sft-baseline", type=Path, required=True)
    p.add_argument("--full-baseline", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.heuristic_dir is None and args.drop_dir is None:
        p.error("provide at least one completed --heuristic-dir or --drop-dir")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f"Refusing to reuse analysis output: {args.output_dir}")
    completed = {}
    if args.heuristic_dir is not None:
        completed["heuristic"] = completed_run(args.heuristic_dir, "heuristic", 0.0)
    if args.drop_dir is not None:
        completed["drop50"] = completed_run(args.drop_dir, "policy", 0.5)
    sft, full = read_rows(args.sft_baseline), read_rows(args.full_baseline)
    validate_keys(sft, "Table-2 SFT baseline")
    validate_keys(full, "Table-2 Full baseline")
    if round(sum(r["f1"] for r in sft.values()) / 6, 2) != 48.51:
        raise ValueError("SFT baseline does not match Table 2 (48.51 F1)")
    if round(sum(r["f1"] for r in full.values()) / 6, 2) != 53.29:
        raise ValueError("Full baseline does not match Table 2 (53.29 F1); do not use Table 1")
    arms = {"sft": sft, "full": full}
    arms.update({name: data[0] for name, data in completed.items()})
    for name, rows in arms.items():
        if set(rows) != set(full):
            raise ValueError(f"Paired question keys differ for {name}")
        for k, row in rows.items():
            if row["question"] != full[k]["question"] or row["gold_answer"] != full[k]["gold_answer"]:
                raise ValueError(f"Question/reference mismatch for {name}: {k}")
            if row["scorer_version"] != full[k]["scorer_version"]:
                raise ValueError(f"Scorer mismatch for {name}: {k}")
    audits, action_counts = {}, {}
    for name, (rows, traces, _) in completed.items():
        audits[name], action_counts[name] = audit_traces(rows, traces, heuristic=name == "heuristic")
    absolute, paired = analyze(arms, action_counts)
    inputs = [args.sft_baseline, args.full_baseline]
    for directory in (args.heuristic_dir, args.drop_dir):
        if directory is None:
            continue
        inputs.extend(directory / f for f in ("eval_rows.jsonl", "eval_rows.traces.jsonl",
                                              "summary.json", "eval_rows.progress.json", "exit_code"))
    summary = {"status": "complete_verified", "n_per_arm": 600,
               "pairing": "dataset/question_id", "absolute": absolute, "paired": paired,
               "included_new_arms": list(completed), "trace_audit": audits,
               "bootstrap": {"replicates": 20000, "seed": 20261026,
                             "rng": "numpy.random.default_rng PCG64",
                             "seed_scope": "reset to the same seed for each contrast",
                             "method": "paired percentile, pointwise 95% intervals",
                             "overall": "pooled 600 matched questions; per-dataset 200"},
               "metric_notes": {"source_support_pct": "existing lexical source-support rule, not new semantic judging",
                                "mean_actions_from_trace": "new arms only; old action counts are not reconstructed",
                                "tokens": "existing tokens_exposed field, not model-generation or paid API tokens"},
               "inputs": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "trace_audit.json").write_text(json.dumps(summary["trace_audit"], indent=2, sort_keys=True) + "\n")
    write_csv(args.output_dir / "metrics.csv", absolute)
    write_csv(args.output_dir / "paired_bootstrap.csv", paired)
    print(json.dumps({"status": summary["status"], "output_dir": str(args.output_dir),
                      "trace_audit": summary["trace_audit"],
                      "overall": [r for r in absolute if r["dataset"] == "overall"]}, indent=2))


if __name__ == "__main__":
    main()
