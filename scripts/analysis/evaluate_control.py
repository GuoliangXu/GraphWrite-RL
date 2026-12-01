#!/usr/bin/env python3
"""Add isolated inference interventions to the existing serial evaluator.

Original evaluator/environment files are imported read-only. Forced actions go
through its unchanged loop, parser, env.step, history, budget and scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from control_logic import WriteUseController, filter_candidate_bank


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--base-evaluator", type=Path, required=True)
    parser.add_argument("--control-mode", choices=("policy", "heuristic"), default="policy")
    parser.add_argument("--candidate-drop-rate", type=float, choices=(0.0, 0.5, 1.0), default=0.0)
    parser.add_argument("--mask-seed", type=int, default=20261026)
    custom, remaining = parser.parse_known_args()
    if custom.control_mode == "heuristic" and custom.candidate_drop_rate:
        raise ValueError("Heuristic and candidate loss are separate experiment conditions")
    spec = importlib.util.spec_from_file_location("frozen_graphwrite_evaluator", custom.base_evaluator)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base_args = base.parse_args(remaining)
    if base_args.t_max != 12:
        raise ValueError("These registered controls require the same 12-action budget")
    if base.eval_write_modes(base_args) != ("live", "full") or (
        base.is_same_stack_text_only(base_args) or base.is_d3_no_writable_graph(base_args)
    ):
        raise ValueError("Controls require a live, full candidate interface")
    output = base_args.output_jsonl
    trace_path = output.with_suffix(".traces.jsonl")
    progress_path = output.with_suffix(".progress.json")
    for path in (output, base_args.summary_json, trace_path, progress_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    episode = {"key": None, "env": None, "completed": 0, "total": None,
               "started": time.time()}
    OriginalEnv = base.V32OpenRetrievalEnv
    original_generate = base.generate_action_ids
    original_run_one = base.run_one
    original_select = base.select_shard_rows
    original_summarize = base.summarize
    source_hashes = {
        "base_evaluator_sha256": hashlib.sha256(custom.base_evaluator.read_bytes()).hexdigest(),
        "control_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "control_logic_sha256": hashlib.sha256(Path(__file__).with_name("control_logic.py").read_bytes()).hexdigest(),
    }

    def config():
        return {"control_mode": custom.control_mode,
                "candidate_drop_rate": custom.candidate_drop_rate,
                "mask_seed": custom.mask_seed,
                "mask_key": "seed, dataset/question_id, source_id, subject, relation, object",
                "heuristic": "first_new_unwritten_candidate_after_read_then_subject_query",
                "forced_actions_count_towards_t_max": True,
                **source_hashes}

    def progress(status, **extra):
        payload = {"status": status, "completed": episode["completed"],
                   "total": episode["total"], "current_key": episode["key"],
                   "elapsed_seconds": time.time() - episode["started"],
                   "updated_unix": time.time(), **extra}
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True) + "\n")
        os.replace(tmp, progress_path)

    class ExperimentEnv(OriginalEnv):
        def __init__(self, **kwargs):
            filtered, self.bank_counts = filter_candidate_bank(
                kwargs.get("candidate_bank"), episode_key=episode["key"],
                drop_rate=custom.candidate_drop_rate, mask_seed=custom.mask_seed)
            kwargs["candidate_bank"] = filtered
            super().__init__(**kwargs)
            if self.candidate_bank is None:
                raise RuntimeError("Candidate deletion must never enable regex fallback")
            self.controller = WriteUseController()
            self.next_forced_action = None
            self.forced_actions = []
            self.model_generation_calls = 0
            self.model_generated_tokens = 0
            self.forced_action_tokens = 0
            episode["env"] = self

        def step(self, action):
            forced = self.next_forced_action is not None
            if forced and action.to_dict() != self.next_forced_action:
                raise RuntimeError("Synthetic controller action did not round-trip through parser")
            self.next_forced_action = None
            before = self.trajectory.num_actions()
            observation = super().step(action)
            if self.trajectory.num_actions() != before + 1:
                raise RuntimeError("Every action must consume exactly one environment step")
            self.controller.observe(action.to_dict(), observation, forced=forced)
            if forced:
                self.forced_actions.append({"step": before, "action": action.to_dict(),
                                            "validated": observation.get("validated"),
                                            "added": observation.get("added")})
            return observation

    def generate(model, tokenizer, context_ids, args):
        env = episode["env"]
        action = env.controller.next_action(env.get_state()) if custom.control_mode == "heuristic" else None
        if action is not None:
            env.next_forced_action = action
            ids = base._encode_text(tokenizer, json.dumps(action, ensure_ascii=False))
            # The inherited observation formatter opens a new user turn; the
            # generated assistant turn normally ends with the Qwen EOS token.
            if not isinstance(tokenizer.eos_token_id, int):
                raise ValueError("Forced actions require a scalar tokenizer EOS id")
            ids.append(tokenizer.eos_token_id)
            env.forced_action_tokens += len(ids)
            return ids
        ids = original_generate(model, tokenizer, context_ids, args)
        env.model_generation_calls += 1
        env.model_generated_tokens += len(ids)
        return ids

    def select(rows, **kwargs):
        selected = original_select(rows, **kwargs)
        episode["total"] = len(selected)
        return selected

    def run_one(**kwargs):
        row = kwargs["row"]
        episode["key"] = str(row["dataset"]) + ":" + str(row["question_id"])
        progress("running")
        result = original_run_one(**kwargs)
        env = episode["env"]
        intervention = {**config(), **env.bank_counts,
                        "forced_action_count": len(env.forced_actions),
                        "model_generation_calls": env.model_generation_calls,
                        "model_generated_tokens": env.model_generated_tokens,
                        "forced_action_tokens": env.forced_action_tokens}
        result["rebuttal_control"] = intervention
        trace = {"example_uid": result["example_uid"], "question_id": row["question_id"],
                 "dataset": row["dataset"], "question": row["question"],
                 "control": intervention, "forced_actions": env.forced_actions,
                 "steps": [{"action": s.action.to_dict(), "observation": s.observation}
                           for s in env.trajectory.steps],
                 "final_answer": env.trajectory.final_answer,
                 "final_citations": env.trajectory.final_citations}
        with trace_path.open("a") as stream:
            stream.write(json.dumps(trace, ensure_ascii=False, sort_keys=True) + "\n")
        episode["completed"] += 1
        progress("running")
        return result

    def summarize(args, rows):
        result = original_summarize(args, rows)
        result["rebuttal_control"] = config()
        result["trace_jsonl"] = str(trace_path)
        result["forced_action_count"] = sum(r["rebuttal_control"]["forced_action_count"] for r in rows)
        return result

    base.V32OpenRetrievalEnv = ExperimentEnv
    base.generate_action_ids = generate
    base.run_one = run_one
    base.select_shard_rows = select
    base.summarize = summarize
    try:
        result = base.main(remaining)
        progress("complete")
        return result
    except BaseException as error:
        progress("failed", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
