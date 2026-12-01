#!/usr/bin/env python3
"""Run a trained V4 Ours checkpoint on frozen held-out rows.

This is a pure evaluation runner for E1-C. It reuses the V32 open-retrieval
environment, action parser, reward helper, and V4 eval-row schema, but does not
run PPO/GRPO updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from cograph_r1.agent.agent import LLMAgent
from cograph_r1.env.actions import Action, ActionType
from cograph_r1.env.kg import KnowledgeGraph
from cograph_r1.env.v32_candidate_proposer import load_candidate_bank
from cograph_r1.env.v32_open_env import V32OpenRetrievalEnv
from cograph_r1.eval.v4_eval_schema import build_v4_eval_row, validate_v4_eval_row
from cograph_r1.retrieval.v32_open import InMemoryOpenRetriever
from cograph_r1.trainer.v32_agent_loop import (
    CoGraphV32AgentLoop,
    _decode_tokens,
    _encode_text,
    _normalize_ablation_key,
    _response_mask_summary,
    _trim_trailing_observation_tokens,
    format_v32_observation_turn,
    format_v32_state_for_prompt,
    load_source_spans,
    v32_system_prompt,
)


DEFAULT_DATASETS = ("2wiki", "hotpotqa", "musique")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--split", choices=("formal_train", "dev", "test"), default="test")
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--candidate-bank", type=Path, required=True)
    ap.add_argument("--candidate-manifest", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--method", default="v4_rl")
    ap.add_argument("--ablation", default="ours_full")
    ap.add_argument("--checkpoint-label", default="")
    ap.add_argument("--kg-setting", default="hybrid_full_public")
    ap.add_argument("--retriever-config-hash", default="formal_hybrid_fullpublic_text_plus_episode_overlay_v1")
    ap.add_argument("--text-retriever-config-hash", default="formal_public_text_retriever_v1")
    ap.add_argument("--graph-retriever-config-hash", default="formal_episode_overlay_plus_oie_bank_v1")
    ap.add_argument("--prompt-formatter-hash", default="v32_system_prompt_3_actionmask_schemafix")
    ap.add_argument("--scorer-version", default="cograph_v32_source_admissible_counter_f1_v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", default="0")
    ap.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
        help="Place the parent model and adapter on one device, or allow automatic placement.",
    )
    ap.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Internal deterministic data-shard count; leave at 1 for serial evaluation.",
    )
    ap.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Internal zero-based shard index used with --num-shards.",
    )
    ap.add_argument("--limit-per-dataset", type=int)
    ap.add_argument("--max-input-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--response-length", type=int, default=8192)
    ap.add_argument("--t-max", type=int, default=12)
    ap.add_argument("--source-k", type=int, default=5)
    ap.add_argument("--graph-k", type=int, default=10)
    ap.add_argument("--alpha-cost", type=float, default=0.05)
    ap.add_argument("--prompt-max-history", type=int, default=8)
    ap.add_argument("--prompt-max-sources", type=int, default=8)
    ap.add_argument("--compact-prompt-max-history", type=int, default=4)
    ap.add_argument("--compact-prompt-max-sources", type=int, default=5)
    ap.add_argument("--emergency-prompt-max-history", type=int, default=2)
    ap.add_argument("--emergency-prompt-max-sources", type=int, default=3)
    ap.add_argument("--sweep-label", default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--attn-implementation", default="sdpa")
    ap.add_argument("--torch-dtype", choices=("auto", "float16", "bfloat16"), default="bfloat16")
    ap.add_argument("--lora-adapter-dir", type=Path)
    ap.add_argument(
        "--nested-lora-adapter-mode",
        choices=("auto", "require", "forbid"),
        default="require",
        help=(
            "How to handle a PEFT adapter nested under MODEL/lora_adapter. "
            "Use require for formal RL checkpoint evals so an unapplied LoRA cannot be missed."
        ),
    )
    ap.add_argument("--trust-remote-code", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    validate_prompt_budget_args(args)
    if args.output_jsonl.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_jsonl}")
    if args.summary_json.exists():
        raise FileExistsError(f"refusing to overwrite {args.summary_json}")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    all_rows = load_eval_rows(args)
    if not all_rows:
        raise RuntimeError("selected zero eval rows")
    indexed_rows = select_shard_rows(
        all_rows,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    if not indexed_rows:
        raise RuntimeError(
            f"shard {args.shard_index}/{args.num_shards} selected zero eval rows"
        )
    model, tokenizer = load_model_and_tokenizer(args)
    retrievers = {
        dataset: InMemoryOpenRetriever(load_source_spans(args.data_dir, dataset))
        for dataset in args.datasets
    }
    reward_helper = make_reward_helper(args)

    out_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for local_index, (sample_index, row) in enumerate(indexed_rows):
            eval_row = run_one(
                row=row,
                sample_index=sample_index,
                args=args,
                model=model,
                tokenizer=tokenizer,
                retriever=retrievers[str(row["dataset"])],
                reward_helper=reward_helper,
            )
            row_errors = validate_v4_eval_row(eval_row, strict=True)
            if row_errors:
                errors.extend(f"row {sample_index}: {err}" for err in row_errors)
                if len(errors) >= 20:
                    raise ValueError("invalid generated eval rows:\n" + "\n".join(errors))
            out_rows.append(eval_row)
            f.write(json.dumps(eval_row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            if (local_index + 1) % 25 == 0:
                print(
                    f"[ours-eval] shard {args.shard_index}/{args.num_shards} "
                    f"wrote {local_index + 1}/{len(indexed_rows)}",
                    flush=True,
                )
    if errors:
        raise ValueError("invalid generated eval rows:\n" + "\n".join(errors[:20]))

    summary = summarize(args, out_rows)
    summary["shard"] = {
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "source_total_rows": len(all_rows),
        "selected_start_index": indexed_rows[0][0],
        "selected_end_index_exclusive": indexed_rows[-1][0] + 1,
        "selected_count": len(indexed_rows),
    }
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def load_model_and_tokenizer(args: argparse.Namespace):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    tok_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.torch_dtype]
    device = getattr(args, "device", "auto")
    device_map = "auto" if device == "auto" else {"": device}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
        device_map=device_map,
    )
    adapter_dir = resolve_lora_adapter_dir(
        model_dir=args.model,
        explicit_adapter_dir=args.lora_adapter_dir,
        mode=args.nested_lora_adapter_mode,
    )
    args._lora_adapter_loaded = bool(adapter_dir)
    args._lora_adapter_dir = str(adapter_dir or "")
    if adapter_dir is not None:
        try:
            from peft import PeftModel
        except ImportError as exc:  # pragma: no cover - depends on remote eval env
            raise RuntimeError(
                f"PEFT adapter found at {adapter_dir}, but peft is not installed. "
                "Install peft or export a fully merged HF checkpoint before eval."
            ) from exc
        print(f"[ours-eval] loading PEFT LoRA adapter: {adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(
            model,
            str(adapter_dir),
            device_map=device_map,
            torch_device=None if device == "auto" else device,
        )
        if not hasattr(model, "merge_and_unload"):
            raise RuntimeError(f"loaded PEFT adapter at {adapter_dir}, but merge_and_unload is unavailable")
        model = model.merge_and_unload()
        print("[ours-eval] merged PEFT LoRA adapter for evaluation", flush=True)
    model.eval()
    return model, tokenizer


def resolve_lora_adapter_dir(
    *,
    model_dir: Path,
    explicit_adapter_dir: Path | None,
    mode: str,
) -> Path | None:
    """Resolve an adapter directory and fail closed for formal eval modes."""
    if mode not in {"auto", "require", "forbid"}:
        raise ValueError(f"unsupported nested-lora-adapter-mode: {mode}")
    candidate = explicit_adapter_dir or (model_dir / "lora_adapter")
    has_adapter = (candidate / "adapter_config.json").is_file()
    if explicit_adapter_dir is not None and not has_adapter:
        raise FileNotFoundError(f"--lora-adapter-dir does not contain adapter_config.json: {candidate}")
    if mode == "require" and not has_adapter:
        raise FileNotFoundError(
            "nested LoRA adapter required but not found. Expected adapter_config.json under "
            f"{candidate}. If this is a fully merged checkpoint, use --nested-lora-adapter-mode auto/forbid."
        )
    if mode == "forbid" and has_adapter:
        raise RuntimeError(
            f"nested LoRA adapter found at {candidate}, but --nested-lora-adapter-mode forbid was set"
        )
    return candidate if has_adapter else None


def make_reward_helper(args: argparse.Namespace) -> CoGraphV32AgentLoop:
    helper = CoGraphV32AgentLoop.__new__(CoGraphV32AgentLoop)
    search_r1_text_only = is_search_r1_text_only(args)
    same_stack_text_only = is_same_stack_text_only(args)
    text_only_control = search_r1_text_only or same_stack_text_only
    flags = eval_ablation_flags(args)
    disable_ledger_admissibility = bool(flags & {"d2", "no_ledger", "noledger"})
    reward_f1_only = bool(flags & {"d1", "f1_only", "f1only"}) or search_r1_text_only
    disable_intervention = is_d3_no_writable_graph(args) or text_only_control
    disable_b_graph = bool(flags & {"d4", "no_b_graph", "nobgraph"}) or text_only_control
    helper.t_max = int(args.t_max)
    helper.source_k = int(args.source_k)
    helper.graph_k = 0 if text_only_control else int(args.graph_k)
    helper.q_src_epsilon = 0.05
    helper.lambda_b_graph = eval_lambda_b_graph(args)
    helper.graph_potential_gamma = 1.0
    helper.alpha_cost = eval_alpha_cost(args)
    helper.beta_violation = 0.20
    helper.require_source_supported_edges = True
    helper.disable_ledger_admissibility = disable_ledger_admissibility
    helper.search_r1_text_only = search_r1_text_only
    helper.same_stack_text_only = same_stack_text_only
    helper.reward_f1_only = reward_f1_only
    helper.disable_intervention = disable_intervention
    helper.disable_b_graph = disable_b_graph
    helper.graph_write_mode, helper.candidate_exposure_mode = eval_write_modes(args)
    helper.candidate_bank_path = str(args.candidate_bank)
    helper.candidate_manifest_path = str(args.candidate_manifest)
    helper.candidate_proposer_manifest = load_json(args.candidate_manifest)
    helper.candidate_bank = load_candidate_bank(args.candidate_bank)
    return helper


def validate_prompt_budget_args(args: argparse.Namespace) -> None:
    for name in (
        "max_input_tokens",
        "max_model_len",
        "max_new_tokens",
        "response_length",
        "t_max",
        "source_k",
        "graph_k",
        "prompt_max_history",
        "prompt_max_sources",
        "compact_prompt_max_history",
        "compact_prompt_max_sources",
        "emergency_prompt_max_history",
        "emergency_prompt_max_sources",
    ):
        value = int(getattr(args, name))
        if value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive, got {value}")
    eval_alpha_cost(args)


def e6b_sweep_config(args: argparse.Namespace) -> dict[str, Any]:
    config = {
        "sweep_label": str(getattr(args, "sweep_label", "") or ""),
        "t_max": int(args.t_max),
        "source_k": int(args.source_k),
        "graph_k": int(args.graph_k),
        "max_input_tokens": int(args.max_input_tokens),
        "max_model_len": int(args.max_model_len),
        "max_new_tokens": int(args.max_new_tokens),
        "response_length": int(args.response_length),
        "prompt_max_history": int(args.prompt_max_history),
        "prompt_max_sources": int(args.prompt_max_sources),
        "compact_prompt_max_history": int(args.compact_prompt_max_history),
        "compact_prompt_max_sources": int(args.compact_prompt_max_sources),
        "emergency_prompt_max_history": int(args.emergency_prompt_max_history),
        "emergency_prompt_max_sources": int(args.emergency_prompt_max_sources),
    }
    return config


def stable_json_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_one(
    *,
    row: dict[str, Any],
    sample_index: int,
    args: argparse.Namespace,
    model: Any,
    tokenizer: Any,
    retriever: InMemoryOpenRetriever,
    reward_helper: CoGraphV32AgentLoop,
) -> dict[str, Any]:
    search_r1_text_only = bool(getattr(reward_helper, "search_r1_text_only", False))
    same_stack_text_only = bool(getattr(reward_helper, "same_stack_text_only", False))
    text_only_control = search_r1_text_only or same_stack_text_only
    disable_intervention = bool(getattr(reward_helper, "disable_intervention", False))
    disable_ledger_admissibility = bool(getattr(reward_helper, "disable_ledger_admissibility", False))
    env = V32OpenRetrievalEnv(
        dataset=str(row["dataset"]),
        query=str(row["question"]),
        gold_answer=str(row["answer"]),
        initial_kg=KnowledgeGraph(initial_edges=[]),
        retriever=retriever,
        t_max=args.t_max,
        source_k=args.source_k,
        graph_k=0 if text_only_control else args.graph_k,
        allow_graph_retrieval=not text_only_control,
        allow_intervention=not disable_intervention,
        allow_freeform_intervention=False,
        graph_write_mode=str(getattr(reward_helper, "graph_write_mode", "live")),
        candidate_exposure_mode=str(
            getattr(reward_helper, "candidate_exposure_mode", "full")
        ),
        candidate_bank=None if same_stack_text_only else reward_helper.candidate_bank,
        candidate_proposer_manifest=(
            None if same_stack_text_only else reward_helper.candidate_proposer_manifest
        ),
        require_source_admissible_interventions=not disable_ledger_admissibility,
    )
    system_prompt = v32_system_prompt(
        allow_intervention=not disable_intervention,
        disable_ledger_admissibility=disable_ledger_admissibility,
        text_only_search=search_r1_text_only,
        same_stack_text_only=same_stack_text_only,
    )
    context_ids = chat_ids(
        tokenizer,
        system_prompt,
        format_v32_state_for_prompt(
            env.get_state(),
            max_history=args.prompt_max_history,
            max_sources=args.prompt_max_sources,
        ),
    )
    prompt_ids = list(context_ids)
    response_ids: list[int] = []
    response_mask: list[int] = []
    token_roles: list[str] = []
    invalid_parse_count = 0
    context_compactions = 0

    for _ in range(args.t_max):
        if env.is_done():
            break
        max_prompt_tokens = max(1, args.max_model_len - args.max_new_tokens - 1)
        if len(context_ids) > max_prompt_tokens:
            context_compactions += 1
            context_ids = chat_ids(
                tokenizer,
                system_prompt,
                format_v32_state_for_prompt(
                    env.get_state(),
                    max_history=args.compact_prompt_max_history,
                    max_sources=args.compact_prompt_max_sources,
                ),
            )
        if len(context_ids) > max_prompt_tokens:
            context_compactions += 1
            context_ids = chat_ids(
                tokenizer,
                system_prompt,
                format_v32_state_for_prompt(
                    env.get_state(),
                    max_history=args.emergency_prompt_max_history,
                    max_sources=args.emergency_prompt_max_sources,
                ),
            )

        gen_ids = generate_action_ids(model, tokenizer, context_ids, args)
        raw = _decode_tokens(tokenizer, gen_ids)
        action = LLMAgent._extract_action(raw)
        if action is None:
            invalid_parse_count += 1
            action = Action(type=ActionType.ANSWER, args={"text": "", "citations": []})

        response_ids.extend(gen_ids)
        response_mask.extend([1] * len(gen_ids))
        token_roles.extend(["assistant_action"] * len(gen_ids))
        context_ids.extend(gen_ids)

        observation = env.step(action)
        obs_ids = _encode_text(tokenizer, format_v32_observation_turn(env.get_state(), observation))
        response_ids.extend(obs_ids)
        response_mask.extend([0] * len(obs_ids))
        token_roles.extend(["environment_observation"] * len(obs_ids))
        context_ids.extend(obs_ids)

    if not env.is_done():
        env.trajectory.truncated = True

    response_ids_out, response_mask_out, token_roles_out, trailing_trimmed = _trim_trailing_observation_tokens(
        response_ids=response_ids,
        response_mask=response_mask,
        token_roles=token_roles,
    )
    response_mask_out = response_mask_out[: args.response_length]
    token_roles_out = token_roles_out[: args.response_length]
    mask_summary = _response_mask_summary(response_mask_out, token_roles_out)
    mask_summary.update(
        {
            "untrimmed_response_token_count": len(response_ids),
            "untrimmed_action_token_count": sum(1 for value in response_mask if int(value) == 1),
            "trailing_observation_tokens_trimmed": trailing_trimmed,
            "context_compactions": context_compactions,
            "truncated_by_response_length": len(response_ids_out) > args.response_length,
        }
    )
    traj = env.get_trajectory()
    reward_components = reward_helper._compute_reward(traj, row=row)
    counts = reward_helper._action_counts(traj)
    six_dim_metrics = {
        **counts,
        "support_src": reward_components["support_src"],
        "B_graph": reward_components["B_graph"],
        "Violation": reward_components["Violation"],
        "Cost": reward_components["Cost"],
        "invalid_parse_count": float(invalid_parse_count),
        "context_compactions": float(context_compactions),
    }
    manifest_hash = str(
        (reward_helper.candidate_proposer_manifest or {}).get("manifest_hash")
        or (reward_helper.candidate_proposer_manifest or {}).get("bank_hash")
        or ""
    )
    eval_row = build_v4_eval_row(
        row=row,
        traj=traj,
        reward_components=reward_components,
        six_dim_metrics=six_dim_metrics,
        run_id=args.run_id,
        method=args.method,
        ablation=args.ablation,
        split=args.split,
        kg_setting=args.kg_setting,
        seed=args.seed,
        checkpoint=args.checkpoint_label or str(args.model),
        retriever_config_hash=args.retriever_config_hash,
        text_retriever_config_hash=args.text_retriever_config_hash,
        graph_retriever_config_hash=args.graph_retriever_config_hash,
        prompt_formatter_hash=args.prompt_formatter_hash,
        candidate_bank_path=str(args.candidate_bank),
        candidate_manifest_path=str(args.candidate_manifest),
        candidate_manifest_hash=manifest_hash,
        scorer_version=args.scorer_version,
        sample_index=sample_index,
        rollout_index=0,
        example_uid=f"{row['dataset']}:{args.split}:{row['question_id']}",
        response_mask_summary=mask_summary,
    )
    graph_audit = env.get_ablation_audit()
    eval_row.update(
        {
            "graph_write_mode": str(graph_audit["graph_write_mode"]),
            "candidate_exposure_mode": str(graph_audit["candidate_exposure_mode"]),
            "initial_kg_edge_count": int(graph_audit["initial_kg_edge_count"]),
            "live_kg_edge_count": int(graph_audit["live_kg_edge_count"]),
            "live_kg_edge_delta": int(graph_audit["live_kg_edge_count"])
            - int(graph_audit["initial_kg_edge_count"]),
            "shadow_commit_count": int(graph_audit["shadow_commit_count"]),
        }
    )
    return eval_row


def chat_ids(tokenizer: Any, system_prompt: str, user_content: str) -> list[int]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False))


def is_search_r1_text_only(args: argparse.Namespace) -> bool:
    keys = eval_ablation_flags(args)
    return bool(
        keys
        & {
            "search_r1",
            "searchr1",
            "search_r1_controlled",
            "searchr1_controlled",
            "text_only_search",
            "text_search",
        }
    )


def is_same_stack_text_only(args: argparse.Namespace) -> bool:
    keys = eval_ablation_flags(args)
    return bool(
        keys
        & {
            "t0",
            "same_stack_text_only",
            "matched_text_only",
            "text_only_same_stack",
        }
    )


def is_d3_no_writable_graph(args: argparse.Namespace) -> bool:
    keys = eval_ablation_flags(args)
    return bool(
        keys
        & {
            "d3",
            "no_intervene",
            "nointervene",
            "no_writable",
            "nowritable",
            "no_writable_graph",
            "nowritablegraph",
        }
    )


def eval_write_modes(args: argparse.Namespace) -> tuple[str, str]:
    """Return held-out write semantics for the frozen Defect-1 v2 arms."""

    flags = eval_ablation_flags(args)
    w0 = bool(flags & {"w0", "shadow_write", "shadow_commit"})
    p0 = bool(flags & {"p0", "masked_candidate_placebo", "graph_placebo"})
    if w0 and p0:
        raise ValueError("W0 shadow-write and P0 masked-placebo modes are mutually exclusive")
    if w0:
        return "shadow", "full"
    if p0:
        return "placebo", "masked"
    return "live", "full"


def eval_lambda_b_graph(args: argparse.Namespace) -> float:
    """Preserve the frozen zero graph-reward weight for new placebo/shadow arms."""

    flags = eval_ablation_flags(args)
    return 0.0 if flags & {"p0", "w0"} else 0.30


def eval_alpha_cost(args: argparse.Namespace) -> float:
    value = float(getattr(args, "alpha_cost", 0.05))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"--alpha-cost must be finite and nonnegative, got {value}")
    flags = eval_ablation_flags(args)
    expected = 0.0 if "d6_no_cost" in flags else 0.05
    if value != expected:
        raise ValueError(
            f"ablation {getattr(args, 'ablation', '')!r} requires "
            f"--alpha-cost {expected}, got {value}"
        )
    return value


def eval_ablation_flags(args: argparse.Namespace) -> set[str]:
    """Return normalized eval-side ablation flags.

    Training configs often use compact labels such as ``d3`` while eval run ids
    use descriptive labels such as ``d3_no_writable_graph``.  The held-out eval
    runner must preserve those action-space semantics instead of treating the
    descriptive label as an inert bookkeeping string.
    """

    aliases = {
        "d1_f1_only": {"d1", "f1_only"},
        "d6_no_cost": {"d6_no_cost"},
        "f1_only": {"d1", "f1_only"},
        "f1only": {"d1", "f1_only"},
        "d3_no_writable_graph": {"d3", "no_intervene", "no_writable_graph"},
        "no_writable_graph": {"d3", "no_intervene", "no_writable_graph"},
        "d3_no_intervene": {"d3", "no_intervene"},
        "no_intervene": {"d3", "no_intervene"},
        "nointervene": {"d3", "no_intervene"},
        "d4_no_b_graph": {"d4", "no_b_graph"},
        "no_b_graph": {"d4", "no_b_graph"},
        "nobgraph": {"d4", "no_b_graph"},
        "w0_shadow_write_no_state": {"w0", "shadow_write", "no_b_graph"},
        "w0_shadow_write": {"w0", "shadow_write", "no_b_graph"},
        "w0_shadow_commit": {"w0", "shadow_commit", "no_b_graph"},
        "p0_masked_candidate_placebo": {
            "p0",
            "masked_candidate_placebo",
            "no_b_graph",
        },
        "p0_graph_placebo": {"p0", "graph_placebo", "no_b_graph"},
        "d2_no_ledger": {"d2", "no_ledger"},
        "no_ledger": {"d2", "no_ledger"},
        "noledger": {"d2", "no_ledger"},
        "search_r1_controlled": {"search_r1"},
        "searchr1_controlled": {"search_r1"},
        "text_only_search": {"search_r1"},
        "t0_same_stack_text_only": {"t0", "same_stack_text_only"},
        "same_stack_text_only": {"t0", "same_stack_text_only"},
        "matched_text_only": {"t0", "same_stack_text_only"},
        "text_only_same_stack": {"t0", "same_stack_text_only"},
    }
    flags: set[str] = set()
    for value in (getattr(args, "method", ""), getattr(args, "ablation", "")):
        key = _normalize_ablation_key(value)
        if not key:
            continue
        flags.add(key)
        flags.update(aliases.get(key, set()))
        flags.update(part for part in re.split(r"[+,/ ]+", key) if part)
    return flags or {"ours_full"}


def generate_action_ids(model: Any, tokenizer: Any, context_ids: list[int], args: argparse.Namespace) -> list[int]:
    input_ids = torch.tensor([context_ids[-args.max_input_tokens :]], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids)
    do_sample = args.temperature > 0.0
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs["temperature"] = args.temperature
        kwargs["top_p"] = args.top_p
    with torch.no_grad():
        out = model.generate(**kwargs)
    return [int(x) for x in out[0, input_ids.shape[-1] :].detach().cpu().tolist()]


def load_eval_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest = load_json(args.split_manifest)
    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        ids = split_ids(manifest[dataset], args.split)
        id_set = set(ids)
        file_name = "questions_test20.jsonl" if args.split == "test" else "questions_train80.jsonl"
        by_id = {}
        for idx, row in enumerate(load_jsonl(args.data_dir / dataset / file_name)):
            row = dict(row)
            qid = str(row.get("question_id") or row.get("qid") or "")
            if qid not in id_set:
                continue
            row["dataset"] = dataset
            row["question_id"] = qid
            row["source_row_index"] = int(row.get("source_row_index", row.get("row_index", idx)))
            row["row_index"] = len(rows)
            support_ids = (row.get("hidden_labels") or {}).get("support_span_ids") or row.get("support_span_ids") or []
            row["support_span_ids"] = [str(x) for x in support_ids]
            by_id[qid] = row
        missing = [qid for qid in ids if qid not in by_id]
        if missing:
            raise RuntimeError(f"{dataset}:{args.split}: missing ids from question file: {missing[:10]}")
        selected = [by_id[qid] for qid in ids]
        if args.limit_per_dataset is not None:
            selected = selected[: args.limit_per_dataset]
        rows.extend(selected)
    return rows


def select_shard_rows(
    rows: Sequence[dict[str, Any]],
    *,
    num_shards: int,
    shard_index: int,
) -> list[tuple[int, dict[str, Any]]]:
    if num_shards < 1:
        raise ValueError("--num-shards must be at least 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {num_shards}), got {shard_index}"
        )
    start = len(rows) * shard_index // num_shards
    end = len(rows) * (shard_index + 1) // num_shards
    return [(index, rows[index]) for index in range(start, end)]


def split_ids(manifest: dict[str, Any], split: str) -> list[str]:
    if split == "formal_train":
        return [str(x) for x in manifest["formal_train_ids"]]
    if split == "dev":
        return [str(x) for x in manifest["dev_ids"]]
    return [str(x) for x in manifest["test_ids"]]


def summarize(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    flags = eval_ablation_flags(args)
    search_r1_text_only = is_search_r1_text_only(args)
    same_stack_text_only = is_same_stack_text_only(args)
    text_only_control = search_r1_text_only or same_stack_text_only
    disable_intervention = is_d3_no_writable_graph(args) or text_only_control
    graph_write_mode, candidate_exposure_mode = eval_write_modes(args)
    sweep_config = e6b_sweep_config(args)
    return {
        "schema": "v4_ours_checkpoint_eval_summary_1",
        "run_id": args.run_id,
        "model": str(args.model),
        "tokenizer": str(args.tokenizer or args.model),
        "split_manifest": str(args.split_manifest),
        "split": args.split,
        "n": len(rows),
        "by_dataset": count_by(rows, "dataset"),
        "output_jsonl": str(args.output_jsonl),
        "nested_lora_adapter_mode": args.nested_lora_adapter_mode,
        "lora_adapter_loaded": bool(getattr(args, "_lora_adapter_loaded", False)),
        "lora_adapter_dir": str(getattr(args, "_lora_adapter_dir", "")),
        "eval_ablation_flags": sorted(flags),
        "eval_allow_graph_retrieval": not text_only_control,
        "eval_allow_intervention": not disable_intervention,
        "eval_graph_write_mode": graph_write_mode,
        "eval_candidate_exposure_mode": candidate_exposure_mode,
        "eval_lambda_b_graph": eval_lambda_b_graph(args),
        "eval_alpha_cost": eval_alpha_cost(args),
        "eval_disable_ledger_admissibility": bool(flags & {"d2", "no_ledger", "noledger"}),
        "eval_disable_b_graph": bool(flags & {"d4", "no_b_graph", "nobgraph"}) or text_only_control,
        "eval_reward_f1_only": bool(flags & {"d1", "f1_only", "f1only"}) or search_r1_text_only,
        "eval_same_stack_text_only": same_stack_text_only,
        "e6b_sweep_config": sweep_config,
        "e6b_sweep_config_hash": stable_json_hash(sweep_config),
        "em": mean(row["em"] for row in rows),
        "f1": mean(row["f1"] for row in rows),
        "q_src": mean(row["q_src"] for row in rows),
        "support_src": mean(row["support_src"] for row in rows),
        "invalid_answer_rate": mean(row["invalid_answer"] for row in rows),
        "malformed_answer_rate": mean(row["malformed_answer"] for row in rows),
        "empty_answer_rate": mean(row["is_empty_prediction"] for row in rows),
    }


def count_by(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field) or "")
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def mean(values: Any) -> float:
    vals = [float(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else 0.0


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
