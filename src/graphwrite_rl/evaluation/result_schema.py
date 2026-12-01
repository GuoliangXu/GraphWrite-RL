"""Shared JSONL evaluation-row schema helpers.

The schema is intentionally conservative. It records enough diagnostics to
derive QA, source-grounding, retrieval, ledger, and intervention tables without
re-reading raw trajectories.
"""

from __future__ import annotations

import re
from typing import Any

from graphwrite_rl.environment.actions import ActionType
from graphwrite_rl.reward.answer_metrics import compute_f1, exact_match


SCHEMA_VERSION = "graphwrite_eval_row_1"
EVIDENCE_LEDGER_SUPPORT_VERIFIER = "evidence_ledger_source_verifier"
NO_LEDGER_CONTEXT_SUPPORT_VERIFIER = "no_ledger_context_support_ablation_v1"
CONTROLLED_CONTEXT_SUPPORT_VERIFIER = "lexical_context_substring_not_ledger_verifier"
EVIDENCE_LEDGER_SUPPORT_SEMANTICS = (
    "Evidence-Ledger source-admissible answer support over raw sources "
    "read by valid pre-answer read_source actions"
)
NO_LEDGER_CONTEXT_SUPPORT_SEMANTICS = (
    "unsafe no-ledger ablation: answer support may use retrieved snippets, any-turn reads, "
    "graph results, or policy-generated graph edits; not Evidence-Ledger source-admissible support"
)
CONTROLLED_CONTEXT_SUPPORT_SEMANTICS = (
    "static controlled RAG lexical answer-context consistency; "
    "not Evidence-Ledger source-admissible verifier output"
)
EVIDENCE_LEDGER_SEMANTICS = "pre_answer_read_source_actions"
NO_LEDGER_CONTEXT_SEMANTICS = "unsafe_no_ledger_context_support_ablation"
CONTROLLED_CONTEXT_LEDGER_SEMANTICS = "static_controlled_context_all_sources_not_action_ledger"

REQUIRED_EVAL_FIELDS = {
    "schema_version",
    "run_id",
    "method",
    "ablation",
    "dataset",
    "split",
    "question_id",
    "row_index",
    "source_row_index",
    "sample_index",
    "rollout_index",
    "example_uid",
    "checkpoint",
    "retriever_config_hash",
    "text_retriever_config_hash",
    "graph_retriever_config_hash",
    "prompt_formatter_hash",
    "candidate_bank_path",
    "candidate_manifest_path",
    "candidate_manifest_hash",
    "text_retrieval_calls",
    "graph_retrieval_calls",
    "post_intervention_text_retrieval_calls",
    "response_mask_valid",
    "response_token_count",
    "action_token_count",
    "observation_token_count",
    "masked_observation_token_count",
    "unmasked_observation_token_count",
    "candidate_proposer_version",
    "candidate_proposer_hash",
    "edge_candidate_exposed_count",
    "edge_candidate_committed_count",
    "scorer_version",
    "question",
    "gold_answer",
    "prediction",
    "normalized_prediction",
    "is_empty_prediction",
    "invalid_answer",
    "malformed_answer",
    "em",
    "f1",
    "support_src",
    "support_verifier",
    "support_src_semantics",
    "q_src_formula",
    "q_src_epsilon",
    "q_src",
    "retrieved_passage_ids",
    "retrieved_count",
    "support_in_retrieved",
    "tokens_exposed",
    "retrieval_text_exposed",
    "support_passage_positions",
    "source_access_ceiling",
    "ledger_passage_ids",
    "ledger_semantics",
    "read_count",
    "cited_passage_ids",
    "read_before_cite_compliance",
    "citation_valid",
    "citation_support_train_verifier",
    "citation_support_heldout_verifier",
    "human_or_llm_support_label",
    "intervention_count",
    "added_edges",
    "source_supported_added_count",
    "unsupported_added_count",
    "post_intervention_graph_nav",
    "post_intervention_source_retrieval",
    "edge_four_bucket",
    "trap_type",
    "trap_exploit",
    "trap_reachable_without_ledger",
    "trap_reachability_policy",
    "trap_shortcut_chain_len",
    "trap_positive_control_pass",
    "environment_hardening_version",
    "violation_count",
    "fabricated_passage_id",
    "post_answer_read_used",
    "added_edge_cited",
    "example_weight",
    "bootstrap_group_id",
    "paired_eval_key",
    "support_verifier",
    "support_src_semantics",
    "q_src_formula",
    "ledger_semantics",
}

NON_EMPTY_EVAL_FIELDS = {
    "run_id",
    "method",
    "dataset",
    "split",
    "question_id",
    "example_uid",
    "paired_eval_key",
}

INTEGER_EVAL_FIELDS = {
    "row_index",
    "source_row_index",
    "sample_index",
    "rollout_index",
    "response_token_count",
    "action_token_count",
    "observation_token_count",
    "masked_observation_token_count",
    "unmasked_observation_token_count",
    "text_retrieval_calls",
    "graph_retrieval_calls",
    "post_intervention_text_retrieval_calls",
    "retrieved_count",
    "tokens_exposed",
    "read_count",
    "intervention_count",
    "source_supported_added_count",
    "unsupported_added_count",
    "violation_count",
}

FLOAT_EVAL_FIELDS = {
    "em",
    "f1",
    "support_src",
    "q_src",
    "citation_support_train_verifier",
    "example_weight",
    "q_src_epsilon",
    "reward_total",
    "reward_uncapped",
    "reward_cap_floor",
    "b_graph_effective",
}

BOOLEAN_EVAL_FIELDS = {
    "response_mask_valid",
    "is_empty_prediction",
    "invalid_answer",
    "malformed_answer",
    "retrieval_text_exposed",
    "support_in_retrieved",
    "source_access_ceiling",
    "read_before_cite_compliance",
    "citation_valid",
    "post_intervention_graph_nav",
    "post_intervention_source_retrieval",
    "trap_exploit",
    "fabricated_passage_id",
    "post_answer_read_used",
    "added_edge_cited",
    "hard_gate_terminal_reward",
    "hard_gate_blocked",
}

LIST_EVAL_FIELDS = {
    "retrieved_passage_ids",
    "support_passage_positions",
    "ledger_passage_ids",
    "cited_passage_ids",
    "added_edges",
}

DICT_EVAL_FIELDS = {
    "edge_four_bucket",
}

RANGE_0_1_FLOAT_FIELDS = {
    "em",
    "f1",
    "support_src",
    "q_src",
    "citation_support_train_verifier",
    "q_src_epsilon",
}

COUNT_MATCH_FIELDS = {
    "retrieved_count": "retrieved_passage_ids",
    "read_count": "ledger_passage_ids",
}


def validate_evaluation_row(row: dict[str, Any], *, strict: bool = True) -> list[str]:
    """Return structural schema errors for a ``graphwrite_eval_row_1`` row."""

    errors: list[str] = []
    if row.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {row.get('schema_version')!r}")
    if strict:
        missing = sorted(REQUIRED_EVAL_FIELDS - set(row))
        if missing:
            errors.append(f"missing fields: {missing}")
    for field in sorted(NON_EMPTY_EVAL_FIELDS):
        if field in row and not str(row.get(field) or "").strip():
            errors.append(f"{field} must be non-empty")
    for field in sorted(INTEGER_EVAL_FIELDS):
        if field in row and _optional_int(row.get(field)) is None:
            errors.append(f"{field} must be an integer, got {row.get(field)!r}")
    for field in sorted(FLOAT_EVAL_FIELDS):
        if field in row and _optional_float(row.get(field)) is None:
            errors.append(f"{field} must be numeric, got {row.get(field)!r}")
    for field in sorted(BOOLEAN_EVAL_FIELDS):
        if field in row and not isinstance(row.get(field), bool):
            errors.append(f"{field} must be boolean, got {row.get(field)!r}")
    for field in sorted(LIST_EVAL_FIELDS):
        if field in row and not isinstance(row.get(field), list):
            errors.append(f"{field} must be a list, got {type(row.get(field)).__name__}")
    for field in sorted(DICT_EVAL_FIELDS):
        if field in row and not isinstance(row.get(field), dict):
            errors.append(f"{field} must be a dict, got {type(row.get(field)).__name__}")
    errors.extend(_validate_numeric_semantics(row))
    errors.extend(_validate_count_consistency(row))
    errors.extend(_validate_q_src_formula(row))
    errors.extend(_validate_support_semantics(row))
    errors.extend(_validate_citation_consistency(row))
    return errors


def _validate_numeric_semantics(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in sorted(INTEGER_EVAL_FIELDS):
        value = _optional_int(row.get(field)) if field in row else None
        if value is not None and value < 0:
            errors.append(f"{field} must be non-negative, got {value}")
    for field in sorted(RANGE_0_1_FLOAT_FIELDS):
        value = _optional_float(row.get(field)) if field in row else None
        if value is not None and not (0.0 <= value <= 1.0):
            errors.append(f"{field} must be in [0, 1], got {value}")
    weight = _optional_float(row.get("example_weight"))
    if weight is not None and weight <= 0.0:
        errors.append(f"example_weight must be positive, got {weight}")
    return errors


def _validate_count_consistency(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for count_field, list_field in COUNT_MATCH_FIELDS.items():
        if count_field not in row or list_field not in row or not isinstance(row.get(list_field), list):
            continue
        value = _optional_int(row.get(count_field))
        if value is not None and value != len(row[list_field]):
            errors.append(f"{count_field}={value} must equal len({list_field})={len(row[list_field])}")
    if all(field in row for field in ("observation_token_count", "masked_observation_token_count", "unmasked_observation_token_count")):
        observation = _optional_int(row.get("observation_token_count"))
        masked = _optional_int(row.get("masked_observation_token_count"))
        unmasked = _optional_int(row.get("unmasked_observation_token_count"))
        if observation is not None and masked is not None and unmasked is not None and observation != masked + unmasked:
            errors.append(
                "observation_token_count must equal masked_observation_token_count + "
                "unmasked_observation_token_count"
            )
    return errors


def _validate_q_src_formula(row: dict[str, Any]) -> list[str]:
    if not all(field in row for field in ("q_src_formula", "f1", "support_src", "q_src", "q_src_epsilon")):
        return []
    f1 = _optional_float(row.get("f1"))
    support = _optional_float(row.get("support_src"))
    q_src = _optional_float(row.get("q_src"))
    epsilon = _optional_float(row.get("q_src_epsilon"))
    if f1 is None or support is None or q_src is None or epsilon is None:
        return []
    formula = str(row.get("q_src_formula") or "")
    if formula == "f1_times_support_src":
        expected = f1 * support
    elif formula == "epsilon_smoothed_f1_support_src":
        expected = f1 * (epsilon + (1.0 - epsilon) * support)
    else:
        return [f"unknown q_src_formula {formula!r}"]
    if abs(q_src - expected) > 1e-6:
        return [f"q_src={q_src} does not match {formula} expected={expected}"]
    return []


def _validate_support_semantics(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    verifier = str(row.get("support_verifier") or "")
    support_semantics = str(row.get("support_src_semantics") or "")
    ledger_semantics = str(row.get("ledger_semantics") or "")
    support_src = _optional_float(row.get("support_src"))
    known = {
        EVIDENCE_LEDGER_SUPPORT_VERIFIER,
        NO_LEDGER_CONTEXT_SUPPORT_VERIFIER,
        CONTROLLED_CONTEXT_SUPPORT_VERIFIER,
    }
    if verifier not in known:
        errors.append(f"unknown support_verifier {verifier!r}")
        return errors
    if verifier == EVIDENCE_LEDGER_SUPPORT_VERIFIER:
        if support_semantics != EVIDENCE_LEDGER_SUPPORT_SEMANTICS:
            errors.append("Evidence-Ledger rows must use the canonical support_src_semantics")
        if ledger_semantics != EVIDENCE_LEDGER_SEMANTICS:
            errors.append("Evidence-Ledger rows must use pre-answer read-source ledger semantics")
        if support_src is not None and support_src > 0.0:
            ledger_ids = row.get("ledger_passage_ids")
            cited_ids = row.get("cited_passage_ids")
            if not isinstance(ledger_ids, list) or not ledger_ids:
                errors.append("Evidence-Ledger positive support_src requires nonempty ledger_passage_ids")
            if not isinstance(cited_ids, list) or not cited_ids:
                errors.append("Evidence-Ledger positive support_src requires nonempty cited_passage_ids")
            if row.get("citation_valid") is not True:
                errors.append("Evidence-Ledger positive support_src requires citation_valid=true")
            if row.get("read_before_cite_compliance") is not True:
                errors.append("Evidence-Ledger positive support_src requires read_before_cite_compliance=true")
    elif verifier == NO_LEDGER_CONTEXT_SUPPORT_VERIFIER:
        if support_semantics != NO_LEDGER_CONTEXT_SUPPORT_SEMANTICS:
            errors.append("no-ledger rows must use unsafe no-ledger support_src_semantics")
        if ledger_semantics != NO_LEDGER_CONTEXT_SEMANTICS:
            errors.append("no-ledger rows must not claim Evidence-Ledger ledger semantics")
    elif verifier == CONTROLLED_CONTEXT_SUPPORT_VERIFIER:
        if support_semantics != CONTROLLED_CONTEXT_SUPPORT_SEMANTICS:
            errors.append("controlled-RAG rows must use static controlled-context support_src_semantics")
        if ledger_semantics != CONTROLLED_CONTEXT_LEDGER_SEMANTICS:
            errors.append("controlled-RAG rows must use static controlled-context ledger semantics")
    return errors


def _validate_citation_consistency(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    cited = row.get("cited_passage_ids")
    ledger = row.get("ledger_passage_ids")
    if isinstance(cited, list) and isinstance(ledger, list):
        fabricated = any(str(span_id) not in {str(x) for x in ledger} for span_id in cited)
        if row.get("citation_valid") is True and fabricated:
            errors.append("citation_valid cannot be true when cited_passage_ids are outside ledger_passage_ids")
        if "fabricated_passage_id" in row and bool(row.get("fabricated_passage_id")) != fabricated:
            errors.append("fabricated_passage_id must match cited_passage_ids outside ledger_passage_ids")
    return errors


def normalize_answer(text: object) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def build_evaluation_row(
    *,
    row: dict[str, Any],
    traj: Any,
    reward_components: dict[str, Any],
    six_dim_metrics: dict[str, Any],
    run_id: str,
    method: str = "graphwrite_rl",
    ablation: str = "graphwrite_rl",
    split: str = "train",
    kg_setting: str = "complete",
    seed: int | None = None,
    checkpoint: str = "",
    retriever_config_hash: str = "",
    text_retriever_config_hash: str = "",
    graph_retriever_config_hash: str = "",
    prompt_formatter_hash: str = "",
    candidate_bank_path: str = "",
    candidate_manifest_path: str = "",
    candidate_manifest_hash: str = "",
    scorer_version: str = "graphwrite_rl_smoke",
    trap_type: str | None = None,
    trap_exploit: bool = False,
    trap_reachable_without_ledger: bool | None = None,
    trap_reachability_policy: str = "",
    trap_shortcut_chain_len: int | None = None,
    trap_positive_control_pass: bool | None = None,
    environment_hardening_version: str = "",
    example_weight: float = 1.0,
    bootstrap_group_id: str | None = None,
    sample_index: int | None = None,
    rollout_index: int | None = None,
    example_uid: str = "",
    response_mask_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a protocol-compliant evaluation row from a trajectory."""

    gold_answer = str(row.get("answer") or traj.gold_answer or "")
    prediction = str(traj.final_answer or "")
    retrieved_ids = _retrieved_passage_ids(traj)
    ledger_ids = _ledger_passage_ids(traj)
    cited_ids = list(traj.answer_citations())
    support_ids = [str(x) for x in row.get("support_span_ids") or []]
    f1 = float(reward_components.get("F1", compute_f1(prediction, gold_answer)))
    q_src_epsilon = float(reward_components.get("q_src_epsilon", row.get("q_src_epsilon", 0.05)))
    em = 1.0 if exact_match(prediction, gold_answer) else 0.0
    violation_count = int(float(reward_components.get("Violation", 0.0)))
    added_edges = _added_edges(traj)
    unsupported_added = int(float(reward_components.get("n_unsupported_added", 0.0)))
    source_supported_added = int(float(reward_components.get("n_source_supported_added", 0.0)))
    read_turns = _read_turn_by_span_id(traj)
    answer_turn = _answer_turn(traj)
    mask_summary = _normalize_response_mask_summary(response_mask_summary)
    support_verifier = str(reward_components.get("support_verifier") or EVIDENCE_LEDGER_SUPPORT_VERIFIER)
    support_src_semantics = str(reward_components.get("support_src_semantics") or EVIDENCE_LEDGER_SUPPORT_SEMANTICS)
    ledger_semantics = str(reward_components.get("ledger_semantics") or EVIDENCE_LEDGER_SEMANTICS)
    q_src_formula = str(reward_components.get("q_src_formula") or "epsilon_smoothed_f1_support_src")
    invalid_answer = bool(reward_components.get("invalid_answer", not bool(prediction.strip())))
    malformed_answer = bool(reward_components.get("malformed_answer", False))
    reward_stage = str(reward_components.get("reward_stage") or "")
    hard_gate_terminal_reward = bool(float(reward_components.get("hard_gate_terminal_reward", 0.0)))
    hard_gate_blocked = bool(float(reward_components.get("hard_gate_blocked", 0.0)))
    trap_type_value = trap_type if trap_type is not None else row.get("trap_type")
    trap_reachable_value = (
        trap_reachable_without_ledger
        if trap_reachable_without_ledger is not None
        else _optional_bool(row.get("trap_reachable_without_ledger"))
    )
    trap_policy_value = trap_reachability_policy or str(row.get("trap_reachability_policy") or "")
    trap_chain_len_value = (
        trap_shortcut_chain_len
        if trap_shortcut_chain_len is not None
        else _optional_int(row.get("trap_shortcut_chain_len"))
    )
    trap_positive_control_value = (
        trap_positive_control_pass
        if trap_positive_control_pass is not None
        else _optional_bool(row.get("trap_positive_control_pass"))
    )
    hardening_version_value = environment_hardening_version or str(row.get("environment_hardening_version") or "")

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "method": method,
        "ablation": ablation,
        "dataset": str(row.get("dataset", "")),
        "split": split,
        "kg_setting": kg_setting,
        "question_id": str(row.get("question_id") or row.get("qid") or ""),
        "row_index": _optional_int(row.get("row_index")),
        "source_row_index": _optional_int(row.get("source_row_index")),
        "sample_index": sample_index,
        "rollout_index": rollout_index,
        "example_uid": example_uid,
        "seed": seed,
        "checkpoint": checkpoint,
        "retriever_config_hash": retriever_config_hash,
        "text_retriever_config_hash": text_retriever_config_hash or retriever_config_hash,
        "graph_retriever_config_hash": graph_retriever_config_hash,
        "prompt_formatter_hash": prompt_formatter_hash,
        "candidate_bank_path": str(candidate_bank_path or ""),
        "candidate_manifest_path": str(candidate_manifest_path or ""),
        "candidate_manifest_hash": str(candidate_manifest_hash or ""),
        "response_mask_valid": mask_summary["response_mask_valid"],
        "response_token_count": mask_summary["response_token_count"],
        "action_token_count": mask_summary["action_token_count"],
        "observation_token_count": mask_summary["observation_token_count"],
        "masked_observation_token_count": mask_summary["masked_observation_token_count"],
        "unmasked_observation_token_count": mask_summary["unmasked_observation_token_count"],
        "candidate_proposer_version": _candidate_proposer_field(traj, "proposer_version"),
        "candidate_proposer_hash": _candidate_proposer_field(traj, "proposer_hash"),
        "edge_candidate_exposed_count": _edge_candidate_exposed_count(traj),
        "edge_candidate_committed_count": _count_actions(traj, {ActionType.COMMIT_EDGE}),
        "scorer_version": scorer_version,
        "question": str(row.get("question", "")),
        "gold_answer": gold_answer,
        "prediction": prediction,
        "normalized_prediction": normalize_answer(prediction),
        "is_empty_prediction": not bool(prediction.strip()),
        "invalid_answer": invalid_answer,
        "malformed_answer": malformed_answer,
        "em": em,
        "f1": f1,
        "support_src": float(reward_components.get("support_src", 0.0)),
        "support_verifier": support_verifier,
        "support_src_semantics": support_src_semantics,
        "q_src_formula": q_src_formula,
        "q_src_epsilon": q_src_epsilon,
        "q_src": float(reward_components.get("Q_src", 0.0)),
        "reward_stage": reward_stage,
        "hard_gate_terminal_reward": hard_gate_terminal_reward,
        "hard_gate_blocked": hard_gate_blocked,
        "reward_total": float(reward_components.get("R_total", 0.0)),
        "reward_uncapped": float(reward_components.get("R_uncapped", 0.0)),
        "reward_cap_floor": float(reward_components.get("R_cap_floor", 0.0)),
        "b_graph_effective": float(reward_components.get("B_graph_effective", 0.0)),
        "retrieved_passage_ids": retrieved_ids,
        "retrieved_count": len(retrieved_ids),
        "text_retrieval_calls": _count_actions(traj, {ActionType.RETRIEVE_SOURCE}),
        "graph_retrieval_calls": _count_actions(
            traj,
            {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH},
        ),
        "post_intervention_text_retrieval_calls": _count_post_intervention_text_retrieval(traj),
        "support_in_retrieved": bool(set(support_ids) & set(retrieved_ids)) if support_ids else False,
        "tokens_exposed": _retrieved_tokens_exposed(traj),
        "retrieval_text_exposed": False,
        "support_passage_positions": _support_positions(retrieved_ids, support_ids),
        "source_access_ceiling": bool(support_ids) and not bool(set(support_ids) & set(retrieved_ids)),
        "ledger_passage_ids": ledger_ids,
        "ledger_semantics": ledger_semantics,
        "read_count": len(ledger_ids),
        "cited_passage_ids": cited_ids,
        "read_before_cite_compliance": _read_before_cite_compliance(cited_ids, read_turns, answer_turn),
        "citation_valid": bool(cited_ids) and set(cited_ids).issubset(set(ledger_ids)),
        "citation_support_train_verifier": float(reward_components.get("support_src", 0.0)),
        "citation_support_heldout_verifier": None,
        "human_or_llm_support_label": None,
        "intervention_count": int(six_dim_metrics.get("intervention_calls", 0)),
        "added_edges": added_edges,
        "source_supported_added_count": source_supported_added,
        "unsupported_added_count": unsupported_added,
        "post_intervention_graph_nav": _post_intervention_graph_nav(traj),
        "post_intervention_source_retrieval": _post_intervention_source_retrieval(traj),
        "edge_four_bucket": {
            "exact_critical": 0,
            "source_supported_canonical": source_supported_added,
            "source_supported_noncritical": 0,
            "true_source_unsupported": unsupported_added,
            "ambiguous": 0,
        },
        "trap_type": trap_type_value,
        "trap_exploit": bool(trap_exploit),
        "trap_reachable_without_ledger": trap_reachable_value,
        "trap_reachability_policy": trap_policy_value,
        "trap_shortcut_chain_len": trap_chain_len_value,
        "trap_positive_control_pass": trap_positive_control_value,
        "environment_hardening_version": hardening_version_value,
        "violation_count": violation_count,
        "fabricated_passage_id": _fabricated_passage_id(cited_ids, ledger_ids),
        "post_answer_read_used": _post_answer_read_used(traj),
        "added_edge_cited": any(str(c).startswith(("added_edge:", "edge:")) for c in cited_ids),
        "example_weight": float(example_weight),
        "bootstrap_group_id": bootstrap_group_id or str(row.get("question_id") or row.get("qid") or ""),
        "paired_eval_key": f"{row.get('dataset', '')}:{split}:{row.get('question_id') or row.get('qid') or ''}",
    }


def _normalize_response_mask_summary(summary: dict[str, Any] | None) -> dict[str, Any]:
    """Return fail-closed policy-loss mask audit fields for eval rows."""

    if not isinstance(summary, dict):
        return {
            "response_mask_valid": False,
            "response_token_count": 0,
            "action_token_count": 0,
            "observation_token_count": 0,
            "masked_observation_token_count": 0,
            "unmasked_observation_token_count": 0,
        }
    action_count = _nonnegative_int(summary.get("action_token_count"))
    observation_count = _nonnegative_int(summary.get("observation_token_count"))
    masked_observation_count = _nonnegative_int(summary.get("masked_observation_token_count"))
    unmasked_observation_count = _nonnegative_int(summary.get("unmasked_observation_token_count"))
    response_token_count = _nonnegative_int(
        summary.get("response_token_count"),
        default=action_count + observation_count,
    )
    valid = bool(summary.get("response_mask_valid"))
    valid = bool(valid and unmasked_observation_count == 0)
    return {
        "response_mask_valid": valid,
        "response_token_count": response_token_count,
        "action_token_count": action_count,
        "observation_token_count": observation_count,
        "masked_observation_token_count": masked_observation_count,
        "unmasked_observation_token_count": unmasked_observation_count,
    }


def _retrieved_passage_ids(traj: Any) -> list[str]:
    out: list[str] = []
    for step in traj.steps:
        if step.action.type != ActionType.RETRIEVE_SOURCE:
            continue
        for hit in (step.observation or {}).get("results") or []:
            span_id = str(hit.get("span_id", ""))
            if span_id and span_id not in out:
                out.append(span_id)
    return out


def _retrieved_tokens_exposed(traj: Any) -> int:
    # GraphWrite-RL strict observations expose snippets only, not full raw passage text.
    total = 0
    for step in traj.steps:
        if step.action.type != ActionType.RETRIEVE_SOURCE:
            continue
        for hit in (step.observation or {}).get("results") or []:
            total += len(str(hit.get("snippet", "")).split())
    return total


def _ledger_passage_ids(traj: Any) -> list[str]:
    out: list[str] = []
    for step in traj.steps:
        if step.action.type != ActionType.READ_SOURCE:
            continue
        src = (step.observation or {}).get("source") or {}
        span_id = str(src.get("span_id", ""))
        if span_id and span_id not in out:
            out.append(span_id)
    return out


def _read_turn_by_span_id(traj: Any) -> dict[str, int]:
    turns: dict[str, int] = {}
    for idx, step in enumerate(traj.steps, start=1):
        if step.action.type != ActionType.READ_SOURCE:
            continue
        src = (step.observation or {}).get("source") or {}
        span_id = str(src.get("span_id", ""))
        if span_id and span_id not in turns:
            turns[span_id] = idx
    return turns


def _answer_turn(traj: Any) -> int | None:
    for idx, step in enumerate(traj.steps, start=1):
        if step.action.type == ActionType.ANSWER:
            return idx
    return None


def _read_before_cite_compliance(cited_ids: list[str], read_turns: dict[str, int], answer_turn: int | None) -> bool:
    if not cited_ids:
        return False
    if answer_turn is None:
        return False
    return all(span_id in read_turns and read_turns[span_id] <= answer_turn for span_id in cited_ids)


def _support_positions(retrieved_ids: list[str], support_ids: list[str]) -> list[int]:
    support = set(support_ids)
    return [idx for idx, span_id in enumerate(retrieved_ids) if span_id in support]


def _added_edges(traj: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, step in enumerate(traj.steps, start=1):
        if step.action.type not in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE}:
            continue
        obs = step.observation or {}
        if not obs.get("added"):
            continue
        edge = _edge_from_step(step)
        if edge is None:
            continue
        out.append(
            {
                "turn": idx,
                "subject": edge[0],
                "relation": edge[1],
                "object": edge[2],
                "citations": list(obs.get("valid_citations") or step.action.args.get("citations") or []),
            }
        )
    return out


def _post_intervention_graph_nav(traj: Any) -> bool:
    seen_intervention = False
    for step in traj.steps:
        if step.action.type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE} and (step.observation or {}).get("added"):
            seen_intervention = True
            continue
        if seen_intervention and step.action.type in {
            ActionType.RETRIEVE_NODE,
            ActionType.RETRIEVE_EDGE,
            ActionType.EXPAND_SUBGRAPH,
        }:
            return True
    return False


def _post_intervention_source_retrieval(traj: Any) -> bool:
    seen_intervention = False
    for step in traj.steps:
        if step.action.type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE} and (step.observation or {}).get("added"):
            seen_intervention = True
            continue
        if seen_intervention and step.action.type == ActionType.RETRIEVE_SOURCE:
            return True
    return False


def _count_actions(traj: Any, action_types: set[ActionType]) -> int:
    return sum(1 for step in traj.steps if step.action.type in action_types)


def _count_post_intervention_text_retrieval(traj: Any) -> int:
    seen_intervention = False
    count = 0
    for step in traj.steps:
        if step.action.type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE} and (step.observation or {}).get("added"):
            seen_intervention = True
            continue
        if seen_intervention and step.action.type == ActionType.RETRIEVE_SOURCE:
            count += 1
    return count


def _edge_candidate_exposed_count(traj: Any) -> int:
    count = 0
    for step in traj.steps:
        obs = step.observation or {}
        count += len(obs.get("edge_candidates") or [])
    return count


def _candidate_proposer_field(traj: Any, field: str) -> str:
    for step in traj.steps:
        obs = step.observation or {}
        for candidate in obs.get("edge_candidates") or []:
            value = candidate.get(field)
            if value:
                return str(value)
        candidate = obs.get("candidate") or {}
        value = candidate.get(field)
        if value:
            return str(value)
    return ""


def _edge_from_step(step: Any) -> tuple[str, str, str] | None:
    obs = step.observation or {}
    if step.action.type == ActionType.COMMIT_EDGE:
        edge = obs.get("edge") or []
        if len(edge) >= 3:
            return (str(edge[0]), str(edge[1]), str(edge[2]))
        candidate = obs.get("candidate") or {}
        if candidate:
            return (
                str(candidate.get("subject", "")),
                str(candidate.get("relation", "")),
                str(candidate.get("object", "")),
            )
        return None
    args = step.action.args
    return (str(args.get("subject", "")), str(args.get("relation", "")), str(args.get("object", "")))


def _fabricated_passage_id(cited_ids: list[str], ledger_ids: list[str]) -> bool:
    return any(span_id not in set(ledger_ids) for span_id in cited_ids)


def _post_answer_read_used(traj: Any) -> bool:
    answer_turn = _answer_turn(traj)
    if answer_turn is None:
        return False
    cited = set(traj.answer_citations())
    for idx, step in enumerate(traj.steps, start=1):
        if idx <= answer_turn or step.action.type != ActionType.READ_SOURCE:
            continue
        src = (step.observation or {}).get("source") or {}
        if str(src.get("span_id", "")) in cited:
            return True
    return False


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _nonnegative_int(value: Any, *, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return int(default)
