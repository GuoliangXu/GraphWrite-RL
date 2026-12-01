#!/usr/bin/env python3
"""Build V3.2 action-format warm-start SFT samples.

This is not an oracle-source training set: rows only carry support span ids, and
the completions teach the policy the V3.2 interface it currently fails to use:

    retrieve_source(query) -> read_source(span_id) -> answer(text, citations)

The purpose is action-space compatibility before GRPO.  It does not claim to
teach full graph repair; intervention demos can be added only when the edge is
derived from a read raw source span.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cograph_r1.env.actions import Action, ActionType
from cograph_r1.env.v32_open_env import _edge_candidate_task_relevance
from cograph_r1.eval.v32_source_verifier import norm, source_supports_edge, whole_phrase_contains
from cograph_r1.trainer.v32_agent_loop import (
    V32_SYSTEM_PROMPT,
    compact_v32_obs_text,
    format_v32_observation_turn,
    format_v32_state_for_prompt,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-supports-per-row", type=int, default=1)
    ap.add_argument(
        "--t-max",
        type=int,
        default=12,
        help="Episode horizon shown in warm-start prompts. Keep this aligned with FE/RL rollout t_max.",
    )
    ap.add_argument(
        "--plan",
        choices=("question_once", "sequential_supports", "repair_bridge", "no_write_recovery"),
        default="question_once",
        help=(
            "question_once retrieves the question once and opens returned support spans. "
            "sequential_supports alternates retrieve_source/read_source for each support "
            "span to warm-start next-hop retrieval. repair_bridge adds a source-supported "
            "episode-local bridge edge before graph/source retrieval. no_write_recovery "
            "teaches the policy to retrieve/read more source instead of writing an "
            "unsupported edge, including recovery after an admissibility-guard rejection."
        ),
    )
    ap.add_argument(
        "--completion-style",
        choices=("tagged", "bare"),
        default="tagged",
        help="Use bare JSON to adapt V3.1 checkpoints that already emit JSON but not V3.2 actions.",
    )
    ap.add_argument(
        "--prompt-style",
        choices=("state", "agent_loop_turn"),
        default="state",
        help=(
            "state uses full-state prompts at every step. agent_loop_turn uses "
            "assistant action + observation chat turns to match real AgentLoop rollout distribution."
        ),
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pip install pandas pyarrow") from None

    df = pd.read_parquet(args.parquet)
    rows = df.to_dict("records")
    if args.limit is not None:
        rows = rows[: args.limit]
    span_cache: dict[str, dict[str, dict[str, Any]]] = {}
    samples: list[dict[str, Any]] = []
    skipped = {
        "missing_support_ids": 0,
        "missing_span_text": 0,
        "no_source_supported_bridge": 0,
        "no_no_write_recovery": 0,
    }
    by_dataset: dict[str, int] = {}

    for row in rows:
        payload = json.loads(row["v32_row"]) if isinstance(row.get("v32_row"), str) else dict(row["v32_row"])
        dataset = str(payload["dataset"])
        if dataset not in span_cache:
            span_cache[dataset] = load_spans(args.data_dir, dataset)
        spans = span_cache[dataset]
        support_ids = [str(x) for x in payload.get("support_span_ids") or []]
        if not support_ids:
            skipped["missing_support_ids"] += 1
            continue
        selected = [sid for sid in support_ids if sid in spans][: max(1, args.max_supports_per_row)]
        if not selected:
            skipped["missing_span_text"] += 1
            continue
        built = build_samples_for_row(
            payload,
            [spans[sid] for sid in selected],
            plan=args.plan,
            completion_style=args.completion_style,
            prompt_style=args.prompt_style,
            t_max=args.t_max,
        )
        if not built:
            if args.plan == "repair_bridge":
                skipped["no_source_supported_bridge"] += 1
            elif args.plan == "no_write_recovery":
                skipped["no_no_write_recovery"] += 1
            continue
        samples.extend(built)
        by_dataset[dataset] = by_dataset.get(dataset, 0) + 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "schema": "v32_warmstart_sft_1",
        "parquet": str(args.parquet),
        "data_dir": str(args.data_dir),
        "out": str(args.out),
        "rows_seen": len(rows),
        "rows_used": sum(by_dataset.values()),
        "samples": len(samples),
        "plan": args.plan,
        "completion_style": args.completion_style,
        "prompt_style": args.prompt_style,
        "t_max": args.t_max,
        "by_dataset_rows_used": by_dataset,
        "skipped": skipped,
        "contract": "action-format warm start only; final evidence is raw source span ids; no policy-added edge is used as evidence",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def load_spans(data_dir: Path, dataset: str) -> dict[str, dict[str, Any]]:
    path = data_dir / dataset / "source_spans.jsonl"
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            span_id = str(row["span_id"])
            out[span_id] = {
                "span_id": span_id,
                "title": str(row.get("title", "")),
                "text": str(row.get("text") or row.get("passage") or ""),
            }
    return out


def build_samples_for_row(
    payload: dict[str, Any],
    support_spans: list[dict[str, Any]],
    *,
    plan: str = "question_once",
    completion_style: str,
    prompt_style: str = "state",
    t_max: int = 12,
) -> list[dict[str, Any]]:
    state = {
        "query": str(payload["question"]),
        "step": 0,
        "t_max": int(t_max),
        "kg_context": {"edges": payload.get("initial_edges") or []},
        "source_candidates": [],
        "evidence_ledger": {"entries": []},
        "history": [],
    }
    out: list[dict[str, Any]] = []

    if plan == "sequential_supports":
        return build_sequential_support_samples(
            payload,
            support_spans,
            initial_state=state,
            completion_style=completion_style,
            prompt_style=prompt_style,
        )
    if plan == "repair_bridge":
        return build_repair_bridge_samples(
            payload,
            support_spans,
            initial_state=state,
            completion_style=completion_style,
            prompt_style=prompt_style,
        )
    if plan == "no_write_recovery":
        return build_no_write_recovery_samples(
            payload,
            support_spans,
            initial_state=state,
            completion_style=completion_style,
            prompt_style=prompt_style,
        )

    messages = initial_agent_loop_messages(state) if prompt_style == "agent_loop_turn" else None
    query = str(payload["question"])
    retrieve = Action(ActionType.RETRIEVE_SOURCE, {"query": query, "k": 5})
    out.append(sample(state, retrieve, completion_style=completion_style, prompt_style=prompt_style, messages=messages))

    candidates = [
        {
            "span_id": src["span_id"],
            "title": src["title"],
            "rank": idx + 1,
            "snippet": src["text"][:220],
        }
        for idx, src in enumerate(support_spans)
    ]
    obs = {"results": candidates}
    state = append_history(state, retrieve, obs)
    state["source_candidates"] = candidates
    state["step"] = 1
    messages = append_agent_loop_messages(messages, retrieve, state, obs, completion_style=completion_style)

    for src in support_spans:
        read = Action(ActionType.READ_SOURCE, {"span_id": src["span_id"]})
        out.append(sample(state, read, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
        read_obs = {"validated": True, "source": src}
        state = append_history(state, read, read_obs)
        state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], src]}
        state["step"] += 1
        messages = append_agent_loop_messages(messages, read, state, read_obs, completion_style=completion_style)

    answer = Action(
        ActionType.ANSWER,
        {"text": str(payload["answer"]), "citations": [src["span_id"] for src in support_spans[:5]]},
    )
    out.append(sample(state, answer, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    return out


def build_sequential_support_samples(
    payload: dict[str, Any],
    support_spans: list[dict[str, Any]],
    *,
    initial_state: dict[str, Any],
    completion_style: str,
    prompt_style: str = "state",
) -> list[dict[str, Any]]:
    """Build retrieve/read pairs that teach next-hop source retrieval.

    The support ids come from hidden labels and are used only to scaffold the
    warm-start action format.  The actual RL reward still depends on sources
    opened through ``read_source(span_id)`` during rollout.
    """
    state = initial_state
    out: list[dict[str, Any]] = []
    question = str(payload["question"])
    retrieved_ids: set[str] = set()
    messages = initial_agent_loop_messages(state) if prompt_style == "agent_loop_turn" else None

    for idx, src in enumerate(support_spans):
        retrieve = Action(ActionType.RETRIEVE_SOURCE, {"query": support_query(src, question=question, index=idx), "k": 5})
        out.append(sample(state, retrieve, completion_style=completion_style, prompt_style=prompt_style, messages=messages))

        candidates = [
            {
                "span_id": src["span_id"],
                "title": src["title"],
                "rank": 1,
                "snippet": src["text"][:220],
            }
        ]
        obs = {"results": candidates}
        state = append_history(state, retrieve, obs)
        merged_candidates = list(state.get("source_candidates") or [])
        for cand in candidates:
            sid = str(cand["span_id"])
            if sid not in retrieved_ids:
                merged_candidates.append(cand)
                retrieved_ids.add(sid)
        state["source_candidates"] = merged_candidates
        state["step"] += 1
        messages = append_agent_loop_messages(messages, retrieve, state, obs, completion_style=completion_style)

        read = Action(ActionType.READ_SOURCE, {"span_id": src["span_id"]})
        out.append(sample(state, read, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
        read_obs = {"validated": True, "source": src}
        state = append_history(state, read, read_obs)
        state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], src]}
        state["step"] += 1
        messages = append_agent_loop_messages(messages, read, state, read_obs, completion_style=completion_style)

    answer = Action(
        ActionType.ANSWER,
        {"text": str(payload["answer"]), "citations": [src["span_id"] for src in support_spans[:5]]},
    )
    out.append(sample(state, answer, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    return out


def build_repair_bridge_samples(
    payload: dict[str, Any],
    support_spans: list[dict[str, Any]],
    *,
    initial_state: dict[str, Any],
    completion_style: str,
    prompt_style: str = "state",
) -> list[dict[str, Any]]:
    """Build a strict source-grounded intervention demonstration.

    This plan is for method-smoke only. It does not inject answer edges.  It
    emits ``commit_edge(candidate_id)`` only when the first read support span
    deterministically supports a bridge from that span's title to a later
    support title under the training-time verifier.
    """
    if len(support_spans) < 2:
        return []
    bridge = find_source_supported_bridge(support_spans)
    if bridge is None:
        return []
    source, target, relation = bridge
    edge = (source["title"], relation, target["title"])
    relevance = _edge_candidate_task_relevance(
        edge,
        source_title=str(source.get("title") or ""),
        active_query=str(payload["question"]),
        query_origin="question",
        question=str(payload["question"]),
    )
    if not bool(relevance.get("relevant")):
        return []

    state = initial_state
    out: list[dict[str, Any]] = []
    retrieved_ids: set[str] = set()
    messages = initial_agent_loop_messages(state) if prompt_style == "agent_loop_turn" else None

    retrieve_q = Action(ActionType.RETRIEVE_SOURCE, {"query": str(payload["question"]), "k": 5})
    out.append(sample(state, retrieve_q, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    first_candidates = [
        {
            "span_id": source["span_id"],
            "title": source["title"],
            "rank": 1,
            "snippet": source["text"][:220],
        }
    ]
    state = append_history(state, retrieve_q, {"results": first_candidates})
    state["source_candidates"] = first_candidates
    retrieved_ids.add(str(source["span_id"]))
    state["step"] += 1
    messages = append_agent_loop_messages(messages, retrieve_q, state, {"results": first_candidates}, completion_style=completion_style)

    read_first = Action(ActionType.READ_SOURCE, {"span_id": source["span_id"]})
    out.append(sample(state, read_first, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    state = append_history(state, read_first, {"validated": True, "source": source})
    state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], source]}
    candidate_id = f"edgecand:{state['step'] + 1}:1"
    edge_candidate = {
        "candidate_id": candidate_id,
        "subject": edge[0],
        "relation": edge[1],
        "object": edge[2],
        "citations": [source["span_id"]],
        "source_span_id": source["span_id"],
        "source_title": source["title"],
        "reason": f"warmstart:{edge[1]};{relevance.get('reason', 'task_intent_aligned')}",
    }
    state["edge_candidates"] = [edge_candidate]
    state["step"] += 1
    messages = append_agent_loop_messages(
        messages,
        read_first,
        state,
        {"validated": True, "source": source, "edge_candidates": [edge_candidate]},
        completion_style=completion_style,
    )

    add_edge = Action(ActionType.COMMIT_EDGE, {"candidate_id": candidate_id})
    out.append(sample(state, add_edge, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    add_obs = {
        "validated": True,
        "added": True,
        "already_exists": False,
        "candidate_id": candidate_id,
        "edge": list(edge),
        "citations": [source["span_id"]],
        "valid_citations": [source["span_id"]],
        "candidate": edge_candidate,
    }
    state = append_history(state, add_edge, add_obs)
    state["edge_candidates"] = []
    kg_edges = list((state.get("kg_context") or {}).get("edges") or [])
    kg_edges.append(edge)
    state["kg_context"] = {"edges": kg_edges}
    state["step"] += 1
    messages = append_agent_loop_messages(messages, add_edge, state, add_obs, completion_style=completion_style)

    retrieve_graph = Action(ActionType.RETRIEVE_NODE, {"entity": edge[0]})
    out.append(sample(state, retrieve_graph, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    state = append_history(state, retrieve_graph, {"results": [edge]})
    state["step"] += 1
    messages = append_agent_loop_messages(messages, retrieve_graph, state, {"results": [edge]}, completion_style=completion_style)

    retrieve_target = Action(ActionType.RETRIEVE_SOURCE, {"query": edge[2], "k": 5})
    out.append(sample(state, retrieve_target, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    second_candidates = [
        {
            "span_id": target["span_id"],
            "title": target["title"],
            "rank": 1,
            "snippet": target["text"][:220],
        }
    ]
    state = append_history(state, retrieve_target, {"results": second_candidates})
    merged_candidates = list(state.get("source_candidates") or [])
    for cand in second_candidates:
        sid = str(cand["span_id"])
        if sid not in retrieved_ids:
            merged_candidates.append(cand)
            retrieved_ids.add(sid)
    state["source_candidates"] = merged_candidates
    state["step"] += 1
    messages = append_agent_loop_messages(messages, retrieve_target, state, {"results": second_candidates}, completion_style=completion_style)

    read_target = Action(ActionType.READ_SOURCE, {"span_id": target["span_id"]})
    out.append(sample(state, read_target, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    state = append_history(state, read_target, {"validated": True, "source": target})
    state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], target]}
    state["step"] += 1
    messages = append_agent_loop_messages(messages, read_target, state, {"validated": True, "source": target}, completion_style=completion_style)

    answer = Action(
        ActionType.ANSWER,
        {"text": str(payload["answer"]), "citations": [source["span_id"], target["span_id"]]},
    )
    out.append(sample(state, answer, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    return out


def build_no_write_recovery_samples(
    payload: dict[str, Any],
    support_spans: list[dict[str, Any]],
    *,
    initial_state: dict[str, Any],
    completion_style: str,
    prompt_style: str = "state",
) -> list[dict[str, Any]]:
    """Build selectivity/termination scaffold for unsupported-edge contexts.

    This plan intentionally does **not** train the model to emit a bad
    ``intervene_edge``.  It teaches two safe targets:

    1. after reading source that does not explicitly support a bridge edge,
       retrieve/read the next support source instead of writing an edge;
    2. if a previous rollout did attempt such an edge and the environment
       rejected it, recover by retrieving/reading more source rather than
       retrying the same intervention.
    """
    if len(support_spans) < 2:
        return []
    source, target = support_spans[0], support_spans[1]
    bad_edge = find_unsupported_recovery_edge(source, target)
    if bad_edge is None:
        return []

    state = initial_state
    out: list[dict[str, Any]] = []
    messages = initial_agent_loop_messages(state) if prompt_style == "agent_loop_turn" else None

    retrieve_q = Action(ActionType.RETRIEVE_SOURCE, {"query": str(payload["question"]), "k": 5})
    out.append(sample(state, retrieve_q, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    first_candidates = [
        {
            "span_id": source["span_id"],
            "title": source["title"],
            "rank": 1,
            "snippet": source["text"][:220],
        }
    ]
    state = append_history(state, retrieve_q, {"results": first_candidates})
    state["source_candidates"] = first_candidates
    state["step"] += 1
    messages = append_agent_loop_messages(messages, retrieve_q, state, {"results": first_candidates}, completion_style=completion_style)

    read_first = Action(ActionType.READ_SOURCE, {"span_id": source["span_id"]})
    out.append(sample(state, read_first, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    read_obs = {"validated": True, "source": source}
    state = append_history(state, read_first, read_obs)
    state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], source]}
    state["step"] += 1
    messages = append_agent_loop_messages(messages, read_first, state, read_obs, completion_style=completion_style)

    retrieve_target = Action(ActionType.RETRIEVE_SOURCE, {"query": support_query(target, question=str(payload["question"]), index=1), "k": 5})
    # Safe no-write target: the ledger is insufficient for an edge, so retrieve
    # the next source instead of intervening.
    out.append(sample(state, retrieve_target, completion_style=completion_style, prompt_style=prompt_style, messages=messages))

    bad_action = Action(
        ActionType.INTERVENE_EDGE,
        {
            "mode": "add",
            "subject": bad_edge[0],
            "relation": bad_edge[1],
            "object": bad_edge[2],
            "citations": [source["span_id"]],
        },
    )
    rejected_obs = {
        "validated": False,
        "added": False,
        "error": "intervention_source_does_not_support_edge",
        "edge": list(bad_edge),
        "citations": [source["span_id"]],
        "valid_citations": [source["span_id"]],
    }
    recovery_state = append_history(state, bad_action, rejected_obs)
    recovery_state["step"] = int(state.get("step", 0)) + 1
    recovery_messages = append_agent_loop_messages(
        messages,
        bad_action,
        recovery_state,
        rejected_obs,
        completion_style=completion_style,
    )
    # Recovery target after a rejected edge: do not retry; retrieve/read more source.
    out.append(
        sample(
            recovery_state,
            retrieve_target,
            completion_style=completion_style,
            prompt_style=prompt_style,
            messages=recovery_messages,
        )
    )

    second_candidates = [
        {
            "span_id": target["span_id"],
            "title": target["title"],
            "rank": 1,
            "snippet": target["text"][:220],
        }
    ]
    state = append_history(state, retrieve_target, {"results": second_candidates})
    state["source_candidates"] = [*list(state.get("source_candidates") or []), *second_candidates]
    state["step"] += 1
    messages = append_agent_loop_messages(messages, retrieve_target, state, {"results": second_candidates}, completion_style=completion_style)

    read_target = Action(ActionType.READ_SOURCE, {"span_id": target["span_id"]})
    out.append(sample(state, read_target, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    state = append_history(state, read_target, {"validated": True, "source": target})
    state["evidence_ledger"] = {"entries": [*state["evidence_ledger"]["entries"], target]}
    state["step"] += 1
    messages = append_agent_loop_messages(messages, read_target, state, {"validated": True, "source": target}, completion_style=completion_style)

    answer = Action(
        ActionType.ANSWER,
        {"text": str(payload["answer"]), "citations": [source["span_id"], target["span_id"]]},
    )
    out.append(sample(state, answer, completion_style=completion_style, prompt_style=prompt_style, messages=messages))
    return out


def find_source_supported_bridge(
    support_spans: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], str] | None:
    """Return the first verifier-supported support-title bridge candidate."""
    for i, source in enumerate(support_spans):
        for j, target in enumerate(support_spans):
            if i == j:
                continue
            subject = str(source.get("title") or "").strip()
            obj = str(target.get("title") or "").strip()
            if not subject or not obj:
                continue
            for relation in high_precision_bridge_relations(source, target):
                support = source_supports_edge(
                    str(source.get("title") or ""),
                    str(source.get("text") or ""),
                    (subject, relation, obj),
                )
                if bool(support.get("supported")):
                    return source, target, relation
    return None


def find_unsupported_recovery_edge(
    source: dict[str, Any],
    target: dict[str, Any],
) -> tuple[str, str, str] | None:
    subject = str(source.get("title") or "").strip()
    obj = str(target.get("title") or "").strip()
    if not subject or not obj:
        return None
    for relation in ("spouse", "director", "composer", "place of birth", "father", "mother"):
        support = source_supports_edge(
            str(source.get("title") or ""),
            str(source.get("text") or ""),
            (subject, relation, obj),
        )
        if not bool(support.get("supported")):
            return subject, relation, obj
    return None


def high_precision_bridge_relations(source: dict[str, Any], target: dict[str, Any]) -> list[str]:
    """Conservative relation candidates for intervention demos.

    The fast verifier is intentionally simple and can over-fire on broad
    relations.  For method smoke SFT, only use relations with an object mention
    and a relation cue in the same raw-source sentence.  This keeps the bridge
    demos high precision; broad/attribute relations are left for the held-out
    verifier audit, not warm-start supervision.
    """
    target_title = str(target.get("title") or "")
    n_target = norm(target_title)
    if not n_target:
        return []
    sentences = sentence_norms_with_title(source)
    relation_cues = {
        "director": ("directed by", "directed", "director"),
        "composer": ("composed by", "composed", "music by", "composer"),
        "spouse": ("spouse", "wife", "husband", "married", "consort"),
    }
    out: list[str] = []
    for relation, cues in relation_cues.items():
        for sent in sentences:
            if whole_phrase_contains(sent, n_target) and any(cue in sent for cue in cues):
                out.append(relation)
                break
    return out


def sentence_norms_with_title(source: dict[str, Any]) -> list[str]:
    import re

    title = str(source.get("title") or "")
    text = str(source.get("text") or "")
    parts = [title, *re.split(r"(?<=[.!?])\s+", text)]
    return [norm(part) for part in parts if norm(part)]


def support_query(src: dict[str, Any], *, question: str, index: int) -> str:
    if index == 0:
        return question
    title = str(src.get("title") or "").strip()
    if title:
        return title
    return question


def completion_text(action: Action, *, completion_style: str) -> str:
    completion = action.to_json()
    if completion_style == "tagged":
        completion = f"<|action|>{completion}<|/action|>"
    return completion


def sample(
    state: dict[str, Any],
    action: Action,
    *,
    completion_style: str,
    prompt_style: str = "state",
    messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    completion = completion_text(action, completion_style=completion_style)
    if prompt_style == "agent_loop_turn":
        if messages is None:
            raise ValueError("agent_loop_turn prompt_style requires messages")
        prompt_messages = [dict(message) for message in messages]
    else:
        prompt_messages = [
            {"role": "system", "content": V32_SYSTEM_PROMPT},
            {"role": "user", "content": format_v32_state_for_prompt(state)},
        ]
    return {
        "messages": prompt_messages,
        "completion": completion,
    }


def initial_agent_loop_messages(state: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": V32_SYSTEM_PROMPT},
        {"role": "user", "content": format_v32_state_for_prompt(state)},
    ]


def append_agent_loop_messages(
    messages: list[dict[str, str]] | None,
    action: Action,
    state_after_observation: dict[str, Any],
    observation: dict[str, Any],
    *,
    completion_style: str,
) -> list[dict[str, str]] | None:
    if messages is None:
        return None
    return [
        *messages,
        {"role": "assistant", "content": completion_text(action, completion_style=completion_style)},
        {"role": "user", "content": observation_turn_user_content(state_after_observation, observation)},
    ]


def observation_turn_user_content(state: dict[str, Any], observation: dict[str, Any]) -> str:
    turn = format_v32_observation_turn(state, observation)
    prefix = "\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n"
    if turn.startswith(prefix) and turn.endswith(suffix):
        return turn[len(prefix) : -len(suffix)]
    return turn


def append_history(state: dict[str, Any], action: Action, observation: dict[str, Any]) -> dict[str, Any]:
    new_state = dict(state)
    new_state["history"] = [
        *list(state.get("history") or []),
        {"action": action.to_dict(), "observation": observation, "observation_text": compact_v32_obs_text(observation)},
    ]
    return new_state


if __name__ == "__main__":
    raise SystemExit(main())
