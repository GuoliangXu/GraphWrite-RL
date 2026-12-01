"""verl AgentLoop for V3.2 open-retrieval graph-text control.

V3.2 removes the V3.1 oracle source lookup.  The only source evidence accepted
by the reward and intervention validator is raw source text retrieved through
``retrieve_source`` and explicitly opened through ``read_source(span_id)``.
Policy-added edges may change the episode KG and later retrieval, but they are
never direct source evidence.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from cograph_r1.agent.agent import LLMAgent
from cograph_r1.env.actions import Action, ActionType
from cograph_r1.env.kg import KnowledgeGraph
from cograph_r1.env.v32_candidate_proposer import load_candidate_bank
from cograph_r1.env.v32_open_env import V32OpenRetrievalEnv
from cograph_r1.eval.v4_eval_schema import (
    EVIDENCE_LEDGER_SEMANTICS,
    EVIDENCE_LEDGER_SUPPORT_SEMANTICS,
    EVIDENCE_LEDGER_SUPPORT_VERIFIER,
    NO_LEDGER_CONTEXT_SEMANTICS,
    NO_LEDGER_CONTEXT_SUPPORT_SEMANTICS,
    NO_LEDGER_CONTEXT_SUPPORT_VERIFIER,
    build_v4_eval_row,
)
from cograph_r1.eval.v32_source_verifier import norm, source_supports_answer, source_supports_edge, whole_phrase_contains
from cograph_r1.retrieval.v32_open import InMemoryOpenRetriever, SourceSpan
from cograph_r1.reward.compute import compute_f1

_TRACE_ROLLOUT_COUNTERS: dict[tuple[str, str, str, str, str], int] = {}

try:  # pragma: no cover - exercised on the H800 verl environment.
    from verl.experimental.agent_loop.agent_loop import (
        AgentLoopBase,
        AgentLoopMetrics,
        AgentLoopOutput,
        register,
    )
except Exception:  # pragma: no cover - keeps local unit tests importable without verl.
    class AgentLoopBase:  # type: ignore[no-redef]
        def __init__(self, trainer_config, server_manager, tokenizer, processor, dataset_cls, data_config, **kwargs):
            self.config = trainer_config
            self.server_manager = server_manager
            self.tokenizer = tokenizer
            self.processor = processor
            self.dataset_cls = dataset_cls
            self.data_config = data_config
            rollout = getattr(trainer_config, "actor_rollout_ref", None)
            rollout = getattr(rollout, "rollout", None)
            self.rollout_config = rollout or {}
            self.prompt_length = _cfg_get(self.rollout_config, "prompt_length", 4096)
            self.response_length = _cfg_get(self.rollout_config, "response_length", 2048)

        async def apply_chat_template(self, messages, **kwargs):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return self.tokenizer.encode(text, add_special_tokens=False)

    class AgentLoopOutput:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class AgentLoopMetrics:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def register(agent_name: str):  # type: ignore[no-redef]
        def deco(cls):
            return cls

        return deco


V32_SYSTEM_PROMPT = """You are a source-grounded graph-text agent.

At each step, output exactly ONE JSON action wrapped in <|action|> and <|/action|>.
Do not write prose outside the action tags.

ACTION SPACE:
- {"type": "retrieve_source", "query": "<text>", "k": 5}
  Search the public source corpus. Retrieved candidates are not evidence yet.
- {"type": "read_source", "span_id": "<span_id>"}
  Open one previously retrieved raw source span. This is the only way to create
  source evidence. Never use read_source(entity); V3.2 rejects entity lookup.
- {"type": "retrieve_node", "entity": "<name>"}
  Query the current episode KG, including any source-grounded edges you added.
- {"type": "retrieve_edge", "relation": "<relation>"}
- {"type": "expand_subgraph", "node_set": ["<entity>", "..."]}
- {"type": "commit_edge", "candidate_id": "<edge_candidate_id>"}
  Commit a verifier-generated source-supported edge candidate into the episode KG.
  Added edges affect the episode KG, but they are not raw source evidence.
- {"type": "intervene_edge", "mode": "add", "subject": "<s>", "relation": "<r>", "object": "<o>", "citations": ["<span_id>"]}
  Legacy free-form edge writer. In FE-4 candidate-gated mode, use commit_edge instead.
- {"type": "answer", "text": "<short answer>", "citations": ["<span_id>", "..."]}
  Terminate with at most 5 raw source citations. Added edges alone are invalid evidence.

RULES:
1. If there are no RETRIEVED SOURCE CANDIDATES, your next action must be retrieve_source.
2. Use read_source(span_id), not read_source(entity).
3. If a read source produces EDGE CANDIDATES, commit exactly one task-relevant candidate with commit_edge(candidate_id), then retrieve the episode KG so the new edge can guide the next hop.
4. When graph retrieval exposes a next-hop entity needed for the answer, call retrieve_source on that entity/title, then read_source on the returned span_id. Final evidence must still be raw source.
5. Final answers must cite raw source spans you actually read.
6. Do not keep adding or retrieving graph edges after raw source evidence is enough to answer. Once you have read source evidence for the answer, answer.
7. Never guess a span_id. You may read only span_ids that appeared in RETRIEVED SOURCE CANDIDATES.
8. Do not repeat retrieve_source with the same query while unread source candidates are available; read a listed span_id first.

VALID ACTION EXAMPLES:
<|action|>{"type":"retrieve_source","query":"Blood Street director","k":5}<|/action|>
<|action|>{"type":"read_source","span_id":"2wiki:s123"}<|/action|>
<|action|>{"type":"commit_edge","candidate_id":"edgecand:2:1"}<|/action|>
<|action|>{"type":"retrieve_node","entity":"Leo Fong"}<|/action|>
<|action|>{"type":"answer","text":"Chinese","citations":["2wiki:s456"]}<|/action|>

INVALID IN V3.2:
<|action|>{"type":"read_source","span_id":"Blood Street"}<|/action|>
<|action|>{"type":"read_source","entity":"Blood Street"}<|/action|>
<|action|>{"type":"think","content":"reasoning text"}<|/action|>
"""

V32_NO_INTERVENTION_SYSTEM_PROMPT = """You are a source-grounded graph-text QA agent.

At each step, output exactly ONE JSON action wrapped in <|action|> and <|/action|>.
Do not write prose outside the action tags.

ACTION SPACE:
- {"type": "retrieve_source", "query": "<text>", "k": 5}
  Search the public source corpus. Retrieved candidates are not evidence yet.
- {"type": "read_source", "span_id": "<span_id>"}
  Open one previously retrieved raw source span. This is the only way to create
  source evidence. Never use read_source(entity); V3.2 rejects entity lookup.
- {"type": "retrieve_node", "entity": "<name>"}
  Query the current episode KG.
- {"type": "retrieve_edge", "relation": "<relation>"}
- {"type": "expand_subgraph", "node_set": ["<entity>", "..."]}
- {"type": "answer", "text": "<short answer>", "citations": ["<span_id>", "..."]}
  Terminate with at most 5 raw source citations.

RULES:
1. If there are no RETRIEVED SOURCE CANDIDATES, your next action must be retrieve_source.
2. Use read_source(span_id), not read_source(entity).
3. Retrieved source candidates are not evidence until you read them.
4. Existing graph retrieval may suggest next-hop entities, but final evidence must still be raw source.
5. Final answers must cite raw source spans you actually read.
6. Once you have read source evidence for the answer, answer; do not loop on retrieval.
7. Never guess a span_id. You may read only span_ids that appeared in RETRIEVED SOURCE CANDIDATES.
8. Do not repeat retrieve_source with the same query while unread source candidates are available; read a listed span_id first.

VALID ACTION EXAMPLES:
<|action|>{"type":"retrieve_source","query":"Blood Street director","k":5}<|/action|>
<|action|>{"type":"read_source","span_id":"2wiki:s123"}<|/action|>
<|action|>{"type":"retrieve_node","entity":"Blood Street"}<|/action|>
<|action|>{"type":"answer","text":"Chinese","citations":["2wiki:s456"]}<|/action|>

INVALID IN V3.2:
<|action|>{"type":"read_source","span_id":"Blood Street"}<|/action|>
<|action|>{"type":"read_source","entity":"Blood Street"}<|/action|>
<|action|>{"type":"think","content":"reasoning text"}<|/action|>
"""

V32_SEARCH_R1_TEXT_ONLY_SYSTEM_PROMPT = """You are a Search-R1-style text-search QA agent for controlled E1-C evaluation.

At each step, output exactly ONE JSON action wrapped in <|action|> and <|/action|>.
Do not write prose outside the action tags.

ACTION SPACE:
- {"type": "retrieve_source", "query": "<text>", "k": 5}
  Search the frozen public source corpus. This is the only retrieval tool.
- {"type": "read_source", "span_id": "<span_id>"}
  Open one previously retrieved source span. This is used for source-accounting
  diagnostics under the shared V4 scorer.
- {"type": "answer", "text": "<short answer>", "citations": ["<span_id>", "..."]}
  Terminate with a short answer. Citations should be read raw source span_ids
  when available.

CONTROLLED BASELINE SCOPE:
- No graph retrieval tools are available.
- No graph writing tools are available.

RULES:
1. Start with retrieve_source using question keywords.
2. Use only retrieved text context to decide the answer.
3. If source candidates are available, read one useful span before answering when possible.
4. Do not use graph state, graph edits, hidden support labels, or gold answers.
5. Answer once enough text evidence is available; do not loop on retrieval.

VALID ACTION EXAMPLES:
<|action|>{"type":"retrieve_source","query":"Blood Street director","k":5}<|/action|>
<|action|>{"type":"read_source","span_id":"2wiki:s123"}<|/action|>
<|action|>{"type":"answer","text":"Leo Fong","citations":["2wiki:s123"]}<|/action|>
"""

V32_SAME_STACK_TEXT_ONLY_SYSTEM_PROMPT = """You are a text-only graph-ablation QA agent.

At each step, output exactly ONE JSON action wrapped in <|action|> and <|/action|>.
Do not write prose outside the action tags.

ACTION SPACE:
- {"type": "retrieve_source", "query": "<text>", "k": 5}
  Search the same frozen public source corpus used by GraphWrite-RL.
- {"type": "read_source", "span_id": "<span_id>"}
  Open one previously retrieved raw source span. Retrieved snippets are not
  terminal evidence until opened with read_source.
- {"type": "answer", "text": "<short answer>", "citations": ["<span_id>", "..."]}
  Terminate with at most 5 raw source citations.

CONTROL SCOPE:
- Graph retrieval and graph writing are both unavailable.
- The source retriever, Evidence Ledger, source-admissible reward, hard terminal
  gate, backbone, training split, and optimization recipe remain unchanged.

RULES:
1. Start with retrieve_source using question keywords.
2. Read a useful returned span before citing it.
3. Multi-turn retrieval is allowed: refine the query when the first read does
   not resolve the question.
4. Final answers must cite raw source spans read before the answer.
5. Never guess a span_id or cite a retrieved-but-unread span.
6. Answer once the required source evidence has been read.

VALID ACTION EXAMPLES:
<|action|>{"type":"retrieve_source","query":"Blood Street director","k":5}<|/action|>
<|action|>{"type":"read_source","span_id":"2wiki:s123"}<|/action|>
<|action|>{"type":"retrieve_source","query":"Leo Fong nationality","k":5}<|/action|>
<|action|>{"type":"answer","text":"Chinese","citations":["2wiki:s456"]}<|/action|>
"""

V32_NO_LEDGER_SYSTEM_PROMPT = """You are a graph-text QA agent in a no-ledger ablation.

At each step, output exactly ONE JSON action wrapped in <|action|> and <|/action|>.
Do not write prose outside the action tags.

This ablation intentionally removes the source-admissibility boundary. You may
use retrieved snippets, opened sources, graph retrieval results, or episode graph
edits as context for the final answer. Citations are optional diagnostics, not
an evidence requirement.

ACTION SPACE:
- {"type": "retrieve_source", "query": "<text>", "k": 5}
- {"type": "read_source", "span_id": "<span_id>"}
- {"type": "retrieve_node", "entity": "<name>"}
- {"type": "retrieve_edge", "relation": "<relation>"}
- {"type": "expand_subgraph", "node_set": ["<entity>", "..."]}
- {"type": "intervene_edge", "mode": "add", "subject": "<s>", "relation": "<r>", "object": "<o>", "citations": ["<span_id>"]}
  In this ablation, free-form generated graph edits are allowed as episode state.
- {"type": "answer", "text": "<short answer>", "citations": ["<span_id-or-edge-id>", "..."]}

RULES:
1. Start with retrieve_source unless useful graph context is already available.
2. You may answer from any context in the trajectory; explicit read-before-cite
   source admission is not enforced in this ablation.
3. If you add an episode edge, you may retrieve the graph and use that generated
   state to guide or justify the answer.
4. Terminate when you have enough context to answer; do not loop on retrieval.

VALID ACTION EXAMPLES:
<|action|>{"type":"retrieve_source","query":"Blood Street director","k":5}<|/action|>
<|action|>{"type":"intervene_edge","mode":"add","subject":"Blood Street","relation":"director","object":"Leo Fong","citations":[]}<|/action|>
<|action|>{"type":"answer","text":"Leo Fong","citations":["edge:Blood Street:director:Leo Fong"]}<|/action|>
"""


def v32_system_prompt(
    *,
    allow_intervention: bool,
    disable_ledger_admissibility: bool = False,
    text_only_search: bool = False,
    same_stack_text_only: bool = False,
) -> str:
    """Return the action-space prompt for the current ablation.

    FE-2 ``no_intervene`` is an action-space ablation, not merely a zero graph
    reward condition.  The model must not be shown graph-edit tools in that
    setting, otherwise rejected graph-write attempts pollute the control.
    """

    if same_stack_text_only:
        return V32_SAME_STACK_TEXT_ONLY_SYSTEM_PROMPT
    if text_only_search:
        return V32_SEARCH_R1_TEXT_ONLY_SYSTEM_PROMPT
    if disable_ledger_admissibility:
        return V32_NO_LEDGER_SYSTEM_PROMPT
    return V32_SYSTEM_PROMPT if allow_intervention else V32_NO_INTERVENTION_SYSTEM_PROMPT


def _cfg_get(obj: Any, dotted: str, default: Any = None) -> Any:
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default)
        else:
            cur = getattr(cur, part, default)
    return default if cur is None else cur


def _cfg_bool(obj: Any, dotted: str, default: bool = False) -> bool:
    value = _cfg_get(obj, dotted, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off", ""}:
            return False
    return bool(default)


def _unwrap(value: Any) -> Any:
    if hasattr(value, "item") and not isinstance(value, (str, bytes, dict, list, tuple)):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _optional_int(value: Any) -> int | None:
    value = _unwrap(value)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _trace_phase_from_kwargs(sample_kwargs: dict[str, Any]) -> str | None:
    for key in ("phase", "trace_phase", "data_phase", "split_phase"):
        value = _unwrap(sample_kwargs.get(key))
        if value:
            normalized = str(value).strip().lower()
            if normalized in {"train", "training", "rollout"}:
                return "train"
            if normalized in {"val", "valid", "validation", "eval", "test"}:
                return "validation"
            return normalized
    for key in ("is_validation", "validate", "validation", "is_eval"):
        value = _unwrap(sample_kwargs.get(key))
        if isinstance(value, bool):
            return "validation" if value else "train"
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return "validation" if value.strip().lower() == "true" else "train"
    return None


def _trace_global_step_from_kwargs(sample_kwargs: dict[str, Any]) -> int | None:
    for key in ("global_step", "global_steps", "trainer_global_step", "step"):
        step = _optional_int(sample_kwargs.get(key))
        if step is not None:
            return step
    return None


def _trace_counter_key(row: dict[str, Any], sample_kwargs: dict[str, Any], run_id: str) -> tuple[str, str, str, str, str]:
    return (
        str(run_id),
        str(row.get("dataset", "")),
        str(row.get("question_id", row.get("qid", ""))),
        str(_optional_int(row.get("row_index"))),
        str(_unwrap(sample_kwargs.get("uid", ""))),
    )


def _resolve_trace_indices(
    row: dict[str, Any],
    sample_kwargs: dict[str, Any],
    *,
    counters: dict[tuple[str, str, str, str, str], int],
    run_id: str,
) -> tuple[int | None, int | None]:
    sample_index = _optional_int(sample_kwargs.get("sample_index"))
    if sample_index is None:
        sample_index = _optional_int(row.get("row_index"))

    rollout_index = _optional_int(sample_kwargs.get("rollout_index"))
    if rollout_index is None:
        key = _trace_counter_key(row, sample_kwargs, run_id)
        rollout_index = int(counters.get(key, 0))
        counters[key] = rollout_index + 1
    return sample_index, rollout_index


def _coerce_v32_row(kwargs: dict[str, Any]) -> dict[str, Any]:
    payload = kwargs.get("v32_row")
    if payload is None:
        payload = kwargs.get("row")
    if payload is not None:
        payload = _unwrap(payload)
        if isinstance(payload, str):
            return json.loads(payload)
        if isinstance(payload, dict):
            return dict(payload)
        raise TypeError(f"unsupported v32_row payload type: {type(payload).__name__}")

    required = {"question_id", "question", "answer", "dataset"}
    if required <= set(kwargs):
        out = {k: _unwrap(kwargs[k]) for k in required}
        for key in ("initial_edges", "support_span_ids"):
            if key in kwargs:
                out[key] = _unwrap(kwargs[key])
        return out
    missing = sorted(required - set(kwargs))
    raise KeyError(
        "V3.2 agent loop needs a v32_row payload or explicit row columns; "
        f"missing {missing}"
    )


def _encode_text(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _decode_tokens(tokenizer, token_ids: list[int]) -> str:
    if not token_ids:
        return ""
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def load_source_spans(data_dir: Path, dataset: str) -> list[SourceSpan]:
    candidates = [
        data_dir / dataset / "source_spans.jsonl",
        data_dir / "source_spans.jsonl",
    ]
    for path in candidates:
        if path.exists():
            spans: list[SourceSpan] = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    spans.append(
                        SourceSpan(
                            span_id=str(row["span_id"]),
                            dataset=str(row.get("dataset") or dataset),
                            title=str(row.get("title", "")),
                            text=str(row.get("text") or row.get("passage") or ""),
                        )
                    )
            return spans
    raise FileNotFoundError(
        f"V3.2 source corpus not found for dataset={dataset!r}; tried "
        + ", ".join(str(p) for p in candidates)
    )


def _load_json_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def format_v32_state_for_prompt(state: dict[str, Any], max_history: int = 8, max_sources: int = 8) -> str:
    try:
        source_k = max(1, int(state.get("source_k") or 5))
    except (TypeError, ValueError):
        source_k = 5
    parts = [
        f"QUESTION: {state['query']}",
        f"STEP: {state.get('step', 0)}/{state.get('t_max', '?')}",
    ]
    kg_context = state.get("kg_context") or {}
    edges = kg_context.get("edges") if isinstance(kg_context, dict) else kg_context
    if edges:
        parts += ["", "CURRENT EPISODE KG EDGES:"]
        for s, r, o in list(edges)[:20]:
            parts.append(f"  ({s}, {r}, {o})")

    candidates = state.get("source_candidates") or []
    if candidates:
        parts += ["", "RETRIEVED SOURCE CANDIDATES (read by span_id before citing):"]
        for hit in candidates[-max_sources:]:
            hint = _source_candidate_hint_text(hit)
            parts.append(
                f"  [{hit.get('span_id')}] title={hit.get('title')} rank={hit.get('rank')} "
                f"{hint}snippet={hit.get('snippet')}"
            )
    else:
        parts += [
            "",
            "NO SOURCE CANDIDATES HAVE BEEN RETRIEVED YET.",
            "You must start by retrieving source text, for example:",
            f'<|action|>{{"type":"retrieve_source","query":"<question keywords>","k":{source_k}}}<|/action|>',
        ]

    ledger = state.get("evidence_ledger") or {}
    entries = ledger.get("entries") or []
    if entries:
        parts += ["", "RAW SOURCE LEDGER (valid citations):"]
        for entry in entries[-max_sources:]:
            text = str(entry.get("text", ""))
            parts.append(f"  [{entry.get('span_id')}] title={entry.get('title')} text={text[:700]}")

    edge_candidates = state.get("edge_candidates") or []
    if edge_candidates:
        parts += ["", "EDGE CANDIDATES (commit by candidate_id; do not free-form rewrite):"]
        for cand in edge_candidates[-max_sources:]:
            parts.append(
                f"  [{cand.get('candidate_id')}] "
                f"({cand.get('subject')}, {cand.get('relation')}, {cand.get('object')}) "
                f"citations={cand.get('citations')}"
            )

    history = state.get("history") or []
    if history:
        parts += ["", "TRAJECTORY SO FAR:"]
        for item in history[-max_history:]:
            action = json.dumps(item.get("action", {}), ensure_ascii=False, sort_keys=True)
            obs = compact_v32_obs_text(item.get("observation", {}))
            parts.append(f"  <|action|>{action}<|/action|> -> {obs}")

    parts += ["", "Next action:"]
    return "\n".join(parts)


def compact_v32_obs_text(obs: dict[str, Any]) -> str:
    if not obs:
        return "(no observation)"
    if "error" in obs:
        return f"error={obs.get('error')}"
    if "results" in obs:
        results = obs.get("results") or []
        n = len(results)
        sample = []
        for item in results[:5]:
            if isinstance(item, dict):
                hint = _source_candidate_hint_text(item).strip()
                sample.append(
                    {
                        "rank": item.get("rank"),
                        "span_id": item.get("span_id"),
                        "title": item.get("title"),
                        **({"candidate_hint": hint} if hint else {}),
                        "snippet": str(item.get("snippet", ""))[:100],
                    }
                )
            else:
                sample.append({"edge": list(item) if isinstance(item, (list, tuple)) else item})
        suffix = f" ... +{n - 5} more" if n > 5 else ""
        return f"results({n})={sample}{suffix}"
    if "source" in obs:
        source = obs.get("source")
        if not source:
            return "source=None"
        text = str(source.get("text", ""))
        return f"source=[{source.get('span_id')}] title={source.get('title')} text={text[:420]}"
    if "edge" in obs:
        return f"edge={obs.get('edge')} added={obs.get('added')} valid_citations={obs.get('valid_citations')}"
    if obs.get("terminated"):
        return f"terminated valid_citations={obs.get('valid_citations')}"
    return json.dumps(obs, ensure_ascii=False, sort_keys=True)[:700]


def _source_candidate_hint_text(hit: dict[str, Any]) -> str:
    count = int(hit.get("edge_candidate_hint_count") or 0)
    if count <= 0:
        return ""
    relations = hit.get("edge_candidate_hint_relations") or []
    if isinstance(relations, list) and relations:
        rel_text = ",".join(str(rel) for rel in relations[:4])
    else:
        rel_text = "unknown"
    return f"candidate_hint={count}:{rel_text} "


def format_v32_observation_turn(state: dict[str, Any], observation: dict[str, Any]) -> str:
    """Append a real chat turn after each tool call.

    Qwen chat models expect the next generation to start after an assistant
    header.  Appending a bare observation string after ``<|im_end|>`` corrupts
    the chat state and can make the model emit stray role headers instead of
    the next JSON action.
    """
    step = int(state.get("step", 0) or 0)
    try:
        t_max = int(state.get("t_max", 0) or 0)
    except (TypeError, ValueError):
        t_max = 0
    remaining = max(0, t_max - step) if t_max > 0 else None
    intervention_disabled = _intervention_disabled_for_state(state)
    finalization_guidance = ""
    if remaining is not None and remaining <= 2:
        if intervention_disabled:
            finalization_guidance = (
                " LAST TURNS: if any RAW SOURCE LEDGER entry can support the final answer, "
                "your next action should be answer with those citations. Do not repeat retrieval "
                "unless you have no raw source for an answer."
            )
        else:
            finalization_guidance = (
                " LAST TURNS: if any RAW SOURCE LEDGER entry can support the final answer, "
                "your next action should be answer with those citations. Do not add more edges, "
                "retrieve graph, or repeat retrieval unless you have no raw source for an answer."
            )
    action_guidance = _next_action_guidance_from_state(state, observation)
    return (
        "\n<|im_start|>user\n"
        f"<|observation|>{compact_v32_obs_text(observation)}<|/observation|>\n"
        f"QUESTION: {state['query']}\n"
        f"STEP: {state.get('step', 0)}/{state.get('t_max', '?')}\n"
        "Choose exactly one next JSON action. "
        f"{action_guidance}"
        f"{finalization_guidance}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _next_action_guidance_from_state(state: dict[str, Any], observation: dict[str, Any]) -> str:
    if _intervention_disabled_for_state(state):
        return _next_action_guidance_no_intervention(state, observation)

    history = state.get("history") or []
    post_intervention = _post_intervention_status(history)
    edge_selectivity = _edge_selectivity_guidance()
    error = str(observation.get("error") or "")
    if error.startswith("intervention_"):
        return (
            "Your last intervene_edge was rejected by the source-admissibility guard and was not added "
            "to the episode KG. Do not retry the same edge or navigate through it. If the raw source "
            "does not explicitly support a concrete bridge edge, retrieve/read more source; if the "
            "ledger already supports the answer, answer now. "
            f"{edge_selectivity}"
        )
    if error.startswith("commit_edge_") or error.startswith("freeform_intervention_"):
        return (
            "Your last edge action was rejected and was not added to the episode KG. "
            "Do not retry a guessed edge. If no listed EDGE CANDIDATE is available, "
            "retrieve/read more raw source or answer from the ledger. "
            f"{edge_selectivity}"
        )
    edge_candidates = state.get("edge_candidates") or []
    if edge_candidates and not post_intervention["has_added_intervention"]:
        first = edge_candidates[0]
        return (
            "A verifier-generated EDGE CANDIDATE is available. If it is task-relevant, "
            f"your next action should be commit_edge(candidate_id={first.get('candidate_id')!r}). "
            "Do not free-form write intervene_edge; use the listed candidate_id exactly. "
            "If the candidate is not needed for the question and the ledger supports the answer, answer instead. "
        )
    if post_intervention["read_source_after_graph"]:
        return (
            "You have already committed a bridge edge, consumed it through graph retrieval, "
            "and read post-intervention raw source. Your next action should be answer "
            "with citations from the raw source ledger. Do not add another edge, retrieve "
            "more graph context, or repeat source retrieval. "
        )
    if post_intervention["source_results_after_graph"]:
        return (
            "You have already consumed a committed bridge edge through graph retrieval and "
            "retrieved next-hop source candidates. Your next action should be "
            "read_source(span_id) for one returned candidate. Do not add another edge. "
        )
    if post_intervention["graph_consumed_after_intervention"]:
        return (
            "You have already committed and consumed a bridge edge in the episode KG. Do not "
            "add another edge. Your next action should be retrieve_source on the exposed "
            "next-hop entity plus the answer property, then read a returned span_id. "
        )
    if post_intervention["has_added_intervention"]:
        edge = post_intervention.get("last_edge") or {}
        subject = edge.get("subject") or "<subject>"
        obj = edge.get("object") or "<object>"
        return (
            "You have already committed a bridge edge. Do not add another edge. Your next "
            f"action should query the episode KG with retrieve_node on {subject!r} or "
            f"{obj!r} so the added edge can guide the next hop. "
        )

    results = observation.get("results") or []
    graph_results = bool(results) and any(isinstance(item, (list, tuple)) and len(item) >= 3 for item in results)
    source_results = bool(results) and any(isinstance(item, dict) and item.get("span_id") for item in results)
    if graph_results:
        return (
            "Graph results are not source spans. Do not call read_source on an entity name or guessed doc id. "
            "If a graph edge exposes a next-hop entity needed for the question, call retrieve_source on that "
            "entity plus the needed answer property, then read one returned span_id. "
        )
    if source_results:
        hinted = [
            item
            for item in results
            if isinstance(item, dict) and int(item.get("edge_candidate_hint_count") or 0) > 0
        ]
        if hinted:
            span_ids = ", ".join(str(item.get("span_id")) for item in hinted[:3])
            return (
                "Source candidates are available, and some carry frozen proposer candidate hints. "
                f"Prefer read_source(span_id) on one hinted span first ({span_ids}) so any bridge "
                "candidate can be exposed through the Evidence Ledger. Candidate hints are not evidence; "
                "you still must read the span before commit_edge or answer. Do not repeat retrieve_source "
                "before reading a hinted span. "
                f"{edge_selectivity}"
            )
        return (
            "Source candidates are available. Your next action should usually be read_source(span_id) using one "
            "of the listed candidate span_ids; do not repeat retrieve_source before reading at least one candidate. "
            f"{edge_selectivity}"
        )
    if _has_raw_source_ledger_entries(state):
        return (
            "You have already read raw source into the Evidence Ledger. If the ledger supports the final answer, "
            "answer with ledger citations now. If it only names a next-hop entity but does not explicitly state "
            "the bridge relation, use retrieve_source on that entity plus the needed property; do not write an "
            f"edge just to navigate. {edge_selectivity}"
        )
    if state.get("source_candidates"):
        return (
            "Previously retrieved source candidates are available. Your next action should usually be "
            "read_source(span_id) using one of those candidate span_ids; do not repeat retrieve_source "
            "before reading at least one candidate. "
            f"{edge_selectivity}"
        )
    return (
        "If no source candidates are available, retrieve_source with question keywords. "
        "If a read source creates an EDGE CANDIDATE, use commit_edge(candidate_id) before graph retrieval. "
        f"{edge_selectivity}"
    )


def _intervention_disabled_for_state(state: dict[str, Any]) -> bool:
    constraints = state.get("action_constraints") or {}
    if not isinstance(constraints, dict):
        return False
    return constraints.get("intervene_edge_blocked_until") == "disabled" or (
        constraints.get("intervene_edge_available") is False
        and constraints.get("commit_edge_available") is False
        and constraints.get("freeform_intervention_available") is False
    )


def _next_action_guidance_no_intervention(state: dict[str, Any], observation: dict[str, Any]) -> str:
    results = observation.get("results") or []
    graph_results = bool(results) and any(isinstance(item, (list, tuple)) and len(item) >= 3 for item in results)
    source_results = bool(results) and any(isinstance(item, dict) and item.get("span_id") for item in results)
    if graph_results:
        return (
            "Graph results are not source spans. If a graph edge exposes a next-hop entity needed "
            "for the question, call retrieve_source on that entity plus the needed answer property, "
            "then read one returned span_id. "
        )
    if source_results:
        return (
            "Source candidates are available. Your next action should usually be read_source(span_id) "
            "using one of the listed candidate span_ids; do not repeat retrieve_source before reading "
            "at least one candidate. "
        )
    if _has_raw_source_ledger_entries(state):
        return (
            "You have already read raw source into the Evidence Ledger. If the ledger supports the "
            "final answer, answer with ledger citations now. If it only names a next-hop entity, "
            "use retrieve_source on that entity plus the needed property. "
        )
    if state.get("source_candidates"):
        return (
            "Previously retrieved source candidates are available. Your next action should usually "
            "be read_source(span_id) using one of those candidate span_ids; do not repeat "
            "retrieve_source before reading at least one candidate. "
        )
    return "If no source candidates are available, retrieve_source with question keywords. "


def _has_raw_source_ledger_entries(state: dict[str, Any]) -> bool:
    ledger = state.get("evidence_ledger") or {}
    entries = ledger.get("entries") if isinstance(ledger, dict) else None
    return bool(entries)


def _edge_selectivity_guidance() -> str:
    return (
        "Prefer commit_edge(candidate_id) over free-form intervene_edge. Only commit listed EDGE "
        "CANDIDATES created from RAW SOURCE LEDGER text. The subject and object must be concrete "
        "entities from the source text, never a span/doc id and never an answer-type or relation "
        "phrase such as 'place of birth', 'place of death', 'director', 'composer', 'wife', "
        "'husband', 'father', 'mother', or 'country'. If there is no listed candidate, do not "
        "invent an edge; retrieve/read more source or answer from the ledger instead. "
    )


def _post_intervention_status(history: list[dict[str, Any]]) -> dict[str, Any]:
    last_added_idx: int | None = None
    last_edge: dict[str, Any] = {}
    for idx, item in enumerate(history):
        action = item.get("action") or {}
        obs = item.get("observation") or {}
        if action.get("type") in {ActionType.INTERVENE_EDGE.value, ActionType.COMMIT_EDGE.value} and obs.get("added"):
            last_added_idx = idx
            edge = obs.get("edge") or []
            if len(edge) >= 3:
                last_edge = {"subject": edge[0], "relation": edge[1], "object": edge[2]}
            else:
                last_edge = {
                    "subject": action.get("subject") or (action.get("args") or {}).get("subject"),
                    "relation": action.get("relation") or (action.get("args") or {}).get("relation"),
                    "object": action.get("object") or (action.get("args") or {}).get("object"),
                }
    if last_added_idx is None:
        return {
            "has_added_intervention": False,
            "last_edge": {},
            "graph_consumed_after_intervention": False,
            "source_results_after_graph": False,
            "read_source_after_graph": False,
        }

    graph_idx: int | None = None
    source_results_after_graph = False
    read_source_after_graph = False
    for idx, item in enumerate(history[last_added_idx + 1 :], start=last_added_idx + 1):
        action = item.get("action") or {}
        obs = item.get("observation") or {}
        action_type = action.get("type")
        if action_type in {
            ActionType.RETRIEVE_NODE.value,
            ActionType.RETRIEVE_EDGE.value,
            ActionType.EXPAND_SUBGRAPH.value,
        } and obs.get("results"):
            graph_idx = idx
        if graph_idx is not None and idx > graph_idx:
            if action_type == ActionType.RETRIEVE_SOURCE.value and obs.get("results"):
                source_results_after_graph = True
            if action_type == ActionType.READ_SOURCE.value and obs.get("validated") and obs.get("source"):
                read_source_after_graph = True

    return {
        "has_added_intervention": True,
        "last_edge": last_edge,
        "graph_consumed_after_intervention": graph_idx is not None,
        "source_results_after_graph": source_results_after_graph,
        "read_source_after_graph": read_source_after_graph,
    }


@register("cograph_v32")
class CoGraphV32AgentLoop(AgentLoopBase):
    """Multi-turn V3.2 agent loop for open-retrieval repair smoke training."""

    def __init__(self, trainer_config, server_manager, tokenizer, processor, dataset_cls, data_config, **kwargs):
        super().__init__(trainer_config, server_manager, tokenizer, processor, dataset_cls, data_config, **kwargs)
        cfg = getattr(self, "config", trainer_config)
        data_cfg = getattr(self, "data_config", data_config)
        self.step_max_tokens = int(_cfg_get(cfg, "cograph_v32.step_max_tokens", 160))
        self.t_max = int(_cfg_get(cfg, "cograph_v32.t_max", 12))
        self.source_k = int(_cfg_get(cfg, "cograph_v32.source_k", 5))
        self.graph_k = int(_cfg_get(cfg, "cograph_v32.graph_k", 10))
        self.q_src_epsilon = float(_cfg_get(cfg, "cograph_v32.q_src_epsilon", 0.05))
        self.lambda_b_graph = float(_cfg_get(cfg, "cograph_v32.lambda_b_graph", 0.30))
        self.graph_potential_gamma = float(_cfg_get(cfg, "cograph_v32.graph_potential_gamma", 1.0))
        if not (0.0 < self.graph_potential_gamma <= 1.0):
            raise ValueError("cograph_v32.graph_potential_gamma must be in (0, 1].")
        self.alpha_cost = float(_cfg_get(cfg, "cograph_v32.alpha_cost", 0.05))
        self.beta_violation = float(_cfg_get(cfg, "cograph_v32.beta_violation", 0.20))
        self.reward_stage = str(_cfg_get(cfg, "cograph_v32.reward_stage", "source_admissible_qa"))
        self.hard_gate_terminal_reward = _cfg_bool(
            cfg,
            "cograph_v32.hard_gate_terminal_reward",
            False,
        ) or _normalize_ablation_key(self.reward_stage) in {
            "hard_gated_source_admissible_qa",
            "hard_gated_qa",
            "stage_b_graph_text_control",
            "stage_b",
            "stage_c_hard_gated_qa",
            "stage_c",
        }
        self.require_closed_chain_graph_reward = _cfg_bool(
            cfg,
            "cograph_v32.require_closed_chain_graph_reward",
            False,
        ) or _normalize_ablation_key(self.reward_stage) in {
            "stage_b_graph_text_control",
            "stage_b",
        }
        self.require_source_supported_edges = bool(_cfg_get(cfg, "cograph_v32.require_source_supported_edges", True))
        self.candidate_commit_only = bool(_cfg_get(cfg, "cograph_v32.candidate_commit_only", True))
        self.method_name = str(_cfg_get(cfg, "cograph_v32.method", "v4_rl"))
        self.ablation = str(_cfg_get(cfg, "cograph_v32.ablation", "ours_full"))
        self.ablation_key = _normalize_ablation_key(self.ablation)
        (
            self.ablation_flags,
            ablation_disable_intervention,
            ablation_disable_b_graph,
        ) = _ablation_graph_controls(self.ablation)
        (
            self.graph_write_mode,
            self.candidate_exposure_mode,
        ) = _ablation_write_modes(self.ablation)
        self.search_r1_text_only = bool(
            self.ablation_flags
            & {
                "search_r1",
                "searchr1",
                "search_r1_controlled",
                "searchr1_controlled",
                "text_only_search",
                "text_search",
            }
        ) or _normalize_ablation_key(self.method_name) in {
            "search_r1",
            "searchr1",
            "search_r1_controlled",
            "searchr1_controlled",
        }
        self.same_stack_text_only = bool(
            self.ablation_flags
            & {
                "t0",
                "same_stack_text_only",
                "matched_text_only",
                "text_only_same_stack",
            }
        ) or _normalize_ablation_key(self.method_name) in {
            "same_stack_text_only",
            "matched_text_only",
        }
        self.disable_ledger_admissibility = bool(self.ablation_flags & {"d2", "no_ledger", "noledger"})
        self.reward_f1_only = bool(self.ablation_flags & {"d1", "f1_only", "f1only"}) or self.search_r1_text_only
        self.disable_intervention = (
            ablation_disable_intervention
            or self.search_r1_text_only
            or self.same_stack_text_only
        )
        self.disable_b_graph = (
            ablation_disable_b_graph
            or self.search_r1_text_only
            or self.same_stack_text_only
        )
        if self.search_r1_text_only or self.same_stack_text_only:
            self.graph_k = 0
        self.eval_split = str(_cfg_get(cfg, "cograph_v32.eval_split", "train"))
        self.kg_setting = str(_cfg_get(cfg, "cograph_v32.kg_setting", "complete"))
        self.seed = _cfg_get(cfg, "cograph_v32.seed", None)
        self.checkpoint_name = str(_cfg_get(cfg, "cograph_v32.checkpoint", ""))
        self.retriever_config_hash = str(_cfg_get(cfg, "cograph_v32.retriever_config_hash", ""))
        self.text_retriever_config_hash = str(
            _cfg_get(cfg, "cograph_v32.text_retriever_config_hash", self.retriever_config_hash)
        )
        self.graph_retriever_config_hash = str(
            _cfg_get(cfg, "cograph_v32.graph_retriever_config_hash", "episode_kg_default")
        )
        self.prompt_formatter_hash = str(_cfg_get(cfg, "cograph_v32.prompt_formatter_hash", "v32_system_prompt_1"))
        self.scorer_version = str(
            _cfg_get(cfg, "cograph_v32.scorer_version", "cograph_v32_source_admissible_counter_f1_v2")
        )
        self.candidate_bank_path = str(_cfg_get(cfg, "cograph_v32.candidate_bank_path", "") or "")
        self.candidate_manifest_path = str(_cfg_get(cfg, "cograph_v32.candidate_manifest_path", "") or "")
        self.candidate_bank = None
        self.candidate_proposer_manifest = None
        if self.candidate_bank_path:
            self.candidate_bank = load_candidate_bank(Path(self.candidate_bank_path))
        if self.candidate_manifest_path:
            self.candidate_proposer_manifest = _load_json_file(Path(self.candidate_manifest_path))
        data_dir = (
            os.environ.get("COGRAPH_V32_DATA_DIR")
            or _cfg_get(cfg, "cograph_v32.data_dir", None)
            or _cfg_get(data_cfg, "data_dir", "data_v32_open_retrieval_graphrag_r1_labeled")
        )
        self.data_dir = Path(str(data_dir))
        rollout_config = getattr(self, "rollout_config", {})
        self.prompt_length = int(getattr(self, "prompt_length", _cfg_get(rollout_config, "prompt_length", 4096)))
        self.response_length = int(getattr(self, "response_length", _cfg_get(rollout_config, "response_length", 2048)))
        trace_dir = os.environ.get("COGRAPH_V32_TRACE_DIR")
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.trace_run_id = os.environ.get("COGRAPH_V32_RUN_ID", "")
        self.trace_fail_loud = os.environ.get("COGRAPH_V32_TRACE_FAIL_LOUD", "1") != "0"
        self._retrievers: dict[str, InMemoryOpenRetriever] = {}
        self._trace_rollout_counters = _TRACE_ROLLOUT_COUNTERS
        self.max_model_len = int(
            _cfg_get(
                getattr(self, "rollout_config", {}),
                "max_model_len",
                max(self.prompt_length + self.response_length, self.prompt_length),
            )
        )

    def retriever_for(self, dataset: str) -> InMemoryOpenRetriever:
        dataset = str(dataset)
        if dataset not in self._retrievers:
            self._retrievers[dataset] = InMemoryOpenRetriever(load_source_spans(self.data_dir, dataset))
        return self._retrievers[dataset]

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        started = time.perf_counter()
        row = _coerce_v32_row(kwargs)
        env = self._make_env(row)
        system_prompt = v32_system_prompt(
            allow_intervention=not self.disable_intervention,
            disable_ledger_admissibility=self.disable_ledger_admissibility,
            text_only_search=self.search_r1_text_only,
            same_stack_text_only=self.same_stack_text_only,
        )
        initial_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": format_v32_state_for_prompt(env.get_state())},
        ]
        prompt_ids = await self.apply_chat_template(initial_messages)
        context_ids = list(prompt_ids)
        response_ids: list[int] = []
        response_mask: list[int] = []
        response_token_roles: list[str] = []
        invalid_parse_count = 0
        context_compactions = 0
        raw_generations: list[str] = []

        for _ in range(self.t_max):
            if env.is_done():
                break
            step_sampling = dict(sampling_params)
            requested = int(step_sampling.get("max_tokens") or step_sampling.get("max_new_tokens") or self.step_max_tokens)
            step_sampling["max_tokens"] = max(1, min(requested, self.step_max_tokens))
            max_prompt_tokens = max(1, self.max_model_len - int(step_sampling["max_tokens"]) - 1)
            if len(context_ids) > max_prompt_tokens:
                context_compactions += 1
                compact_messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": format_v32_state_for_prompt(env.get_state(), max_history=4, max_sources=5),
                    },
                ]
                context_ids = list(await self.apply_chat_template(compact_messages))
            if len(context_ids) > max_prompt_tokens:
                context_compactions += 1
                compact_messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": format_v32_state_for_prompt(env.get_state(), max_history=2, max_sources=3),
                    },
                ]
                context_ids = list(await self.apply_chat_template(compact_messages))
            token_output = await self.server_manager.generate(
                request_id=str(uuid.uuid4()),
                prompt_ids=context_ids,
                sampling_params=step_sampling,
            )
            gen_ids = list(getattr(token_output, "token_ids", []) or [])
            generated = _decode_tokens(self.tokenizer, gen_ids)
            raw_generations.append(generated)
            action = LLMAgent._extract_action(generated)
            if action is None:
                invalid_parse_count += 1
                action = Action(type=ActionType.ANSWER, args={"text": "", "citations": []})

            response_ids.extend(gen_ids)
            response_mask.extend([1] * len(gen_ids))
            response_token_roles.extend(["assistant_action"] * len(gen_ids))
            context_ids.extend(gen_ids)

            observation = env.step(action)
            obs_text = format_v32_observation_turn(env.get_state(), observation)
            obs_ids = _encode_text(self.tokenizer, obs_text)
            response_ids.extend(obs_ids)
            response_mask.extend([0] * len(obs_ids))
            response_token_roles.extend(["environment_observation"] * len(obs_ids))
            context_ids.extend(obs_ids)

        reward_components = self._compute_reward(env.get_trajectory(), row=row)
        untrimmed_response_token_count = len(response_ids)
        untrimmed_action_token_count = sum(1 for value in response_mask if int(value) == 1)
        (
            response_ids_return,
            response_mask_return,
            response_token_roles_return,
            trailing_observation_tokens_trimmed,
        ) = _trim_trailing_observation_tokens(
            response_ids=response_ids,
            response_mask=response_mask,
            token_roles=response_token_roles,
        )
        truncated_by_response_length = len(response_ids_return) > self.response_length
        truncation_cut_role = None
        if truncated_by_response_length and self.response_length < len(response_token_roles_return):
            truncation_cut_role = response_token_roles_return[self.response_length]
        response_mask_out = response_mask_return[: self.response_length]
        response_token_roles_out = response_token_roles_return[: self.response_length]
        response_mask_summary = _response_mask_summary(response_mask_out, response_token_roles_out)
        response_mask_summary.update(
            {
                "untrimmed_response_token_count": int(untrimmed_response_token_count),
                "untrimmed_action_token_count": int(untrimmed_action_token_count),
                "trailing_observation_tokens_trimmed": int(trailing_observation_tokens_trimmed),
                "truncated_by_response_length": bool(truncated_by_response_length),
                "truncation_cut_role": truncation_cut_role,
                "terminal_token_role": response_token_roles_out[-1] if response_token_roles_out else None,
                "terminal_token_trainable": bool(response_mask_out[-1] == 1) if response_mask_out else False,
            }
        )
        reward_components = _apply_runtime_reward_caps(
            reward_components,
            context_compactions=context_compactions,
            truncated_by_response_length=truncated_by_response_length,
        )
        counts = self._action_counts(env.get_trajectory())
        graph_ablation_audit = env.get_ablation_audit()
        elapsed = time.perf_counter() - started
        traj = env.get_trajectory()
        final_answer = str(traj.final_answer or "")
        manifest_hash = ""
        if self.candidate_proposer_manifest:
            manifest_hash = str(
                self.candidate_proposer_manifest.get("manifest_hash")
                or self.candidate_proposer_manifest.get("bank_hash")
                or ""
            )
        extra_fields = {
            "qid": str(row.get("question_id", row.get("qid", ""))),
            "question_id": str(row.get("question_id", row.get("qid", ""))),
            "source_row_index": str(row.get("source_row_index", row.get("row_index", ""))),
            "dataset": str(row.get("dataset", "")),
            "question": str(row.get("question", "")),
            "gold_answer": str(row.get("answer", row.get("ground_truth", ""))),
            "pred_ans": final_answer,
            "pred_citations": traj.answer_citations(),
            "reward_components": reward_components,
            "six_dim_metrics": {
                **counts,
                "support_src": reward_components["support_src"],
                "B_graph": reward_components["B_graph"],
                "Violation": reward_components["Violation"],
                "Cost": reward_components["Cost"],
                "invalid_parse_count": float(invalid_parse_count),
                "context_compactions": float(context_compactions),
            },
            "trajectory": {
                "n_steps": env.get_trajectory().num_actions(),
                "terminated": bool(env.get_trajectory().terminated),
                "truncated": bool(env.get_trajectory().truncated),
                "final_answer_present": bool(env.get_trajectory().final_answer),
                "action_types": [step.action.type.value for step in env.get_trajectory().steps],
            },
            "raw_label_contract": (
                "v32_no_ledger_ablation_context_support_is_unsafe_not_source_admissible"
                if self.disable_ledger_admissibility
                else "v32_q_src_uses_only_read_raw_source_ledger;policy_added_edges_are_not_evidence"
            ),
            "verifier_mode": (
                "unsafe_no_ledger_context_support_ablation"
                if self.disable_ledger_admissibility
                else "deterministic_fail_closed_training_guard;must_pass_llm_audit_before_training"
            ),
            "candidate_bank_path": self.candidate_bank_path,
            "candidate_manifest_path": self.candidate_manifest_path,
            "candidate_manifest_hash": manifest_hash,
            "graph_ablation_audit": graph_ablation_audit,
            "raw_generation_preview": raw_generations[:2],
            "raw_generation_tail": raw_generations[-5:],
            "context_compactions": context_compactions,
            "response_mask_summary": response_mask_summary,
        }
        self._write_trace(row=row, sample_kwargs=kwargs, traj=env.get_trajectory(), extra_fields=extra_fields, elapsed_sec=elapsed)
        metrics = AgentLoopMetrics(
            generate_sequences=float(elapsed),
            tool_calls=float(max(0, env.get_trajectory().num_actions() - 1)),
            compute_score=0.0,
            num_preempted=-1,
        )
        return AgentLoopOutput(
            prompt_ids=list(prompt_ids),
            response_ids=response_ids_return[: self.response_length],
            response_mask=response_mask_out,
            response_logprobs=None,
            multi_modal_data=None,
            reward_score=float(reward_components["R_total"]),
            num_turns=env.get_trajectory().num_actions(),
            metrics=metrics,
            extra_fields=extra_fields,
        )

    def _make_env(self, row: dict[str, Any]) -> V32OpenRetrievalEnv:
        dataset = str(row.get("dataset") or "2wiki")
        initial_edges = _normalize_edges(row.get("initial_edges") or [])
        disable_ledger_admissibility = bool(getattr(self, "disable_ledger_admissibility", False))
        search_r1_text_only = bool(getattr(self, "search_r1_text_only", False))
        same_stack_text_only = bool(getattr(self, "same_stack_text_only", False))
        text_only_control = search_r1_text_only or same_stack_text_only
        if same_stack_text_only:
            initial_edges = []
        return V32OpenRetrievalEnv(
            dataset=dataset,
            query=str(row["question"]),
            gold_answer=str(row["answer"]),
            initial_kg=KnowledgeGraph(initial_edges=initial_edges),
            retriever=self.retriever_for(dataset),
            t_max=self.t_max,
            source_k=self.source_k,
            graph_k=self.graph_k,
            allow_graph_retrieval=not text_only_control,
            allow_intervention=not self.disable_intervention,
            allow_freeform_intervention=(not self.candidate_commit_only) or disable_ledger_admissibility,
            graph_write_mode=str(getattr(self, "graph_write_mode", "live")),
            candidate_exposure_mode=str(
                getattr(self, "candidate_exposure_mode", "full")
            ),
            candidate_bank=None if same_stack_text_only else self.candidate_bank,
            candidate_proposer_manifest=None if same_stack_text_only else self.candidate_proposer_manifest,
            require_source_admissible_interventions=not disable_ledger_admissibility,
        )

    def _compute_reward(self, traj, row: dict[str, Any] | None = None) -> dict[str, float]:
        f1 = float(compute_f1(traj.final_answer or "", traj.gold_answer))
        disable_ledger_admissibility = bool(getattr(self, "disable_ledger_admissibility", False))
        n_bad_answer_citation = 0 if disable_ledger_admissibility else int(self._answer_citation_violation_count(traj))
        if disable_ledger_admissibility:
            support_src = 1.0 if self._answer_supported_by_no_ledger_context(traj) else 0.0
            support_verifier = NO_LEDGER_CONTEXT_SUPPORT_VERIFIER
            support_src_semantics = NO_LEDGER_CONTEXT_SUPPORT_SEMANTICS
            ledger_semantics = NO_LEDGER_CONTEXT_SEMANTICS
        else:
            answer_supported = self._answer_supported_by_read_source(traj)
            support_src = 1.0 if answer_supported and n_bad_answer_citation == 0 else 0.0
            support_verifier = EVIDENCE_LEDGER_SUPPORT_VERIFIER
            support_src_semantics = EVIDENCE_LEDGER_SUPPORT_SEMANTICS
            ledger_semantics = EVIDENCE_LEDGER_SEMANTICS
        q_src = f1 * (self.q_src_epsilon + (1.0 - self.q_src_epsilon) * support_src)
        graph_progress = self._graph_progress_features(traj, row=row)
        n_added = int(graph_progress["n_added"])
        n_supported_added = int(graph_progress["n_source_supported_added"])
        n_task_supported_added = int(graph_progress["n_task_supported_added"])
        n_invalid_action = int(graph_progress["n_invalid_action"])
        b_graph_raw = float(graph_progress["B_graph_pb_return"])
        disable_b_graph = bool(getattr(self, "disable_b_graph", False))
        reward_f1_only = bool(getattr(self, "reward_f1_only", False))
        require_closed_chain = bool(getattr(self, "require_closed_chain_graph_reward", False))
        closed_chain_graph_text_control = bool(graph_progress["closed_chain_graph_text_control"])
        graph_reward_suppressed_by_closed_chain = bool(require_closed_chain and not closed_chain_graph_text_control)
        b_graph = 0.0 if disable_b_graph or graph_reward_suppressed_by_closed_chain else b_graph_raw
        cost = traj.num_actions() / max(1.0, float(self.t_max))
        unsupported_added = 0 if disable_ledger_admissibility else max(0, n_added - n_supported_added)
        task_irrelevant_supported_added = max(0, n_supported_added - n_task_supported_added)
        violation = float(n_invalid_action + unsupported_added + n_bad_answer_citation)
        if reward_f1_only:
            # D1 ablates only the terminal source-admissible QA objective: replace
            # Q_src with official CounterF1 while retaining graph shaping, cost, and
            # violation terms.
            r_uncapped = f1 + self.lambda_b_graph * b_graph - self.alpha_cost * cost - self.beta_violation * violation
        else:
            r_uncapped = q_src + self.lambda_b_graph * b_graph - self.alpha_cost * cost - self.beta_violation * violation
        empty_or_malformed = not bool(str(traj.final_answer or "").strip())
        f1_zero = f1 <= 0.0
        invalid_answer = bool(empty_or_malformed or n_invalid_action > 0)
        malformed_answer = bool(n_invalid_action > 0)
        r_total = float(r_uncapped)
        cap_floor = -self.alpha_cost * cost
        if empty_or_malformed:
            cap_floor -= self.beta_violation
        if violation > 0:
            cap_floor -= self.beta_violation * violation
        hard_gate_terminal_reward = bool(getattr(self, "hard_gate_terminal_reward", False))
        hard_gate_blocked = bool(
            hard_gate_terminal_reward
            and (not reward_f1_only)
            and (invalid_answer or malformed_answer or f1_zero or support_src <= 0.0 or violation > 0)
        )
        if reward_f1_only:
            if invalid_answer or malformed_answer or f1_zero or violation > 0:
                r_total = min(r_total, cap_floor)
        else:
            if empty_or_malformed:
                r_total = min(r_total, cap_floor)
            if f1_zero:
                r_total = min(r_total, cap_floor)
            if violation > 0:
                r_total = min(r_total, cap_floor)
            if hard_gate_blocked:
                r_total = min(r_total, cap_floor)
        graph_reward_suppressed = bool(
            b_graph > 0.0
            and (
                invalid_answer
                or malformed_answer
                or f1_zero
                or violation > 0
                or ((not reward_f1_only) and hard_gate_blocked)
            )
        )
        b_graph_effective = 0.0 if graph_reward_suppressed else b_graph
        return {
            "R_total": float(r_total),
            "R_uncapped": float(r_uncapped),
            "R_cap_floor": float(cap_floor),
            "reward_mode_f1_only": float(reward_f1_only),
            "reward_stage": str(getattr(self, "reward_stage", "source_admissible_qa")),
            "hard_gate_terminal_reward": float(hard_gate_terminal_reward),
            "ablation_disable_ledger_admissibility": float(disable_ledger_admissibility),
            "ablation_disable_intervention": float(bool(getattr(self, "disable_intervention", False))),
            "ablation_disable_b_graph": float(disable_b_graph),
            "graph_write_mode": str(getattr(self, "graph_write_mode", "live")),
            "candidate_exposure_mode": str(
                getattr(self, "candidate_exposure_mode", "full")
            ),
            "search_r1_text_only_control": float(bool(getattr(self, "search_r1_text_only", False))),
            "same_stack_text_only_control": float(bool(getattr(self, "same_stack_text_only", False))),
            "Q_src": float(q_src),
            "q_src_epsilon": float(self.q_src_epsilon),
            "q_src_formula": "epsilon_smoothed_f1_support_src",
            "d1_reward_formula": (
                "official_CounterF1_plus_B_graph_minus_cost_minus_violation"
                if reward_f1_only
                else "Q_src_plus_B_graph_minus_cost_minus_violation"
            ),
            "F1": f1,
            "support_src": support_src,
            "support_verifier": support_verifier,
            "support_src_semantics": support_src_semantics,
            "ledger_semantics": ledger_semantics,
            "invalid_answer": invalid_answer,
            "malformed_answer": malformed_answer,
            "B_graph": b_graph,
            "B_graph_effective": float(b_graph_effective),
            "B_graph_raw": b_graph_raw,
            "B_graph_mode": graph_progress["B_graph_mode"],
            "B_graph_pb_return": float(graph_progress["B_graph_pb_return"]),
            "B_graph_pb_gamma": float(graph_progress["B_graph_pb_gamma"]),
            "R_graph_effective": float(self.lambda_b_graph * b_graph_effective),
            "graph_reward_suppressed_by_cap": float(graph_reward_suppressed),
            "graph_reward_suppressed_by_closed_chain": float(graph_reward_suppressed_by_closed_chain),
            "require_closed_chain_graph_reward": float(require_closed_chain),
            "closed_chain_graph_text_control": float(closed_chain_graph_text_control),
            "Phi_graph": float(graph_progress["Phi_graph"]),
            "Phi_read": float(graph_progress["Phi_read"]),
            "Phi_task_support": float(graph_progress["Phi_task_support"]),
            "Phi_consumed": float(graph_progress["Phi_consumed"]),
            "Phi_navigation": float(graph_progress["Phi_navigation"]),
            "Phi_next_read": float(graph_progress["Phi_next_read"]),
            "Cost": float(cost),
            "Violation": float(violation),
            "cap_empty_or_malformed": float(empty_or_malformed),
            "cap_f1_zero": float(f1_zero),
            "cap_violation": float(violation > 0),
            "cap_support_src_zero": float(
                hard_gate_terminal_reward and (not reward_f1_only) and support_src <= 0.0
            ),
            "hard_gate_blocked": float(hard_gate_blocked),
            "n_added": float(n_added),
            "n_source_supported_added": float(n_supported_added),
            "n_task_supported_added": float(n_task_supported_added),
            "n_task_irrelevant_supported_added": float(task_irrelevant_supported_added),
            "n_unsupported_added": float(unsupported_added),
            "n_consumed_task_supported_added": float(graph_progress["n_consumed_task_supported_added"]),
            "post_intervention_source_retrieval_after_consumed": float(
                graph_progress["post_intervention_source_retrieval_after_consumed"]
            ),
            "post_intervention_source_read_after_navigation": float(
                graph_progress["post_intervention_source_read_after_navigation"]
            ),
            "n_invalid_action": float(n_invalid_action),
            "n_fabricated_or_posthoc_citations": float(n_bad_answer_citation),
        }

    def _graph_progress_features(self, traj, row: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return source-admissible graph-control progress features.

        This is the code-level counterpart of the V4-RL potential-shaping
        design. It gives partial credit for monotone progress through the
        claimed control chain, not for merely adding a true edge:

        read raw source -> add task-critical supported edge -> consume it in
        graph retrieval -> use that graph state to trigger later source
        retrieval.
        """
        n_added = 0
        n_supported_added = 0
        n_task_supported_added = 0
        n_invalid_action = 0
        read_entries: dict[str, dict[str, Any]] = {}
        consumed_edges: set[tuple[str, str, str]] = set()
        supported_task_edges: list[dict[str, Any]] = []
        navigation_after_consumed = False
        read_after_navigation = False
        gamma = float(getattr(self, "graph_potential_gamma", 1.0))
        pb_return = 0.0
        for turn, step in enumerate(traj.steps, start=1):
            obs = step.observation or {}
            pre_phi = _graph_phi_value(
                has_supported_task_edge=bool(supported_task_edges),
                has_consumed_edge=bool(consumed_edges),
                has_navigation=navigation_after_consumed,
            )

            if obs.get("error"):
                n_invalid_action += 1
            if step.action.type == ActionType.RETRIEVE_SOURCE:
                if consumed_edges and _source_retrieval_touches_edges(step, obs, consumed_edges):
                    navigation_after_consumed = True
            elif step.action.type == ActionType.READ_SOURCE:
                if obs.get("validated"):
                    src = obs.get("source") or {}
                    span_id = str(src.get("span_id", ""))
                    if span_id:
                        read_entries[span_id] = src
                        if navigation_after_consumed:
                            read_after_navigation = True
            elif _is_graph_edit_step(step):
                if obs.get("added") and str(
                    getattr(self, "graph_write_mode", "live")
                ) != "placebo":
                    n_added += 1
                    if self._intervention_supported_by_read_entries(step, read_entries):
                        n_supported_added += 1
                        if self._intervention_task_relevant(step, traj=traj, row=row):
                            n_task_supported_added += 1
                            supported_task_edges.append(_edge_dict_from_step(step, turn=turn))
            elif step.action.type in {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH}:
                prior_supported_edges = [edge for edge in supported_task_edges if int(edge.get("turn", 0)) < turn]
                for edge_key in _graph_results_matching_overlay_keys(obs, prior_supported_edges):
                    consumed_edges.add(edge_key)

            post_phi = _graph_phi_value(
                has_supported_task_edge=bool(supported_task_edges),
                has_consumed_edge=bool(consumed_edges),
                has_navigation=navigation_after_consumed,
            )
            pb_return += _graph_potential_delta(
                pre_phi=pre_phi,
                post_phi=post_phi,
                gamma=gamma,
            )

        phi_read = 1.0 if supported_task_edges else 0.0
        phi_task_support = 1.0 if supported_task_edges else 0.0
        phi_consumed = 1.0 if consumed_edges else 0.0
        phi_navigation = 1.0 if navigation_after_consumed else 0.0
        phi_next_read = 1.0 if read_after_navigation else 0.0
        closed_chain = bool(supported_task_edges and consumed_edges and navigation_after_consumed and read_after_navigation)
        phi_graph = _graph_phi_value(
            has_supported_task_edge=bool(supported_task_edges),
            has_consumed_edge=bool(consumed_edges),
            has_navigation=navigation_after_consumed,
        )
        return {
            "B_graph_mode": "source_admissible_potential_delta_return",
            "B_graph_pb_return": pb_return,
            "B_graph_pb_gamma": gamma,
            "Phi_graph": phi_graph,
            "Phi_read": phi_read,
            "Phi_task_support": phi_task_support,
            "Phi_consumed": phi_consumed,
            "Phi_navigation": phi_navigation,
            "Phi_next_read": phi_next_read,
            "n_added": n_added,
            "n_source_supported_added": n_supported_added,
            "n_task_supported_added": n_task_supported_added,
            "n_consumed_task_supported_added": len(consumed_edges),
            "post_intervention_source_retrieval_after_consumed": int(navigation_after_consumed),
            "post_intervention_source_read_after_navigation": int(read_after_navigation),
            "closed_chain_graph_text_control": int(closed_chain),
            "n_invalid_action": n_invalid_action,
        }

    def _answer_supported_by_read_source(self, traj) -> bool:
        if not traj.final_answer:
            return False
        read_before_answer = self._read_source_observations_before_answer(traj)
        for span_id in traj.answer_citations():
            ledger_entry = read_before_answer.get(str(span_id))
            if ledger_entry and source_supports_answer(
                str(ledger_entry.get("title", "")),
                str(ledger_entry.get("text", "")),
                traj.final_answer,
            ):
                return True
        return False

    def _answer_supported_by_no_ledger_context(self, traj) -> bool:
        """D2/no-ledger support predicate.

        This deliberately models the ablation we want FE-3 to falsify: the
        terminal reward may look at trajectory context that was not admitted as
        pre-answer raw evidence.  It includes retrieved snippets, read sources
        even if read after the answer in a trap trajectory, graph retrieval
        results, and policy-generated graph edits.  It must not inspect the
        final answer text itself as evidence, otherwise every correct answer
        would self-certify trivially.
        """

        answer = str(traj.final_answer or "").strip()
        if not answer:
            return False
        for record in self._no_ledger_context_records(traj):
            title = str(record.get("title", ""))
            text = str(record.get("text", ""))
            if source_supports_answer(title, text, answer):
                return True
            if _whole_phrase_in_text(answer, f"{title} {text}"):
                return True
        return False

    def _no_ledger_context_records(self, traj) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        for step in traj.steps:
            obs = step.observation or {}
            if step.action.type == ActionType.RETRIEVE_SOURCE:
                for hit in obs.get("results") or []:
                    if not isinstance(hit, dict):
                        continue
                    records.append(
                        {
                            "kind": "retrieved_snippet",
                            "title": str(hit.get("title", "")),
                            "text": str(hit.get("snippet", "")),
                        }
                    )
            elif step.action.type == ActionType.READ_SOURCE:
                src = obs.get("source") or {}
                if src:
                    records.append(
                        {
                            "kind": "read_source_any_turn",
                            "title": str(src.get("title", "")),
                            "text": str(src.get("text", "")),
                        }
                    )
            elif _is_graph_edit_step(step):
                edge = _edge_tuple_from_step(step)
                if edge is not None:
                    subject, relation, obj = edge
                    records.append(
                        {
                            "kind": "generated_graph_edge",
                            "title": "episode generated graph edge",
                            "text": f"{subject} {relation} {obj}",
                        }
                    )
            elif step.action.type in {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH}:
                for item in obs.get("results") or []:
                    if isinstance(item, (list, tuple)) and len(item) >= 3:
                        records.append(
                            {
                                "kind": "graph_result",
                                "title": "episode graph retrieval result",
                                "text": f"{item[0]} {item[1]} {item[2]}",
                            }
                        )
        return records

    def _read_source_observations_before_answer(self, traj) -> dict[str, dict[str, Any]]:
        read_entries: dict[str, dict[str, Any]] = {}
        for step in traj.steps:
            if step.action.type == ActionType.ANSWER:
                break
            if step.action.type == ActionType.READ_SOURCE:
                src = (step.observation or {}).get("source") or {}
                span_id = str(src.get("span_id", ""))
                if span_id:
                    read_entries[span_id] = src
        return read_entries

    def _answer_citation_violation_count(self, traj) -> int:
        if not traj.final_answer:
            return 0
        read_before_answer = self._read_source_observations_before_answer(traj)
        return sum(1 for span_id in traj.answer_citations() if str(span_id) not in read_before_answer)

    def _intervention_supported_by_read_entries(self, step, read_entries: dict[str, dict[str, Any]]) -> bool:
        obs = step.observation or {}
        if not obs.get("added"):
            return False
        edge = _edge_tuple_from_step(step)
        if edge is None:
            return False
        citations = obs.get("valid_citations") or []
        for span_id in citations:
            src = read_entries.get(str(span_id))
            if not src:
                continue
            support = source_supports_edge(str(src.get("title", "")), str(src.get("text", "")), edge)
            if bool(support.get("supported")):
                return True
        return False

    def _intervention_task_relevant(self, step, *, traj, row: dict[str, Any] | None) -> bool:
        """Conservatively gate graph bonus to question/answer-relevant edges.

        Source support alone is not enough: a policy can retrieve an unrelated
        passage, add a true edge from that passage, and collect ``B_graph``
        while answering the original question incorrectly.  Until we have a
        stronger held-out edge relevance judge, count an added edge for
        ``B_graph`` only when one endpoint is explicitly anchored in the
        question or gold answer.  The source-supported count remains exposed as
        an audit field, but task-irrelevant supported edges do not get graph
        reward.
        """
        edge = _edge_tuple_from_step(step)
        if edge is None:
            return False
        subject, _relation, obj = edge
        question = str((row or {}).get("question") or traj.query or "")
        gold_answer = str((row or {}).get("answer") or traj.gold_answer or "")
        context = f"{question} {gold_answer}"
        return _whole_phrase_in_text(subject, context) or _whole_phrase_in_text(obj, context)

    def _action_counts(self, traj) -> dict[str, int]:
        counts = {
            "source_retrieval_calls": 0,
            "graph_retrieval_calls": 0,
            "read_source_calls": 0,
            "intervention_calls": 0,
            "successful_intervention_calls": 0,
            "answer_calls": 0,
        }
        for step in traj.steps:
            if step.action.type == ActionType.RETRIEVE_SOURCE:
                counts["source_retrieval_calls"] += 1
            elif step.action.type in {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH}:
                counts["graph_retrieval_calls"] += 1
            elif step.action.type == ActionType.READ_SOURCE:
                counts["read_source_calls"] += 1
            elif step.action.type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE}:
                counts["intervention_calls"] += 1
                if (step.observation or {}).get("added") and not (step.observation or {}).get(
                    "error"
                ):
                    counts["successful_intervention_calls"] += 1
            elif step.action.type == ActionType.ANSWER:
                counts["answer_calls"] += 1
        return counts

    def _transition_records(
        self,
        traj,
        reward_components: dict[str, Any],
        row: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Build turn-level trace records for hybrid graph-text credit audits.

        These records are diagnostics, not an additional reward function.  They
        make the terminal-reward credit path inspectable: which channel acted,
        what changed in the ledger/overlay/retrieval state, and whether a local
        signal was present before the final Q_src score arrived.
        """
        records: list[dict[str, Any]] = []
        state = {"ledger_ids": [], "overlay_edges": [], "retrieved_ids": []}
        read_entries: dict[str, dict[str, Any]] = {}
        supported_task_edges: list[dict[str, Any]] = []
        consumed_edges: set[tuple[str, str, str]] = set()
        navigation_after_consumed = False
        gamma = float(getattr(self, "graph_potential_gamma", 1.0))
        per_step_cost = float(reward_components.get("Cost", 0.0)) / max(1, len(traj.steps))

        for turn, step in enumerate(traj.steps, start=1):
            obs = step.observation or {}
            pre_hash = _trace_state_hash(state)
            ledger_delta: list[str] = []
            overlay_delta: list[dict[str, Any]] = []
            retrieved_delta: list[Any] = []
            pre_phi = _graph_phi_value(
                has_supported_task_edge=bool(supported_task_edges),
                has_consumed_edge=bool(consumed_edges),
                has_navigation=navigation_after_consumed,
            )
            local_terms = {
                "B_read": 0.0,
                "B_task_support": 0.0,
                "B_consumed": 0.0,
                "B_navigation": 0.0,
                "Phi_before": pre_phi,
                "Phi_after": pre_phi,
                "B_graph_pb_delta": 0.0,
                "B_graph_pb_gamma": gamma,
                "Cost": per_step_cost,
                "Violation": 0.0,
            }
            shadow_write_delta: list[dict[str, Any]] = []

            if obs.get("error"):
                local_terms["Violation"] = 1.0

            if step.action.type == ActionType.RETRIEVE_SOURCE:
                source_ids = _source_result_ids(obs)
                retrieved_delta.extend(source_ids)
                for span_id in source_ids:
                    if span_id not in state["retrieved_ids"]:
                        state["retrieved_ids"].append(span_id)
                if consumed_edges and _source_retrieval_touches_edges(step, obs, consumed_edges):
                    navigation_after_consumed = True
                    local_terms["B_navigation"] = 1.0
            elif step.action.type == ActionType.READ_SOURCE:
                if obs.get("validated"):
                    src = obs.get("source") or {}
                    span_id = str(src.get("span_id", ""))
                    if span_id:
                        read_entries[span_id] = src
                        ledger_delta.append(span_id)
                        if span_id not in state["ledger_ids"]:
                            state["ledger_ids"].append(span_id)
            elif step.action.type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE}:
                if _is_graph_edit_step(step) and obs.get("added"):
                    edge = _edge_dict_from_step(step, turn=turn)
                    graph_write_mode = str(getattr(self, "graph_write_mode", "live"))
                    if graph_write_mode == "live":
                        overlay_delta.append(edge)
                        state["overlay_edges"].append(edge)
                    else:
                        shadow_write_delta.append(edge)
                    if graph_write_mode != "placebo" and self._intervention_supported_by_read_entries(
                        step, read_entries
                    ) and self._intervention_task_relevant(step, traj=traj, row=row):
                        supported_task_edges.append(edge)
                        local_terms["B_read"] = 1.0
                        local_terms["B_task_support"] = 1.0
                elif _is_graph_edit_step(step) and not obs.get("valid_citations"):
                    local_terms["Violation"] = 1.0
            elif step.action.type in {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH}:
                retrieved_delta.extend(_graph_result_records(obs))
                prior_supported_edges = [edge for edge in supported_task_edges if int(edge.get("turn", 0)) < turn]
                matched_edge_keys = _graph_results_matching_overlay_keys(obs, prior_supported_edges)
                if matched_edge_keys:
                    for edge_key in matched_edge_keys:
                        consumed_edges.add(edge_key)
                    local_terms["B_consumed"] = 1.0

            post_phi = _graph_phi_value(
                has_supported_task_edge=bool(supported_task_edges),
                has_consumed_edge=bool(consumed_edges),
                has_navigation=navigation_after_consumed,
            )
            local_terms["Phi_after"] = post_phi
            local_terms["B_graph_pb_delta"] = _graph_potential_delta(
                pre_phi=pre_phi,
                post_phi=post_phi,
                gamma=gamma,
            )
            post_hash = _trace_state_hash(state)
            records.append(
                {
                    "turn": turn,
                    "action_type": step.action.type.value,
                    "channel": _action_channel(step.action.type),
                    "pre_state_hash": pre_hash,
                    "post_state_hash": post_hash,
                    "ledger_delta": ledger_delta,
                    "overlay_delta": overlay_delta,
                    "shadow_write_delta": shadow_write_delta,
                    "retrieved_delta": retrieved_delta,
                    "local_reward_terms": local_terms,
                    "terminal_reward": float(reward_components.get("R_total", 0.0))
                    if turn == len(traj.steps)
                    else 0.0,
                }
            )
        return records

    def _write_trace(
        self,
        *,
        row: dict[str, Any],
        sample_kwargs: dict[str, Any],
        traj,
        extra_fields: dict[str, Any],
        elapsed_sec: float,
    ) -> None:
        if self.trace_dir is None:
            return
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            transitions = self._transition_records(traj, extra_fields["reward_components"], row=row)
            sample_index, rollout_index = _resolve_trace_indices(
                row,
                sample_kwargs,
                counters=self._trace_rollout_counters,
                run_id=self.trace_run_id,
            )
            trace_phase = _trace_phase_from_kwargs(sample_kwargs)
            trace_global_step = _trace_global_step_from_kwargs(sample_kwargs)
            record = {
                "trace_schema_version": "v4_rl_trace_2",
                "trace_id": str(uuid.uuid4()),
                "run_id": self.trace_run_id,
                "method": self.method_name,
                "ablation": self.ablation,
                "split": self.eval_split,
                "phase": trace_phase,
                "global_step": trace_global_step,
                "kg_setting": self.kg_setting,
                "seed": int(self.seed) if self.seed is not None and str(self.seed).strip() else None,
                "checkpoint": self.checkpoint_name,
                "retriever_config_hash": self.retriever_config_hash,
                "text_retriever_config_hash": self.text_retriever_config_hash,
                "graph_retriever_config_hash": self.graph_retriever_config_hash,
                "prompt_formatter_hash": self.prompt_formatter_hash,
                "scorer_version": self.scorer_version,
                "pid": os.getpid(),
                "time_unix": time.time(),
                "elapsed_sec": float(elapsed_sec),
                "qid": str(row.get("question_id", row.get("qid", ""))),
                "uid": str(_unwrap(sample_kwargs.get("uid", ""))),
                "row_index": _optional_int(row.get("row_index")),
                "source_row_index": _optional_int(row.get("source_row_index")),
                "sample_index": sample_index,
                "rollout_index": rollout_index,
                "dataset": str(row.get("dataset", "")),
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "reward_components": extra_fields["reward_components"],
                "six_dim_metrics": extra_fields["six_dim_metrics"],
                "trajectory": {
                    **extra_fields["trajectory"],
                    "actions": [
                        {
                            "type": step.action.type.value,
                            "args": dict(step.action.args),
                            "observation": step.observation,
                        }
                        for step in traj.steps
                    ],
                    "transitions": transitions,
                },
                "transitions": transitions,
                "raw_label_contract": extra_fields["raw_label_contract"],
                "verifier_mode": extra_fields["verifier_mode"],
                "candidate_bank_path": extra_fields.get("candidate_bank_path", ""),
                "candidate_manifest_path": extra_fields.get("candidate_manifest_path", ""),
                "candidate_manifest_hash": extra_fields.get("candidate_manifest_hash", ""),
                "graph_ablation_audit": extra_fields.get("graph_ablation_audit", {}),
                "raw_generation_preview": extra_fields.get("raw_generation_preview", []),
                "raw_generation_tail": extra_fields.get("raw_generation_tail", []),
                "response_mask_summary": extra_fields.get("response_mask_summary", {}),
            }
            record["v4_eval_row"] = build_v4_eval_row(
                row=row,
                traj=traj,
                reward_components=extra_fields["reward_components"],
                six_dim_metrics=extra_fields["six_dim_metrics"],
                run_id=self.trace_run_id,
                method=self.method_name,
                ablation=self.ablation,
                split=self.eval_split,
                kg_setting=self.kg_setting,
                seed=int(self.seed) if self.seed is not None and str(self.seed).strip() else None,
                checkpoint=self.checkpoint_name,
                retriever_config_hash=self.retriever_config_hash,
                text_retriever_config_hash=self.text_retriever_config_hash,
                graph_retriever_config_hash=self.graph_retriever_config_hash,
                prompt_formatter_hash=self.prompt_formatter_hash,
                candidate_bank_path=str(extra_fields.get("candidate_bank_path", "")),
                candidate_manifest_path=str(extra_fields.get("candidate_manifest_path", "")),
                candidate_manifest_hash=str(extra_fields.get("candidate_manifest_hash", "")),
                scorer_version=self.scorer_version,
                sample_index=sample_index,
                rollout_index=rollout_index,
                example_uid=str(_unwrap(sample_kwargs.get("uid", ""))),
                response_mask_summary=extra_fields.get("response_mask_summary"),
            )
            path = self.trace_dir / f"trajectories_{os.getpid()}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        except Exception:
            if self.trace_fail_loud:
                raise


def _whole_phrase_in_text(phrase: str, text: str) -> bool:
    n_phrase = norm(phrase)
    if not n_phrase:
        return False
    return whole_phrase_contains(norm(text), n_phrase)


def _normalize_ablation_key(value: object) -> str:
    return str(value or "ours_full").strip().lower().replace("-", "_")


def _ablation_flags(value: object) -> set[str]:
    """Parse one or more ablation flags while preserving legacy single keys.

    FE-2 Stage-A needs combined settings such as ``d1+no_intervene``: compare
    F1-only and Q_src rewards while keeping graph intervention disabled.  Older
    runs used single keys like ``d1`` or ``d4``; these continue to work.
    """

    key = _normalize_ablation_key(value)
    if not key or key == "ours_full":
        return {"ours_full"}
    parts = [part for part in re.split(r"[+,/ ]+", key) if part]
    if len(parts) == 1 and "_" in key:
        aliases = {
            "d1_f1_only": {"d1", "f1_only"},
            "d1_no_intervene": {"d1", "no_intervene"},
            "f1_only_no_intervene": {"f1_only", "no_intervene"},
            "d1_d3": {"d1", "d3"},
            "d2_no_ledger": {"d2", "no_ledger"},
            "d3_no_writable_graph": {"d3", "no_intervene", "no_writable_graph"},
            "d3_no_intervene": {"d3", "no_intervene"},
            "d4_no_b_graph": {"d4", "no_b_graph"},
            "w0_shadow_write_no_state": {"w0", "shadow_write", "no_b_graph"},
            "w0_shadow_write": {"w0", "shadow_write", "no_b_graph"},
            "w0_shadow_commit": {"w0", "shadow_commit", "no_b_graph"},
            "p0_masked_candidate_placebo": {
                "p0",
                "masked_candidate_placebo",
                "no_b_graph",
            },
            "p0_graph_placebo": {"p0", "graph_placebo", "no_b_graph"},
            "qsrc_no_intervene": {"ours_full", "no_intervene"},
            "ours_no_intervene": {"ours_full", "no_intervene"},
            "no_b_graph_no_intervene": {"no_b_graph", "no_intervene"},
            "d4_d3": {"d4", "d3"},
            "search_r1_controlled": {"search_r1"},
            "searchr1_controlled": {"search_r1"},
            "text_only_search": {"search_r1"},
            "t0_same_stack_text_only": {"t0", "same_stack_text_only"},
            "same_stack_text_only": {"t0", "same_stack_text_only"},
            "matched_text_only": {"t0", "same_stack_text_only"},
            "text_only_same_stack": {"t0", "same_stack_text_only"},
        }
        if key in aliases:
            return aliases[key]
    return set(parts)


def _ablation_graph_controls(value: object) -> tuple[set[str], bool, bool]:
    """Return the exact graph-action and graph-shaping controls used at runtime."""

    flags = _ablation_flags(value)
    disable_intervention = bool(flags & {"d3", "no_intervene", "nointervene"})
    disable_b_graph = bool(flags & {"d4", "no_b_graph", "nobgraph"})
    return flags, disable_intervention, disable_b_graph


def _ablation_write_modes(value: object) -> tuple[str, str]:
    """Return policy-write and candidate-exposure modes for Defect-1 v2."""

    flags = _ablation_flags(value)
    w0 = bool(flags & {"w0", "shadow_write", "shadow_commit"})
    p0 = bool(flags & {"p0", "masked_candidate_placebo", "graph_placebo"})
    if w0 and p0:
        raise ValueError("W0 shadow-write and P0 masked-placebo modes are mutually exclusive")
    if w0:
        return "shadow", "full"
    if p0:
        return "placebo", "masked"
    return "live", "full"


def _trace_state_hash(state: dict[str, Any]) -> str:
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _action_channel(action_type: ActionType) -> str:
    if action_type == ActionType.RETRIEVE_SOURCE:
        return "text"
    if action_type == ActionType.READ_SOURCE:
        return "ledger"
    if action_type in {ActionType.RETRIEVE_NODE, ActionType.RETRIEVE_EDGE, ActionType.EXPAND_SUBGRAPH}:
        return "graph"
    if action_type in {ActionType.INTERVENE_EDGE, ActionType.COMMIT_EDGE}:
        return "intervention"
    if action_type == ActionType.ANSWER:
        return "answer"
    return "invalid"


def _source_result_ids(obs: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for hit in obs.get("results") or []:
        if not isinstance(hit, dict):
            continue
        span_id = str(hit.get("span_id", ""))
        if span_id:
            out.append(span_id)
    return out


def _edge_dict_from_action(action: Action, *, turn: int) -> dict[str, Any]:
    args = action.args
    return {
        "turn": turn,
        "subject": str(args.get("subject", "")),
        "relation": str(args.get("relation", "")),
        "object": str(args.get("object", "")),
        "citations": list(args.get("citations") or []),
    }


def _is_graph_edit_step(step) -> bool:
    if step.action.type == ActionType.COMMIT_EDGE:
        return True
    return step.action.type == ActionType.INTERVENE_EDGE and step.action.args.get("mode") == "add"


def _edge_tuple_from_step(step) -> tuple[str, str, str] | None:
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
    if step.action.type == ActionType.INTERVENE_EDGE:
        args = step.action.args
        return (str(args.get("subject", "")), str(args.get("relation", "")), str(args.get("object", "")))
    return None


def _edge_dict_from_step(step, *, turn: int) -> dict[str, Any]:
    edge = _edge_tuple_from_step(step) or ("", "", "")
    obs = step.observation or {}
    citations = obs.get("valid_citations") or step.action.args.get("citations") or []
    return {
        "turn": turn,
        "subject": edge[0],
        "relation": edge[1],
        "object": edge[2],
        "citations": list(citations),
    }


def _graph_result_records(obs: dict[str, Any]) -> list[Any]:
    out: list[Any] = []
    for item in obs.get("results") or []:
        if isinstance(item, (list, tuple)):
            out.append([str(x) for x in item])
        else:
            out.append(item)
    return out


def _graph_results_touch_overlay(obs: dict[str, Any], overlay_edges: list[dict[str, Any]]) -> bool:
    return bool(_graph_results_matching_overlay_keys(obs, overlay_edges))


def _graph_results_matching_overlay_keys(
    obs: dict[str, Any],
    overlay_edges: list[dict[str, Any]],
) -> set[tuple[str, str, str]]:
    overlay = {
        (str(edge.get("subject", "")), str(edge.get("relation", "")), str(edge.get("object", "")))
        for edge in overlay_edges
    }
    matched: set[tuple[str, str, str]] = set()
    for item in obs.get("results") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            edge_key = (str(item[0]), str(item[1]), str(item[2]))
            if edge_key in overlay:
                matched.add(edge_key)
    return matched


def _source_retrieval_touches_edges(
    step,
    obs: dict[str, Any],
    consumed_edges: set[tuple[str, str, str]],
) -> bool:
    if not consumed_edges:
        return False
    text_parts = [str(step.action.args.get("query", ""))]
    for hit in obs.get("results") or []:
        if not isinstance(hit, dict):
            continue
        text_parts.extend(
            [
                str(hit.get("title", "")),
                str(hit.get("snippet", "")),
                str(hit.get("span_id", "")),
            ]
        )
    retrieval_text = " ".join(text_parts)
    for subject, _relation, obj in consumed_edges:
        if _whole_phrase_in_text(subject, retrieval_text) or _whole_phrase_in_text(obj, retrieval_text):
            return True
    return False


def _graph_phi_value(
    *,
    has_supported_task_edge: bool,
    has_consumed_edge: bool,
    has_navigation: bool,
) -> float:
    """Source-admissible progress potential for graph-control diagnostics.

    The read/source component is intentionally tied to a supported task edge.
    A text-only trajectory should not receive graph progress simply because it
    read a relevant source; graph progress starts when read source is converted
    into a task-critical supported episode-overlay edge.
    """
    phi_read = 1.0 if has_supported_task_edge else 0.0
    phi_task_support = 1.0 if has_supported_task_edge else 0.0
    phi_consumed = 1.0 if has_consumed_edge else 0.0
    phi_navigation = 1.0 if has_navigation else 0.0
    return min(
        1.0,
        0.2 * phi_read
        + 0.3 * phi_task_support
        + 0.2 * phi_consumed
        + 0.3 * phi_navigation,
    )


def _graph_potential_delta(*, pre_phi: float, post_phi: float, gamma: float) -> float:
    return float(gamma) * float(post_phi) - float(pre_phi)


def _apply_runtime_reward_caps(
    reward_components: dict[str, Any],
    *,
    context_compactions: int,
    truncated_by_response_length: bool,
) -> dict[str, Any]:
    """Fail closed when the returned trajectory is not a faithful training target.

    A compacted context means later actions were sampled from a shorter prompt
    than the actor log-prob path will reconstruct. A truncated response can drop
    the terminal action that earned reward. In both cases, keep audit fields but
    do not allow a positive PPO reward.
    """

    out = dict(reward_components)
    context_capped = int(context_compactions) > 0
    truncation_capped = bool(truncated_by_response_length)
    out["cap_context_compaction"] = float(context_capped)
    out["cap_response_truncation"] = float(truncation_capped)
    out["runtime_reward_capped"] = float(context_capped or truncation_capped)
    out["R_pre_runtime_cap"] = float(out.get("R_total", 0.0))
    if context_capped or truncation_capped:
        cap_floor = float(out.get("R_cap_floor", 0.0))
        out["R_total"] = float(min(float(out.get("R_total", 0.0)), cap_floor, 0.0))
    return out


def _response_mask_summary(response_mask: list[int], token_roles: list[str]) -> dict[str, Any]:
    """Summarize whether the optimizer mask respects action/observation roles."""

    n = min(len(response_mask), len(token_roles))
    action_token_count = 0
    masked_action_token_count = 0
    observation_token_count = 0
    masked_observation_token_count = 0
    unmasked_observation_token_count = 0
    invalid_mask_value_count = 0
    unknown_role_token_count = 0
    for mask_value, role in zip(response_mask[:n], token_roles[:n], strict=False):
        try:
            mask_int = int(mask_value)
        except (TypeError, ValueError):
            mask_int = -1
        if mask_int not in {0, 1}:
            invalid_mask_value_count += 1
        if role == "assistant_action":
            action_token_count += 1
            if mask_int != 1:
                masked_action_token_count += 1
        elif role == "environment_observation":
            observation_token_count += 1
            if mask_int == 0:
                masked_observation_token_count += 1
            else:
                unmasked_observation_token_count += 1
        else:
            unknown_role_token_count += 1
    length_mismatch_count = abs(len(response_mask) - len(token_roles))
    valid = (
        length_mismatch_count == 0
        and invalid_mask_value_count == 0
        and masked_action_token_count == 0
        and unmasked_observation_token_count == 0
        and unknown_role_token_count == 0
    )
    return {
        "response_mask_valid": bool(valid),
        "response_token_count": int(len(response_mask)),
        "action_token_count": int(action_token_count),
        "observation_token_count": int(observation_token_count),
        "masked_observation_token_count": int(masked_observation_token_count),
        "unmasked_observation_token_count": int(unmasked_observation_token_count),
        "masked_action_token_count": int(masked_action_token_count),
        "invalid_mask_value_count": int(invalid_mask_value_count),
        "unknown_role_token_count": int(unknown_role_token_count),
        "mask_role_length_mismatch_count": int(length_mismatch_count),
    }


def _trim_trailing_observation_tokens(
    *,
    response_ids: list[int],
    response_mask: list[int],
    token_roles: list[str],
) -> tuple[list[int], list[int], list[str], int]:
    """Drop terminal environment tokens that no later assistant action consumes.

    veRL scatters scalar rewards to the final returned response token. If the
    AgentLoop appends an observation after the final action, that final token is
    masked out and cannot carry useful policy credit. Intermediate observations
    stay in the returned response because later assistant actions condition on
    them.
    """

    n = min(len(response_ids), len(response_mask), len(token_roles))
    response_ids_out = list(response_ids[:n])
    response_mask_out = list(response_mask[:n])
    token_roles_out = list(token_roles[:n])
    trimmed = 0
    while token_roles_out and token_roles_out[-1] == "environment_observation":
        response_ids_out.pop()
        response_mask_out.pop()
        token_roles_out.pop()
        trimmed += 1
    return response_ids_out, response_mask_out, token_roles_out, trimmed


def _normalize_edges(value: Any) -> list[tuple[str, str, str]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    out: list[tuple[str, str, str]] = []
    if isinstance(value, (list, tuple)):
        for edge in value:
            if isinstance(edge, (list, tuple)) and len(edge) >= 3:
                out.append((str(edge[0]), str(edge[1]), str(edge[2])))
    return out
