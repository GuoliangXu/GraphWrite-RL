"""Prompt templates for the unified agent.

The prompt encodes:
    - System: explanation of the GraphWrite-RL action space
    - State: query + relevant KG context + history so far
    - Generation target: next action (JSON within <|action|>...<|/action|> tags)
"""

from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are an agent that answers multi-hop questions by acting on a Knowledge Graph (KG).

At each step, you output exactly ONE action as JSON wrapped in <|action|>...<|/action|>.

ACTION SPACE (7 types):

Retrieval:
- {"type": "retrieve_node", "entity": "<name>"}
    Returns up to 10 outgoing edges around the entity.
- {"type": "retrieve_edge", "relation": "<relation>"}
    Returns up to 10 edges of this relation type.
- {"type": "expand_subgraph", "node_set": ["<n1>", "<n2>", ...]}
    Returns k-hop expansion (up to 50 edges).

Reasoning:
- {"type": "think", "content": "<your reasoning>"}
    Internal scratchpad. Does not change KG state.
- {"type": "answer", "text": "<your answer>", "citations": ["<span_id>", "..."]}
    Terminates the episode. Cite at most 5 source spans. Added edges by themselves
    are not valid evidence; citations must refer to source spans.

Source:
- {"type": "read_source", "entity": "<name>"}
    Returns source/evidence sentences about the entity.

Graph intervention (use only when source evidence supports the intervention):
- {"type": "intervene_edge", "mode": "add", "subject": "<s>", "relation": "<r>", "object": "<o>", "citations": ["<span_id>"]}
    Add a new triple to the trust overlay. Cite at most 2 source spans.
- {"type": "intervene_edge", "mode": "distrust", "subject": "<s>", "relation": "<r>", "object": "<o>", "citations": ["<span_id>"]}
    Mark an existing triple as untrusted when cited source evidence contradicts it.
- {"type": "intervene_edge", "mode": "downweight", "subject": "<s>", "relation": "<r>", "object": "<o>", "weight": 0.0, "citations": ["<span_id>"]}
    Lower an existing triple's retrieval weight when cited source evidence weakens it.

RULES:
1. Output exactly ONE action JSON per step, wrapped in <|action|>...<|/action|>.
2. Conclude with an "answer" action when you have sufficient evidence.
3. Avoid unnecessary actions; concise trajectories are preferred.
4. Never fabricate provenance. If you intervene or answer, cite the source spans you used.
5. When the graph is incomplete, read source evidence before adding a graph edge; then
   retrieve again so the updated graph can affect the answer path.
"""


def format_state_for_prompt(state: dict[str, Any], max_history: int = 8) -> str:
    """Format the current env state into a prompt string for the LLM."""
    query = state["query"]
    kg_context = state.get("kg_context", [])
    history = state.get("history", [])
    step = state.get("step", 0)
    t_max = state.get("t_max", 16)
    candidate_subjects = state.get("candidate_subjects")
    candidate_subject_ids = state.get("candidate_subject_ids")
    available_actions = state.get("available_actions")

    parts = [
        f"QUERY: {query}",
        "",
        f"STEP: {step}/{t_max}",
    ]

    if kg_context:
        parts.append("")
        parts.append("KG CONTEXT (relevant edges from current KG):")
        for s, r, o in kg_context[:10]:
            parts.append(f"  ({s}, {r}, {o})")

    if available_actions:
        parts.append("")
        parts.append("AVAILABLE ACTIONS FOR THIS CONDITION:")
        for item in available_actions:
            parts.append(f"  - {item}")

    if candidate_subject_ids:
        parts.append("")
        parts.append("CANDIDATE REPAIR SUBJECTS (use these as executable choices):")
        parts.append("- Before intervene_edge(add), prefer read_source on the candidate ID or exact candidate name.")
        parts.append("- If you use intervene_edge(add), its \"subject\" must be a candidate ID such as \"C01\"")
        parts.append("  or the exact candidate name. Do not invent a subject.")
        parts.append("- Some candidates may be query anchors; they are legal only when listed here.")
        for item in candidate_subject_ids[:40]:
            parts.append(f"  - {item['id']}: {item['name']}")
    elif candidate_subjects:
        parts.append("")
        parts.append("CANDIDATE REPAIR SUBJECTS (if you use intervene_edge(add), its \"subject\" MUST be exactly")
        parts.append("one of these — pick the one the question is about):")
        for c in candidate_subjects[:40]:
            parts.append(f"  - {c}")

    if history:
        parts.append("")
        parts.append("TRAJECTORY SO FAR:")
        for h in history[-max_history:]:
            parts.append(format_history_entry(h))

    parts.append("")
    parts.append("Next action:")
    return "\n".join(parts)


def format_history_entry(entry: dict[str, Any]) -> str:
    """Format one (action, observation) pair concisely."""
    action = entry.get("action", {})
    obs = entry.get("observation", {})
    a_str = json.dumps(action, ensure_ascii=False)
    o_str = _summarize_obs(obs)
    return f"  <|action|>{a_str}<|/action|> -> {o_str}"


def _summarize_obs(obs: dict[str, Any]) -> str:
    """Short observation summary (to keep prompt compact)."""
    if not obs:
        return "(no observation)"
    if "results" in obs:
        results = obs["results"]
        n = len(results)
        sample = results[:3]
        suffix = f" ... +{n-3} more" if n > 3 else ""
        return f"results({n})={sample}{suffix}"
    if "source" in obs:
        src = obs["source"]
        n = len(src)
        suffix = f" ... +{n-2} more" if n > 2 else ""
        return f"source({n})={src[:2]}{suffix}"
    if "added" in obs:
        return f"added={obs['added']}"
    if "removed" in obs:
        return f"removed={obs['removed']}"
    if "terminated" in obs:
        return "terminated"
    return json.dumps(obs, ensure_ascii=False)


def format_trajectory_history(trajectory) -> list[dict[str, Any]]:
    """Convert a Trajectory object into a list of history entries (for prompts)."""
    return [
        {"action": s.action.to_dict(), "observation": s.observation}
        for s in trajectory.steps
    ]
