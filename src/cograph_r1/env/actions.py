"""V3.1 action schema and validation for CoGraph-R1.

Defines the unified action space:
    Retrieval: retrieve_node, retrieve_edge, expand_subgraph, retrieve_source
    Reasoning: think, answer
    Source reading: read_source
    KG intervention: intervene_edge
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    """Action space."""

    # Retrieval
    RETRIEVE_NODE = "retrieve_node"
    RETRIEVE_EDGE = "retrieve_edge"
    EXPAND_SUBGRAPH = "expand_subgraph"
    RETRIEVE_SOURCE = "retrieve_source"

    # Reasoning
    THINK = "think"
    ANSWER = "answer"

    INTERVENE_EDGE = "intervene_edge"
    COMMIT_EDGE = "commit_edge"

    # Provenance:
    # - V3.1 accepts read_source(entity) over row-local support facts.
    # - V3.2 accepts read_source(span_id) after retrieve_source(query) over a
    #   public source corpus. V3.2 envs should reject free-form entity reads.
    # Source spans are evidence; added edges are not evidence by themselves.
    READ_SOURCE = "read_source"


# Required argument keys per action type
ACTION_REQUIRED_ARGS: dict[ActionType, set[str]] = {
    ActionType.RETRIEVE_NODE: {"entity"},
    ActionType.RETRIEVE_EDGE: {"relation"},
    ActionType.EXPAND_SUBGRAPH: {"node_set"},
    ActionType.RETRIEVE_SOURCE: {"query"},
    ActionType.THINK: {"content"},
    ActionType.ANSWER: {"text", "citations"},
    ActionType.INTERVENE_EDGE: {"mode", "subject", "relation", "object", "citations"},
    ActionType.COMMIT_EDGE: {"candidate_id"},
    # V3.1 uses {"entity": ...}; V3.2 uses {"span_id": ...}. The detailed
    # alternative-key validation is below.
    ActionType.READ_SOURCE: set(),
}

C_MAX_ANSWER_CITATIONS = 5
MAX_INTERVENTION_CITATIONS = 2
INTERVENTION_MODES = {"add", "distrust", "downweight"}


@dataclass
class Action:
    """A single agent action.

    Attributes:
        type: One of the V3.1 action types.
        args: Action arguments (e.g., {"entity": "Tesla"} for retrieve_node).
        raw: Original raw string the LLM output (for debugging).
    """

    type: ActionType
    args: dict[str, Any] = field(default_factory=dict)
    raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.value, **self.args}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Action | None":
        """Construct an Action from a parsed dict. Returns None if invalid."""
        type_str = data.get("type")
        if type_str is None:
            return None
        try:
            atype = ActionType(type_str)
        except ValueError:
            return None
        args = {k: v for k, v in data.items() if k != "type"}
        if not validate_action_format(atype, args):
            return None
        return cls(type=atype, args=args)


def _loads_or_none(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None


def parse_action(raw: str) -> Action | None:
    """Parse an LLM-generated action string (expected JSON) into an Action.

    Robust to trailing chat special tokens (e.g. ``<|im_end|>``) and to surrounding
    prose: if the whole string is not valid JSON, the first ``{...}`` object is tried.
    Returns None if parsing or validation fails.
    """
    raw = raw.strip()
    # Strip leading/trailing tag delimiters if present
    if raw.startswith("<|action|>"):
        raw = raw[len("<|action|>"):]
    if raw.endswith("<|/action|>"):
        raw = raw[: -len("<|/action|>")]
    # Strip common chat special tokens the model appends (e.g. Qwen's <|im_end|>),
    # which otherwise break json.loads on an otherwise-valid action.
    for _tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
        raw = raw.replace(_tok, "")
    raw = raw.strip()

    data = _loads_or_none(raw)
    if data is None:
        # Fall back: pull the first {...} JSON object out of surrounding prose.
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = _loads_or_none(m.group(0)) if m else None

    if not isinstance(data, dict):
        return None

    type_str = data.get("type")
    if type_str is None:
        return None

    try:
        atype = ActionType(type_str)
    except ValueError:
        return None

    args = {k: v for k, v in data.items() if k != "type"}

    if not validate_action_format(atype, args):
        return None

    return Action(type=atype, args=args, raw=raw)


def validate_action_format(atype: ActionType, args: dict[str, Any]) -> bool:
    """Check that args contain all required keys with reasonable types."""
    required = ACTION_REQUIRED_ARGS[atype]
    if not required.issubset(args.keys()):
        return False

    # Type checks
    if atype == ActionType.RETRIEVE_NODE:
        return isinstance(args["entity"], str) and bool(args["entity"])
    if atype == ActionType.RETRIEVE_SOURCE:
        if not isinstance(args["query"], str) or not args["query"].strip():
            return False
        if "k" in args and (
            not isinstance(args["k"], int) or isinstance(args["k"], bool) or args["k"] <= 0
        ):
            return False
        return True
    if atype == ActionType.READ_SOURCE:
        entity = args.get("entity")
        span_id = args.get("span_id")
        entity_ok = isinstance(entity, str) and bool(entity.strip())
        span_ok = isinstance(span_id, str) and bool(span_id.strip())
        return entity_ok or span_ok
    if atype == ActionType.RETRIEVE_EDGE:
        return isinstance(args["relation"], str) and bool(args["relation"])
    if atype == ActionType.EXPAND_SUBGRAPH:
        return isinstance(args["node_set"], list) and all(
            isinstance(n, str) for n in args["node_set"]
        )
    if atype == ActionType.THINK:
        return isinstance(args["content"], str)
    if atype == ActionType.ANSWER:
        if not isinstance(args.get("text"), str):
            return False
        citations = args.get("citations", [])
        return (
            isinstance(citations, list)
            and len(citations) <= C_MAX_ANSWER_CITATIONS
            and all(isinstance(c, str) and c for c in citations)
        )
    if atype == ActionType.INTERVENE_EDGE:
        citations = args.get("citations")
        return (
            args.get("mode") in INTERVENTION_MODES
            and all(isinstance(args[k], str) and bool(args[k]) for k in ("subject", "relation", "object"))
            and isinstance(citations, list)
            and len(citations) <= MAX_INTERVENTION_CITATIONS
            and all(isinstance(c, str) and c for c in citations)
            and (
                "weight" not in args
                or isinstance(args["weight"], (int, float))
            )
        )
    if atype == ActionType.COMMIT_EDGE:
        return isinstance(args["candidate_id"], str) and bool(args["candidate_id"].strip())
    return False
