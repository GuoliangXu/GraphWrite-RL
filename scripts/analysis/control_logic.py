"""Pure control interventions for the frozen rebuttal evaluation."""
from __future__ import annotations

import hashlib
import json


def filter_candidate_bank(bank, *, episode_key, drop_rate, mask_seed):
    """Return a new bank view; never mutate rows or fall back to extraction."""
    if bank is None:
        raise ValueError("A frozen candidate bank is required, including at 100% deletion")
    total = sum(len(rows) for rows in bank.values())
    if drop_rate == 0:
        return bank, {"bank_candidates": total, "kept_candidates": total}
    if drop_rate == 1:
        return {}, {"bank_candidates": total, "kept_candidates": 0}
    kept = {}
    threshold = int(drop_rate * (1 << 64))
    for source_id, rows in bank.items():
        selected = []
        for row in rows:
            key = [mask_seed, episode_key, str(source_id), str(row.get("subject", "")),
                   str(row.get("relation_normalized", row.get("relation", ""))),
                   str(row.get("object", ""))]
            digest = hashlib.sha256(json.dumps(key, ensure_ascii=False,
                                              separators=(",", ":")).encode()).digest()
            if int.from_bytes(digest[:8], "big") >= threshold:
                selected.append(row)
        if selected:
            kept[source_id] = selected
    return kept, {"bank_candidates": total,
                  "kept_candidates": sum(len(rows) for rows in kept.values())}


class WriteUseController:
    """Write the first new eligible edge after READ, then query its subject."""
    def __init__(self):
        self.pending_subject = None
        self.committed_edges = set()

    def next_action(self, state):
        remaining = int(state["t_max"]) - int(state["step"])
        if self.pending_subject is not None:
            subject, self.pending_subject = self.pending_subject, None
            if remaining < 2:
                raise RuntimeError("Forced WRITE did not reserve USE and ANSWER slots")
            return {"type": "retrieve_node", "entity": subject}
        history = state.get("history", [])
        if remaining < 3 or not history:
            return None
        last = history[-1]
        if last["action"].get("type") != "read_source":
            return None
        observation = last["observation"]
        if not observation.get("validated"):
            return None
        # Only candidates newly exposed by this read are eligible for forcing.
        for candidate in observation.get("edge_candidates", []):
            edge = tuple(str(candidate[k]) for k in ("subject", "relation", "object"))
            if edge not in self.committed_edges:
                return {"type": "commit_edge", "candidate_id": candidate["candidate_id"]}
        return None

    def observe(self, action, observation, *, forced):
        edge = observation.get("edge") or []
        if action.get("type") == "commit_edge" and observation.get("validated"):
            if len(edge) == 3 and (observation.get("added") or observation.get("already_exists")):
                self.committed_edges.add(tuple(str(x) for x in edge))
                if forced:
                    self.pending_subject = str(edge[0])
