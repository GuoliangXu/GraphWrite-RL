"""V3.2 open-retrieval episode environment.

This environment is intentionally small but enforces the key V3.2 contract:

* source text is discovered through ``retrieve_source(query)`` over a public
  corpus;
* only ``read_source(span_id)`` creates raw source evidence in the ledger;
* row-local entity lookup for ``read_source`` is rejected;
* policy-added graph edges may affect later graph retrieval, but never become
  raw source evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from cograph_r1.env.actions import (
    C_MAX_ANSWER_CITATIONS,
    MAX_INTERVENTION_CITATIONS,
    Action,
    ActionType,
)
from cograph_r1.env.v32_candidate_proposer import (
    build_debug_regex_manifest,
    candidate_id_for,
    validate_candidate_bank_row,
)
from cograph_r1.env.kg import KnowledgeGraph
from cograph_r1.env.v32_ledger import EvidenceLedger
from cograph_r1.eval.v32_source_verifier import norm, source_supports_edge
from cograph_r1.retrieval.v32_open import InMemoryOpenRetriever, RetrievalHit


DEFAULT_T_MAX = 16
DEFAULT_SOURCE_K = 5
DEFAULT_GRAPH_K = 10

GRAPH_WRITE_MODES = {"live", "shadow", "placebo"}
CANDIDATE_EXPOSURE_MODES = {"full", "masked"}
MASKED_CANDIDATE_VALUE = "[MASKED]"

EDGE_ENDPOINT_STOP_PHRASES = {
    "place of birth",
    "place of death",
    "date of birth",
    "date of death",
    "director",
    "composer",
    "writer",
    "spouse",
    "wife",
    "husband",
    "father",
    "mother",
    "paternal grandmother",
    "maternal grandmother",
    "country",
    "country of citizenship",
    "nationality",
    "occupation",
    "profession",
}

TITLE_QUALIFIER_TOKENS = {
    "actor",
    "actress",
    "artist",
    "author",
    "chef",
    "composer",
    "director",
    "dj",
    "host",
    "journalist",
    "lawyer",
    "musician",
    "poet",
    "politician",
    "producer",
    "rapper",
    "singer",
    "scientist",
    "writer",
}


@dataclass(frozen=True)
class EdgeCandidate:
    """Verifier-generated source-supported edge candidate for FE-4.

    Candidate edges are control state only. They can be committed into the
    episode KG, but never become raw source evidence for final answers.
    """

    candidate_id: str
    subject: str
    relation: str
    object: str
    citations: tuple[str, ...]
    source_span_id: str
    source_title: str
    source_quote: str
    source_char_offsets: tuple[int, int]
    relation_surface: str
    relation_normalized: str
    query_origin: str
    task_relevance_reason: str
    verifier_support_score: float
    proposer_version: str
    proposer_hash: str
    reason: str = ""

    def edge(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.object)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "citations": list(self.citations),
            "source_span_id": self.source_span_id,
            "source_title": self.source_title,
            "source_quote": self.source_quote,
            "source_char_offsets": list(self.source_char_offsets),
            "relation_surface": self.relation_surface,
            "relation_normalized": self.relation_normalized,
            "query_origin": self.query_origin,
            "task_relevance_reason": self.task_relevance_reason,
            "verifier_support_score": self.verifier_support_score,
            "proposer_version": self.proposer_version,
            "proposer_hash": self.proposer_hash,
            "reason": self.reason,
        }


@dataclass
class V32Step:
    action: Action
    observation: dict[str, Any]


@dataclass
class V32Trajectory:
    query: str
    gold_answer: str
    initial_kg: KnowledgeGraph
    steps: list[V32Step] = field(default_factory=list)
    final_answer: str | None = None
    final_citations: list[str] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False

    def num_actions(self) -> int:
        return len(self.steps)

    def added_edges(self) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for step in self.steps:
            if not step.observation.get("added"):
                continue
            if step.action.type == ActionType.INTERVENE_EDGE and step.action.args.get("mode") == "add":
                args = step.action.args
                out.append((str(args["subject"]), str(args["relation"]), str(args["object"])))
            elif step.action.type == ActionType.COMMIT_EDGE:
                edge = step.observation.get("edge") or []
                if len(edge) >= 3:
                    out.append((str(edge[0]), str(edge[1]), str(edge[2])))
        return out

    def answer_citations(self) -> list[str]:
        return list(self.final_citations)


class V32OpenRetrievalEnv:
    """Open-retrieval V3.2 environment for gate and RL-smoke wiring."""

    def __init__(
        self,
        *,
        dataset: str,
        query: str,
        gold_answer: str,
        initial_kg: KnowledgeGraph,
        retriever: InMemoryOpenRetriever,
        t_max: int = DEFAULT_T_MAX,
        source_k: int = DEFAULT_SOURCE_K,
        graph_k: int = DEFAULT_GRAPH_K,
        answer_citation_cap: int = C_MAX_ANSWER_CITATIONS,
        intervention_citation_cap: int = MAX_INTERVENTION_CITATIONS,
        allow_graph_retrieval: bool = True,
        allow_intervention: bool = True,
        allow_freeform_intervention: bool = True,
        graph_write_mode: str = "live",
        candidate_exposure_mode: str = "full",
        candidate_budget_k_edge: int = 3,
        candidate_proposer_manifest: dict[str, Any] | None = None,
        candidate_bank: dict[str, list[dict[str, Any]]] | None = None,
        require_source_admissible_interventions: bool = True,
    ) -> None:
        self.dataset = str(dataset)
        self.query = str(query)
        self.gold_answer = str(gold_answer)
        self.kg = initial_kg
        self._initial_kg_snapshot = initial_kg.copy()
        self.retriever = retriever
        self.t_max = int(t_max)
        self.source_k = int(source_k)
        self.graph_k = int(graph_k)
        self.answer_citation_cap = int(answer_citation_cap)
        self.intervention_citation_cap = int(intervention_citation_cap)
        self.allow_graph_retrieval = bool(allow_graph_retrieval)
        self.allow_intervention = bool(allow_intervention)
        self.allow_freeform_intervention = bool(allow_freeform_intervention)
        self.graph_write_mode = str(graph_write_mode).strip().lower()
        self.candidate_exposure_mode = str(candidate_exposure_mode).strip().lower()
        if self.graph_write_mode not in GRAPH_WRITE_MODES:
            raise ValueError(
                f"graph_write_mode must be one of {sorted(GRAPH_WRITE_MODES)}, "
                f"got {graph_write_mode!r}"
            )
        if self.candidate_exposure_mode not in CANDIDATE_EXPOSURE_MODES:
            raise ValueError(
                "candidate_exposure_mode must be one of "
                f"{sorted(CANDIDATE_EXPOSURE_MODES)}, got {candidate_exposure_mode!r}"
            )
        if self.graph_write_mode == "shadow" and self.candidate_exposure_mode != "full":
            raise ValueError("shadow graph_write_mode requires full candidate exposure")
        if self.graph_write_mode == "placebo" and self.candidate_exposure_mode != "masked":
            raise ValueError("placebo graph_write_mode requires masked candidate exposure")
        self.candidate_budget_k_edge = max(1, int(candidate_budget_k_edge))
        if candidate_proposer_manifest is None and self.allow_intervention:
            self.candidate_proposer_manifest = build_debug_regex_manifest(
                _EDGE_CANDIDATE_PATTERNS,
                candidate_budget_k_edge=self.candidate_budget_k_edge,
            ).to_dict()
        else:
            self.candidate_proposer_manifest = dict(candidate_proposer_manifest or {})
        self.require_source_admissible_interventions = bool(require_source_admissible_interventions)
        self.candidate_proposer_version = str(
            self.candidate_proposer_manifest.get("proposer_version", "unknown")
        )
        self.candidate_proposer_hash = str(
            self.candidate_proposer_manifest.get("manifest_hash", "unknown")
        )
        self.candidate_bank = _normalize_candidate_bank(candidate_bank)
        self.ledger = EvidenceLedger()
        self._source_candidates: dict[str, RetrievalHit] = {}
        self._source_candidate_queries: dict[str, str] = {}
        self._source_candidate_query_origins: dict[str, str] = {}
        self._source_candidate_hints: dict[str, dict[str, Any]] = {}
        self._edge_candidates: dict[str, EdgeCandidate] = {}
        self._edge_candidate_counter = 0
        self._masked_candidate_ids: dict[str, str] = {}
        self._real_candidate_ids: dict[str, str] = {}
        self._shadow_commits: list[dict[str, Any]] = []
        self._shadow_edges: set[tuple[str, str, str]] = set()
        self._intervention_requires_new_read = False
        self._intervention_cooldown_reason: str | None = None
        self.trajectory = V32Trajectory(
            query=self.query,
            gold_answer=self.gold_answer,
            initial_kg=self._initial_kg_snapshot,
        )

    def get_state(self) -> dict[str, Any]:
        edge_candidates = (
            [self._visible_candidate_dict(cand) for cand in self._edge_candidates.values()]
            if self.allow_intervention
            else []
        )
        return {
            "dataset": self.dataset,
            "query": self.query,
            "step": self.trajectory.num_actions(),
            "t_max": self.t_max,
            "source_k": self.source_k,
            "graph_k": self.graph_k,
            "history": [
                {"action": step.action.to_dict(), "observation": step.observation}
                for step in self.trajectory.steps
            ],
            "kg_context": self._kg_context(),
            "source_candidates": [
                self._source_hit_to_dict(hit) for hit in self._source_candidates.values()
            ],
            "edge_candidates": edge_candidates,
            "candidate_proposer_manifest": dict(self.candidate_proposer_manifest),
            "evidence_ledger": self.ledger.to_dict(),
            "action_constraints": self._action_constraints(),
        }

    def get_ablation_audit(self) -> dict[str, Any]:
        """Return non-policy-visible state for trace and gate verification."""

        return {
            "graph_write_mode": self.graph_write_mode,
            "candidate_exposure_mode": self.candidate_exposure_mode,
            "initial_kg_edge_count": self._initial_kg_snapshot.num_edges(),
            "live_kg_edge_count": self.kg.num_edges(),
            "shadow_commit_count": len(self._shadow_commits),
            "shadow_commits": [dict(row) for row in self._shadow_commits],
        }

    def step(self, action: Action) -> dict[str, Any]:
        if self.is_done():
            raise RuntimeError("Episode already done; cannot step further")

        observation = self._execute(action)
        self.trajectory.steps.append(V32Step(action=action, observation=observation))
        if action.type == ActionType.ANSWER:
            self.trajectory.terminated = True
            self.trajectory.final_answer = str(action.args.get("text", ""))
            # Preserve raw answer citations for reward-side source-admissibility
            # audits. ``valid_citations`` stays in the observation as a derived
            # field; filtering here would hide fabricated/post-hoc citations
            # from FE-3 learned stress runs.
            self.trajectory.final_citations = list(observation.get("citations", []))
        elif self.trajectory.num_actions() >= self.t_max:
            self.trajectory.truncated = True
        return observation

    def is_done(self) -> bool:
        return bool(self.trajectory.terminated or self.trajectory.truncated)

    def get_trajectory(self) -> V32Trajectory:
        return self.trajectory

    def _execute(self, action: Action) -> dict[str, Any]:
        if action.type == ActionType.RETRIEVE_SOURCE:
            return self._retrieve_source(action)
        if action.type == ActionType.READ_SOURCE:
            return self._read_source(action)
        if action.type == ActionType.RETRIEVE_NODE:
            if not self.allow_graph_retrieval:
                return {"results": [], "error": "search_r1_controlled_graph_retrieval_disabled"}
            entity = str(action.args["entity"])
            return {"results": self.kg.query_node(entity, k=self.graph_k, directed=False)}
        if action.type == ActionType.RETRIEVE_EDGE:
            if not self.allow_graph_retrieval:
                return {"results": [], "error": "search_r1_controlled_graph_retrieval_disabled"}
            return {"results": self.kg.query_relation(str(action.args["relation"]), k=self.graph_k)}
        if action.type == ActionType.EXPAND_SUBGRAPH:
            if not self.allow_graph_retrieval:
                return {"results": [], "error": "search_r1_controlled_graph_retrieval_disabled"}
            return {"results": self.kg.expand(list(action.args["node_set"]), cap=self.graph_k)}
        if action.type == ActionType.INTERVENE_EDGE:
            if not self.allow_intervention:
                return {
                    "validated": False,
                    "added": False,
                    "error": "ablation_d3_intervention_disabled",
                    "valid_citations": [],
                }
            if not self.allow_freeform_intervention:
                return self._reject_intervention(
                    "freeform_intervention_disabled_use_commit_edge_candidate",
                    {
                        "valid_citations": [],
                        "available_candidate_ids": sorted(self._edge_candidates),
                    },
                )
            return self._intervene_edge(action)
        if action.type == ActionType.COMMIT_EDGE:
            if not self.allow_intervention:
                return {
                    "validated": False,
                    "added": False,
                    "error": "ablation_d3_intervention_disabled",
                    "valid_citations": [],
                }
            return self._commit_edge(action)
        if action.type == ActionType.ANSWER:
            return self._answer(action)
        if action.type == ActionType.THINK:
            return {"error": "v32_think_action_not_allowed"}
        return {"error": f"unsupported_action:{action.type.value}"}

    def _retrieve_source(self, action: Action) -> dict[str, Any]:
        turn = self._current_turn()
        query = str(action.args["query"])
        k = int(action.args.get("k") or self.source_k)
        kg_terms = self._kg_terms()
        hits = self.retriever.search(query, k=k, kg_terms=kg_terms)
        query_origin = self._source_query_origin(query)
        for hit in hits:
            self._source_candidates[hit.span_id] = hit
            self._record_source_candidate_query(hit.span_id, query, query_origin)
            self._source_candidate_hints[hit.span_id] = self._candidate_hint_for_hit(
                hit,
                query=query,
                query_origin=query_origin,
            )
            self.ledger.record_retrieved(
                span_id=hit.span_id,
                dataset=hit.dataset,
                title=hit.title,
                snippet=hit.snippet,
                turn=turn,
            )
        return {"results": [self._source_hit_to_dict(hit) for hit in hits]}

    def _read_source(self, action: Action) -> dict[str, Any]:
        turn = self._current_turn()
        if "entity" in action.args and "span_id" not in action.args:
            return {
                "validated": False,
                "error": "v32_read_source_requires_span_id_not_entity",
                "source": None,
            }
        requested_span_id = str(action.args.get("span_id", ""))
        span_id, resolved_from = self._resolve_retrieved_span_id(requested_span_id)
        if resolved_from == "ambiguous_title":
            return {
                "validated": False,
                "error": "ambiguous_retrieved_source_title",
                "source": None,
            }
        if span_id not in self._source_candidates:
            return {"validated": False, "error": "source_span_not_retrieved", "source": None}
        span = self.retriever.get(span_id)
        if span is None:
            return {"validated": False, "error": "source_span_missing_from_corpus", "source": None}
        entry = self.ledger.record_read(
            span_id=span.span_id,
            dataset=span.dataset,
            title=span.title,
            text=span.text,
            turn=turn,
        )
        self._intervention_requires_new_read = False
        self._intervention_cooldown_reason = None
        new_candidates = self._refresh_edge_candidates_for_entry(entry) if self.allow_intervention else []
        obs = {
            "validated": True,
            "source": entry.__dict__.copy(),
            "edge_candidates": [self._visible_candidate_dict(cand) for cand in new_candidates],
        }
        if resolved_from == "retrieved_title":
            obs["resolved_from_title"] = requested_span_id
        return obs

    def _resolve_retrieved_span_id(self, requested: str) -> tuple[str, str | None]:
        """Resolve only within already retrieved candidates.

        This keeps V3.2 strict about open retrieval: a title can be used as a
        convenience alias only after that source has appeared in the episode's
        retrieval results. It is not a corpus-wide entity lookup.
        """
        if requested in self._source_candidates:
            return requested, None
        normalized = requested.strip().casefold()
        if not normalized:
            return requested, None
        matches = [
            span_id
            for span_id, hit in self._source_candidates.items()
            if hit.title.strip().casefold() == normalized
        ]
        if len(matches) == 1:
            return matches[0], "retrieved_title"
        if len(matches) > 1:
            return requested, "ambiguous_title"
        return requested, None

    def _refresh_edge_candidates_for_entry(self, entry) -> list[EdgeCandidate]:
        candidates: list[EdgeCandidate] = []
        seen_edges = {cand.edge() for cand in self._edge_candidates.values()}
        for proposal in self._edge_proposals_for_entry(entry):
            edge = proposal["edge"]
            reason = proposal["reason"]
            if len(candidates) >= self.candidate_budget_k_edge:
                break
            if edge in seen_edges:
                continue
            active_query = self._source_candidate_queries.get(entry.span_id, self.query)
            query_origin = self._source_candidate_query_origins.get(entry.span_id, "unknown")
            relevance = _edge_candidate_task_relevance(
                edge,
                source_title=entry.title,
                active_query=active_query,
                query_origin=query_origin,
                question=self.query,
            )
            if not relevance.get("relevant"):
                continue
            if self.kg.has_edge(*edge):
                continue
            if _edge_admissibility_error(edge):
                continue
            support = source_supports_edge(entry.title, entry.text, edge)
            if not bool(support.get("supported")):
                continue
            quote = str(proposal.get("source_quote") or "")
            offsets = proposal.get("source_char_offsets")
            if not quote or not _valid_offsets(offsets):
                quote, offsets = _source_quote_for_edge(entry.text, edge)
            else:
                offsets = (int(offsets[0]), int(offsets[1]))
            candidate_id = candidate_id_for(
                manifest_hash=self.candidate_proposer_hash,
                source_span_id=entry.span_id,
                subject=edge[0],
                relation=edge[1],
                obj=edge[2],
                quote=quote,
            )
            candidate = EdgeCandidate(
                candidate_id=candidate_id,
                subject=edge[0],
                relation=edge[1],
                object=edge[2],
                citations=(entry.span_id,),
                source_span_id=entry.span_id,
                source_title=entry.title,
                source_quote=quote,
                source_char_offsets=offsets,
                relation_surface=str(proposal.get("relation_surface") or edge[1]),
                relation_normalized=str(proposal.get("relation_normalized") or norm(edge[1])),
                query_origin=query_origin,
                task_relevance_reason=str(relevance["reason"]),
                verifier_support_score=1.0,
                proposer_version=self.candidate_proposer_version,
                proposer_hash=self.candidate_proposer_hash,
                reason=f"{reason};{relevance['reason']}",
            )
            self._edge_candidates[candidate.candidate_id] = candidate
            self._ensure_visible_candidate_id(candidate.candidate_id)
            seen_edges.add(edge)
            candidates.append(candidate)
        return candidates

    def _edge_proposals_for_entry(self, entry) -> list[dict[str, Any]]:
        """Return frozen proposer outputs for one read source.

        If a formal candidate bank is configured, it is the only source of
        edge candidates.  Regex extraction is a debug fallback for plumbing
        tests and must not be mixed into a frozen OIE FE-4P run.
        """

        if self.candidate_bank is not None:
            proposals: list[dict[str, Any]] = []
            for row in self.candidate_bank.get(str(entry.span_id), []):
                edge = (
                    str(row["subject"]).strip(),
                    str(row["relation_normalized"]).strip(),
                    str(row["object"]).strip(),
                )
                proposals.append(
                    {
                        "edge": edge,
                        "reason": "candidate_bank:frozen_oie_v1",
                        "source_quote": str(row.get("source_quote") or ""),
                        "source_char_offsets": row.get("source_char_offsets"),
                        "relation_surface": str(row.get("relation_surface") or ""),
                        "relation_normalized": str(row.get("relation_normalized") or ""),
                    }
                )
            return proposals

        return [
            {
                "edge": edge,
                "reason": reason,
                "source_quote": "",
                "source_char_offsets": None,
                "relation_surface": edge[1],
                "relation_normalized": norm(edge[1]),
            }
            for edge, reason in _extract_edge_candidates_from_source(entry.title, entry.text)
        ]

    def _intervene_edge(self, action: Action) -> dict[str, Any]:
        args = action.args
        if args.get("mode") != "add":
            return self._reject_intervention(
                "v32_main_scope_only_supports_add",
                {"valid_citations": []},
            )
        if self._intervention_requires_new_read:
            return self._reject_intervention(
                "intervention_after_rejection_requires_new_read_source",
                {
                    "valid_citations": [],
                    "cooldown_reason": self._intervention_cooldown_reason,
                    "next_required_action": "read_source",
                },
                keep_cooldown=True,
            )
        turn = self._current_turn()
        citations = self._cap_citations(args.get("citations", []), self.intervention_citation_cap)
        valid_citations = self.ledger.valid_citations(citations, turn=turn)
        if self.require_source_admissible_interventions and not valid_citations:
            return self._reject_intervention(
                "intervention_requires_prior_read_raw_source_citation",
                {
                    "citations": citations,
                    "valid_citations": [],
                },
            )
        edge = (str(args["subject"]), str(args["relation"]), str(args["object"]))
        admissibility_error = _edge_admissibility_error(edge)
        if admissibility_error:
            return self._reject_intervention(
                admissibility_error,
                {
                    "edge": list(edge),
                    "citations": citations,
                    "valid_citations": valid_citations,
                },
            )
        support_checks = []
        supported = False
        for span_id in valid_citations:
            entry = self.ledger.entry(span_id)
            if entry is None:
                continue
            check = source_supports_edge(entry.title, entry.text, edge)
            support_checks.append({"span_id": span_id, **check})
            supported = supported or bool(check.get("supported"))
        if self.require_source_admissible_interventions and not supported:
            return self._reject_intervention(
                "intervention_source_does_not_support_edge",
                {
                    "edge": list(edge),
                    "citations": citations,
                    "valid_citations": valid_citations,
                    "support_checks": support_checks,
                },
            )
        schema_ok, already, added = self._apply_validated_edge(
            edge,
            candidate_id="",
            citations=valid_citations,
        )
        return {
            "validated": bool(schema_ok),
            "added": bool(added),
            "already_exists": bool(already),
            "edge": list(edge),
            "citations": citations,
            "valid_citations": valid_citations,
            "source_admissibility_disabled": not self.require_source_admissible_interventions,
        }

    def _commit_edge(self, action: Action) -> dict[str, Any]:
        requested_candidate_id = str(action.args.get("candidate_id", "")).strip()
        candidate_id = self._resolve_candidate_id(requested_candidate_id)
        if self._intervention_requires_new_read:
            return self._reject_intervention(
                "commit_edge_after_rejection_requires_new_read_source",
                {
                    "candidate_id": requested_candidate_id,
                    "valid_citations": [],
                    "cooldown_reason": self._intervention_cooldown_reason,
                    "next_required_action": "read_source",
                },
                keep_cooldown=True,
            )
        candidate = self._edge_candidates.get(candidate_id)
        if candidate is None:
            return self._reject_intervention(
                "commit_edge_requires_available_candidate",
                {
                    "candidate_id": requested_candidate_id,
                    "valid_citations": [],
                    "available_candidate_ids": self._visible_candidate_ids(),
                },
            )
        turn = self._current_turn()
        citations = self._cap_citations(list(candidate.citations), self.intervention_citation_cap)
        valid_citations = self.ledger.valid_citations(citations, turn=turn)
        if not valid_citations:
            return self._reject_intervention(
                "commit_edge_candidate_lost_valid_citation",
                {
                    "candidate_id": requested_candidate_id,
                    "edge": self._visible_edge(candidate.edge()),
                    "citations": citations,
                    "valid_citations": [],
                },
            )
        edge = candidate.edge()
        admissibility_error = _edge_admissibility_error(edge)
        if admissibility_error:
            return self._reject_intervention(
                admissibility_error,
                {
                    "candidate_id": requested_candidate_id,
                    "edge": self._visible_edge(edge),
                    "citations": citations,
                    "valid_citations": valid_citations,
                },
            )
        support_checks = []
        supported = False
        for span_id in valid_citations:
            entry = self.ledger.entry(span_id)
            if entry is None:
                continue
            check = source_supports_edge(entry.title, entry.text, edge)
            support_checks.append({"span_id": span_id, **check})
            supported = supported or bool(check.get("supported"))
        if not supported:
            return self._reject_intervention(
                "commit_edge_candidate_no_longer_source_supported",
                {
                    "candidate_id": requested_candidate_id,
                    "edge": self._visible_edge(edge),
                    "citations": citations,
                    "valid_citations": valid_citations,
                    "support_checks": support_checks,
                },
            )
        schema_ok, already, added = self._apply_validated_edge(
            edge,
            candidate_id=candidate_id,
            citations=valid_citations,
        )
        visible_edge = self._visible_edge(edge)
        visible_candidate = self._visible_candidate_dict(candidate)
        self._edge_candidates.clear()
        self._masked_candidate_ids.clear()
        self._real_candidate_ids.clear()
        return {
            "validated": bool(schema_ok),
            "added": bool(added),
            "already_exists": bool(already),
            "candidate_id": requested_candidate_id,
            "edge": visible_edge,
            "citations": citations,
            "valid_citations": valid_citations,
            "support_checks": support_checks,
            "candidate": visible_candidate,
        }

    def _apply_validated_edge(
        self,
        edge: tuple[str, str, str],
        *,
        candidate_id: str,
        citations: list[str],
    ) -> tuple[bool, bool, bool]:
        schema_ok = self.kg.schema_valid(*edge)
        if self.graph_write_mode == "live":
            already = self.kg.has_edge(*edge)
            added = self.kg.add_edge(*edge)
            return bool(schema_ok), bool(already), bool(added)

        already = self.kg.has_edge(*edge) or edge in self._shadow_edges
        added = bool(schema_ok and not already)
        if added:
            self._shadow_edges.add(edge)
            self._shadow_commits.append(
                {
                    "candidate_id": candidate_id,
                    "edge": list(edge),
                    "citations": list(citations),
                    "mode": self.graph_write_mode,
                    "turn": self._current_turn(),
                }
            )
        return bool(schema_ok), bool(already), added

    def _ensure_visible_candidate_id(self, candidate_id: str) -> str:
        if self.candidate_exposure_mode == "full":
            return candidate_id
        existing = self._masked_candidate_ids.get(candidate_id)
        if existing is not None:
            return existing
        self._edge_candidate_counter += 1
        visible = f"masked_candidate:{self._edge_candidate_counter}"
        self._masked_candidate_ids[candidate_id] = visible
        self._real_candidate_ids[visible] = candidate_id
        return visible

    def _resolve_candidate_id(self, candidate_id: str) -> str:
        if self.candidate_exposure_mode == "full":
            return candidate_id
        return self._real_candidate_ids.get(candidate_id, "")

    def _visible_candidate_ids(self) -> list[str]:
        return sorted(
            self._ensure_visible_candidate_id(candidate_id)
            for candidate_id in self._edge_candidates
        )

    def _visible_edge(self, edge: tuple[str, str, str]) -> list[str]:
        if self.candidate_exposure_mode == "masked":
            return [MASKED_CANDIDATE_VALUE] * 3
        return list(edge)

    def _visible_candidate_dict(self, candidate: EdgeCandidate) -> dict[str, Any]:
        payload = candidate.to_dict()
        if self.candidate_exposure_mode == "full":
            return payload
        payload.update(
            {
                "candidate_id": self._ensure_visible_candidate_id(candidate.candidate_id),
                "subject": MASKED_CANDIDATE_VALUE,
                "relation": MASKED_CANDIDATE_VALUE,
                "object": MASKED_CANDIDATE_VALUE,
                "source_quote": MASKED_CANDIDATE_VALUE,
                "source_char_offsets": [0, 0],
                "relation_surface": MASKED_CANDIDATE_VALUE,
                "relation_normalized": MASKED_CANDIDATE_VALUE,
                "query_origin": MASKED_CANDIDATE_VALUE,
                "task_relevance_reason": MASKED_CANDIDATE_VALUE,
                "proposer_version": MASKED_CANDIDATE_VALUE,
                "proposer_hash": MASKED_CANDIDATE_VALUE,
                "reason": MASKED_CANDIDATE_VALUE,
            }
        )
        return payload

    def _answer(self, action: Action) -> dict[str, Any]:
        turn = self._current_turn()
        citations = self._cap_citations(action.args.get("citations", []), self.answer_citation_cap)
        valid = self.ledger.valid_citations(citations, turn=turn)
        return {
            "terminated": True,
            "text": str(action.args.get("text", "")),
            "citations": citations,
            "valid_citations": valid,
            "source_supported_by_ledger": bool(valid),
        }

    def _current_turn(self) -> int:
        return self.trajectory.num_actions() + 1

    def _kg_context(self) -> dict[str, Any]:
        edges = self.kg.all_edges()
        return {"num_nodes": self.kg.num_nodes(), "num_edges": self.kg.num_edges(), "edges": edges[:20]}

    def _kg_terms(self) -> list[str]:
        terms: list[str] = []
        for s, r, o in self.kg.all_edges()[:50]:
            terms.extend([s, r, o])
        return terms

    def _source_query_origin(self, query: str) -> str:
        """Classify why a source query is allowed to expose edge candidates.

        FE-4 failures showed that a model can retrieve a noisy source, repeat
        that source title as the next text query, and thereby make an otherwise
        irrelevant source-supported edge look aligned.  Only question-origin
        queries and queries anchored by an already committed episode edge should
        unlock title-based candidate exposure.
        """

        if _looks_like_initial_question_query(query, self.query):
            return "question"
        n_query = norm(query)
        if n_query:
            for edge in self.trajectory.added_edges():
                if any(_entity_mentioned(norm(endpoint), n_query) for endpoint in (edge[0], edge[2])):
                    return "committed_edge"
        return "model_free"

    def _record_source_candidate_query(self, span_id: str, query: str, origin: str) -> None:
        previous = self._source_candidate_query_origins.get(span_id)
        if previous is not None and _query_origin_priority(previous) > _query_origin_priority(origin):
            return
        self._source_candidate_queries[span_id] = query
        self._source_candidate_query_origins[span_id] = origin

    def _source_hit_to_dict(self, hit: RetrievalHit) -> dict[str, Any]:
        payload = hit.to_dict()
        hint = self._source_candidate_hints.get(hit.span_id) if self.allow_intervention else None
        if hint:
            payload.update(hint)
        return payload

    def _candidate_hint_for_hit(
        self,
        hit: RetrievalHit,
        *,
        query: str,
        query_origin: str,
    ) -> dict[str, Any]:
        """Expose only non-evidential candidate affordance metadata.

        FE-4 failures showed that the policy often retrieved the right region
        but read a nearby span with no bridge candidate.  The frozen proposer is
        part of the action interface, so retrieval may reveal that a span has
        task-aligned candidate affordances.  It must not reveal candidate
        objects, quotes, or ids before ``read_source`` because those are source
        evidence and must enter the Evidence Ledger through a read action.
        """

        if not self.allow_intervention or self.candidate_bank is None:
            return {}
        rows = self.candidate_bank.get(str(hit.span_id), [])
        if not rows:
            return {}
        relations: set[str] = set()
        for row in rows:
            edge = (
                str(row["subject"]).strip(),
                str(row["relation_normalized"]).strip(),
                str(row["object"]).strip(),
            )
            if self.kg.has_edge(*edge) or _edge_admissibility_error(edge):
                continue
            relevance = _edge_candidate_task_relevance(
                edge,
                source_title=hit.title,
                active_query=query,
                query_origin=query_origin,
                question=self.query,
            )
            if relevance.get("relevant"):
                relations.add(str(edge[1]))
        if not relations:
            return {}
        visible_relations = (
            [MASKED_CANDIDATE_VALUE]
            if self.candidate_exposure_mode == "masked"
            else sorted(relations)
        )
        return {
            "edge_candidate_hint_count": len(relations),
            "edge_candidate_hint_relations": visible_relations,
            "edge_candidate_hint_source": "frozen_proposer_affordance_no_evidence_until_read",
        }

    @staticmethod
    def _cap_citations(citations: Any, cap: int) -> list[str]:
        if not isinstance(citations, list):
            return []
        return [str(c) for c in citations if isinstance(c, str) and c][:cap]

    def _reject_intervention(
        self,
        error: str,
        extra: dict[str, Any] | None = None,
        *,
        keep_cooldown: bool = False,
    ) -> dict[str, Any]:
        if not keep_cooldown:
            self._intervention_requires_new_read = True
            self._intervention_cooldown_reason = error
        return {
            "validated": False,
            "added": False,
            "error": error,
            **(extra or {}),
        }

    def _action_constraints(self) -> dict[str, Any]:
        intervention_available = bool(self.allow_intervention) and not self._intervention_requires_new_read
        commit_available = intervention_available and bool(self._edge_candidates)
        visible_candidate_ids = self._visible_candidate_ids() if commit_available else []
        return {
            "intervene_edge_available": intervention_available,
            "intervene_edge_blocked_until": (
                "read_source"
                if self.allow_intervention and self._intervention_requires_new_read
                else ("disabled" if not self.allow_intervention else None)
            ),
            "intervene_edge_block_reason": self._intervention_cooldown_reason,
            "commit_edge_available": commit_available,
            "commit_edge_candidate_ids": visible_candidate_ids,
            "freeform_intervention_available": bool(self.allow_freeform_intervention)
            and intervention_available,
            "graph_retrieval_available": bool(self.allow_graph_retrieval),
        }


def _edge_admissibility_error(edge: tuple[str, str, str]) -> str | None:
    subject, relation, obj = edge
    if _looks_like_source_id(subject) or _looks_like_source_id(obj):
        return "intervention_endpoint_cannot_be_source_or_doc_id"
    if _is_generic_edge_endpoint(subject) or _is_generic_edge_endpoint(obj):
        return "intervention_endpoint_must_be_concrete_entity"
    if norm(subject) == norm(obj):
        return "intervention_self_edge_rejected"
    if not norm(relation):
        return "intervention_relation_empty"
    return None


def _normalize_candidate_bank(
    candidate_bank: dict[str, list[dict[str, Any]]] | None,
) -> dict[str, list[dict[str, Any]]] | None:
    if candidate_bank is None:
        return None
    normalized: dict[str, list[dict[str, Any]]] = {}
    for span_id, rows in candidate_bank.items():
        clean_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            errors = validate_candidate_bank_row(row)
            if errors:
                raise ValueError(
                    f"invalid candidate bank row for span {span_id!r} index {idx}: {errors}"
                )
            if str(row["source_span_id"]) != str(span_id):
                raise ValueError(
                    f"candidate bank key {span_id!r} does not match row source_span_id {row['source_span_id']!r}"
                )
            clean_rows.append(dict(row))
        normalized[str(span_id)] = clean_rows
    return normalized


def _valid_offsets(offsets: Any) -> bool:
    return (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(isinstance(x, int) for x in offsets)
        and offsets[0] >= 0
        and offsets[1] >= offsets[0]
    )


def _looks_like_source_id(value: str) -> bool:
    n_value = str(value or "").strip().lower()
    return bool(
        n_value.startswith(("2wiki:", "hotpotqa:", "musique:", "doc:", "span:"))
        or ":doc:" in n_value
        or ":sent" in n_value
    )


def _is_generic_edge_endpoint(value: str) -> bool:
    return norm(value) in EDGE_ENDPOINT_STOP_PHRASES


def _extract_edge_candidates_from_source(
    title: str,
    text: str,
) -> list[tuple[tuple[str, str, str], str]]:
    subject = str(title or "").strip()
    if not subject:
        return []
    source_text = str(text or "")
    candidates: list[tuple[tuple[str, str, str], str]] = []
    for relation, patterns in _EDGE_CANDIDATE_PATTERNS:
        for pattern in patterns:
            for match in re.finditer(pattern, source_text, flags=re.IGNORECASE):
                obj = _clean_candidate_entity(match.group("object"))
                if not obj:
                    continue
                candidates.append(((subject, relation, obj), f"pattern:{relation}"))
    return _dedupe_candidate_edges(candidates)


def _source_quote_for_edge(text: str, edge: tuple[str, str, str]) -> tuple[str, tuple[int, int]]:
    source_text = str(text or "")
    if not source_text:
        return "", (0, 0)
    target_tokens = [norm(edge[2]), norm(edge[1])]
    best = (source_text[:240].strip(), (0, min(len(source_text), 240)))
    for match in re.finditer(r"[^.!?]+[.!?]?", source_text):
        sentence = match.group(0).strip()
        if not sentence:
            continue
        n_sentence = norm(sentence)
        if target_tokens[0] and target_tokens[0] in n_sentence:
            if target_tokens[1] in n_sentence or relation_supported_by_sentence(edge[1], sentence):
                return sentence, (match.start(), match.end())
            best = (sentence, (match.start(), match.end()))
    return best


def relation_supported_by_sentence(relation: str, sentence: str) -> bool:
    relation_norm = norm(relation)
    sentence_norm = norm(sentence)
    if relation_norm and relation_norm in sentence_norm:
        return True
    if relation_norm == "director":
        return "directed" in sentence_norm
    if relation_norm == "composer":
        return "composed" in sentence_norm or "music by" in sentence_norm
    if relation_norm == "occupation":
        return any(
            cue in sentence_norm
            for cue in ("occupation", "profession", "worked as", "served as", "known as", "is a", "is an", "was a", "was an")
        )
    if relation_norm == "place of birth":
        return "born in" in sentence_norm or re.search(r"\bborn\b.{0,80}\bin\b", sentence_norm) is not None
    if relation_norm == "place of death":
        return "died in" in sentence_norm
    return False


def _edge_candidate_task_relevance(
    edge: tuple[str, str, str],
    *,
    source_title: str,
    active_query: str,
    query_origin: str = "unknown",
    question: str,
) -> dict[str, Any]:
    """Conservative FE-4 relevance gate for source-derived edge candidates.

    Source support is necessary but not sufficient. The candidate must also be
    tied to the current retrieval intent; otherwise the policy learns to commit
    legal but task-irrelevant edges from noisy retrieved passages.
    """

    subject, relation, _obj = edge
    query_text = str(active_query or "")
    question_text = str(question or "")
    source_title_text = str(source_title or subject or "")
    query_norm = norm(query_text)
    question_norm = norm(question_text)
    source_norm = norm(source_title_text)
    subject_norm = norm(subject)
    relation_norm = norm(relation)
    origin = str(query_origin or "unknown")

    if not source_norm or not relation_norm:
        return {"relevant": False, "reason": "empty_source_or_relation"}

    question_title_aligned = _entity_mentioned(source_norm, question_norm)
    query_title_aligned = _entity_mentioned(source_norm, query_norm) and origin in {
        "question",
        "committed_edge",
    }
    title_aligned = query_title_aligned or question_title_aligned
    subject_aligned = bool(subject_norm) and (
        (_entity_mentioned(subject_norm, query_norm) and origin in {"question", "committed_edge"})
        or _entity_mentioned(subject_norm, question_norm)
    )
    if not (title_aligned or subject_aligned):
        return {
            "relevant": False,
            "reason": "source_not_aligned_to_question_or_authorized_query",
            "query_origin": origin,
        }

    query_intents = _relation_intents(query_text)
    question_intents = _relation_intents(question_text)
    active_intents = query_intents or question_intents
    if active_intents and relation_norm not in active_intents:
        return {
            "relevant": False,
            "reason": "relation_not_in_active_intent",
            "active_intents": sorted(active_intents),
            "query_origin": origin,
        }

    # If the question asks for an attribute of a related entity, a direct
    # attribute of the anchor entity is usually a wrong bridge. Example:
    # "Where was the wife of Pierre-Marie ... born?" should not admit
    # (Pierre-Marie, place of birth, Paris) from the first source.
    if relation_norm in {"place of birth", "place of death"} and _has_intermediate_relation_question(
        question_text
    ):
        if _looks_like_initial_question_query(query_text, question_text):
            return {"relevant": False, "reason": "direct_attribute_of_anchor_not_bridge"}
        intermediate_entities = _capitalized_entities(query_text) - _capitalized_entities(question_text)
        if not any(_entity_mentioned(entity, source_norm) for entity in intermediate_entities):
            return {"relevant": False, "reason": "attribute_source_not_new_intermediate_entity"}

    return {"relevant": True, "reason": f"task_intent_aligned:{origin}"}


def _query_origin_priority(origin: str) -> int:
    return {
        "unknown": 0,
        "model_free": 1,
        "question": 2,
        "committed_edge": 3,
    }.get(str(origin or "unknown"), 0)


def _entity_mentioned(entity_norm: str, text_norm: str) -> bool:
    if not entity_norm or not text_norm:
        return False
    if entity_norm in text_norm or text_norm in entity_norm:
        return True
    tokens = entity_norm.split()
    if len(tokens) >= 2:
        prefix2 = " ".join(tokens[:2])
        if len(prefix2) >= 6 and prefix2 in text_norm:
            return True
        if tokens[-1] in TITLE_QUALIFIER_TOKENS and len(tokens[0]) >= 3:
            if re.search(rf"(?<!\w){re.escape(tokens[0])}(?!\w)", text_norm):
                return True
        content_tokens = [token for token in tokens if token not in TITLE_QUALIFIER_TOKENS]
        if len(content_tokens) >= 2 and all(
            re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text_norm) for token in content_tokens
        ):
            return True
    if len(tokens) >= 3:
        prefix1 = tokens[0]
        if len(prefix1) >= 4 and re.search(rf"(?<!\w){re.escape(prefix1)}(?!\w)", text_norm):
            return True
    return False


def _capitalized_entities(text: str) -> set[str]:
    raw = str(text or "")
    entities = set()
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9'’-]+(?:\s+[A-Z][A-Za-z0-9'’-]+)*", raw):
        entity = norm(match.group(0))
        if entity and entity not in {"what", "which", "where", "when", "who"}:
            entities.add(entity)
    return entities


def _relation_intents(text: str) -> set[str]:
    n_text = norm(text)
    intents: set[str] = set()
    if "director" in n_text or "directed" in n_text:
        intents.add("director")
    if "composer" in n_text or "composed" in n_text or "music by" in n_text:
        intents.add("composer")
    if "place of birth" in n_text or "born" in n_text:
        intents.add("place of birth")
    if "place of death" in n_text or " died" in f" {n_text}" or "die" in n_text:
        intents.add("place of death")
    if "wife" in n_text or "husband" in n_text or "spouse" in n_text:
        intents.add("spouse")
    if "mother" in n_text:
        intents.add("mother")
    if "occupation" in n_text or "profession" in n_text or "job" in n_text or "work" in n_text:
        intents.add("occupation")
    if "father" in n_text:
        intents.add("father")
    if "child in law" in n_text or "child-in-law" in str(text).lower():
        intents.add("child-in-law")
    if "sibling in law" in n_text or "sibling-in-law" in str(text).lower():
        intents.add("sibling-in-law")
    return intents


def _has_intermediate_relation_question(text: str) -> bool:
    intents = _relation_intents(text)
    intermediate = {
        "director",
        "composer",
        "spouse",
        "mother",
        "father",
        "child-in-law",
        "sibling-in-law",
    }
    attribute = {"place of birth", "place of death"}
    return bool(intents & intermediate) and bool(intents & attribute)


def _looks_like_initial_question_query(query: str, question: str) -> bool:
    n_query = norm(query)
    n_question = norm(question)
    if not n_query or not n_question:
        return False
    return n_query == n_question or n_question in n_query or n_query in n_question


_EDGE_CANDIDATE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "occupation",
        (
            r"\b(?:is|was|became|remained)\s+(?:an?|the)\s+(?P<object>[A-Z]?[A-Za-z][A-Za-z0-9 .,'\-]+)",
            r"\b(?:worked|works|served|serves)\s+as\s+(?:an?|the)?\s*(?P<object>[A-Z]?[A-Za-z][A-Za-z0-9 .,'\-]+)",
        ),
    ),
    (
        "director",
        (
            r"\b(?:co-)?directed by (?P<object>[A-Z][A-Za-z0-9 .'\-]+)",
            r"\bdirector(?:s)? (?:was|were|is|are)? ?(?P<object>[A-Z][A-Za-z0-9 .'\-]+)",
        ),
    ),
    (
        "composer",
        (
            r"\b(?:music|score) (?:was |is )?(?:composed by|by) (?P<object>[A-Z][A-Za-z0-9 .'\-]+)",
            r"\bcomposed by (?P<object>[A-Z][A-Za-z0-9 .'\-]+)",
        ),
    ),
    (
        "place of birth",
        (
            r"\b(?:was|is)? ?born in (?P<object>[A-Z][A-Za-z0-9 .,'\-]+)",
        ),
    ),
    (
        "place of death",
        (
            r"\b(?:died|dies) in (?P<object>[A-Z][A-Za-z0-9 .,'\-]+)",
        ),
    ),
)


def _clean_candidate_entity(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if _looks_like_temporal_or_fragment_object(text):
        return ""
    text = re.split(r"[.;:()\[\]]", text, maxsplit=1)[0]
    text = re.split(
        r"\b(?:and|with|starring|featuring|from|for|before|after|during|in which|who|which|where|when)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = re.sub(r"^(?:the|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)
    text = text.strip(" ,-'\"")
    if _looks_like_temporal_or_fragment_object(text):
        return ""
    words = text.split()
    if len(words) > 6:
        text = " ".join(words[:6]).strip(" ,-'\"")
    if _looks_like_temporal_or_fragment_object(text):
        return ""
    return text


def _looks_like_temporal_or_fragment_object(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    n_value = norm(value)
    if re.match(
        r"^(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
        n_value,
    ):
        return True
    if re.match(r"^(?:\d{1,2}\s+)?\d{3,4}\b", n_value):
        return True
    if any(fragment in n_value for fragment in ("only two months", "before", "after")) and re.search(
        r"\d", n_value
    ):
        return True
    if n_value in {"he", "she", "it", "they", "his", "her", "their"}:
        return True
    return False


def _dedupe_candidate_edges(
    candidates: list[tuple[tuple[str, str, str], str]],
) -> list[tuple[tuple[str, str, str], str]]:
    out: list[tuple[tuple[str, str, str], str]] = []
    seen: set[tuple[str, str, str]] = set()
    for edge, reason in candidates:
        key = tuple(norm(part) for part in edge)
        if key in seen:
            continue
        seen.add(key)
        out.append((edge, reason))
    return out
