"""BaseGraphEnvironment: the multi-turn environment for GraphWrite-RL agent.

Each Step in a Trajectory consists of (action, observation). The agent acts;
the environment returns observations and updates KG state. Termination is by
either a GraphWrite-RL `answer(text, citations)` action or hitting T_max steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from graphwrite_rl.environment.actions import (
    C_MAX_ANSWER_CITATIONS,
    MAX_INTERVENTION_CITATIONS,
    Action,
    ActionType,
)
from graphwrite_rl.environment.graph import KnowledgeGraph


# Defaults; can be overridden by config
DEFAULT_T_MAX = 16
DEFAULT_RETRIEVE_K = 10
DEFAULT_EXPAND_K_HOP = 2
DEFAULT_EXPAND_CAP = 50


@dataclass
class Step:
    """One (action, observation) pair in a trajectory."""

    action: Action
    observation: dict[str, Any]


@dataclass
class Trajectory:
    """Container for a full episode trajectory."""

    query: str
    gold_answer: str
    gold_facts: list[str]
    initial_kg: KnowledgeGraph
    steps: list[Step] = field(default_factory=list)
    final_answer: Optional[str] = None
    final_citations: list[str] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False  # hit T_max without answering

    def num_actions(self) -> int:
        return len(self.steps)

    def actions(self) -> list[Action]:
        return [s.action for s in self.steps]

    def added_edges(self) -> list[tuple[str, str, str]]:
        """Return list of edges actually added by GraphWrite-RL intervention actions."""
        out = []
        for s in self.steps:
            if (
                s.action.type == ActionType.INTERVENE_EDGE
                and s.action.args.get("mode") == "add"
                and s.observation.get("added", False)
            ):
                args = s.action.args
                out.append((args["subject"], args["relation"], args["object"]))
        return out

    def answer_citations(self) -> list[str]:
        """Return the citations attached to the final answer action, if any."""

        return list(self.final_citations)


class BaseGraphEnvironment:
    """Multi-turn environment wrapping a mutable KG.

    Lifecycle:
        env = BaseGraphEnvironment(query, gold_answer, gold_facts, initial_kg)
        while not env.is_done():
            action = agent.act(env.get_state())
            obs = env.step(action)
        trajectory = env.get_trajectory()
    """

    def __init__(
        self,
        query: str,
        gold_answer: str,
        gold_facts: list[str],
        initial_kg: KnowledgeGraph,
        t_max: int = DEFAULT_T_MAX,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        expand_k_hop: int = DEFAULT_EXPAND_K_HOP,
        expand_cap: int = DEFAULT_EXPAND_CAP,
        undirected_retrieve: bool = False,
        constrained_candidates: str = "off",
        candidate_list: Optional[list[str]] = None,
        answer_citation_cap: int = C_MAX_ANSWER_CITATIONS,
        intervention_citation_cap: int = MAX_INTERVENTION_CITATIONS,
        downweight_inactive_threshold: float = 0.5,
    ):
        """
        Args:
            query: Natural-language question.
            gold_answer: Ground-truth answer (for reward computation).
            gold_facts: List of supporting fact strings (for Recall@k).
            initial_kg: KG to start with. Will be modified in-place by intervention actions.
                **Pass a copy if you don't want to mutate the original.**
            t_max: Maximum trajectory length.
            retrieve_k: Top-K for retrieve_node / retrieve_edge.
            expand_k_hop: Hops for expand_subgraph.
            expand_cap: Max edges returned by expand_subgraph.
        """
        self.query = query
        self.gold_answer = gold_answer
        self.gold_facts = gold_facts
        self.kg = initial_kg  # NOTE: caller's responsibility to pass a copy if needed
        self._initial_kg_snapshot = initial_kg.copy()  # for trajectory record

        self.t_max = t_max
        self.retrieve_k = retrieve_k
        self.expand_k_hop = expand_k_hop
        self.expand_cap = expand_cap
        self.undirected_retrieve = undirected_retrieve  # real-IE: retrieve_node returns in+out edges
        self.constrained_candidates = constrained_candidates  # off|observed|qreach|anchor_top1|topk_list|topk_id
        # topk_list: a PRECOMPUTED ranked candidate set (offline UNION(relation+prox, prox+source)).
        # Presented to the model in the prompt with stable IDs; read_source and intervene_edge(add)
        # subjects
        # must use an exact candidate name or ID. Query anchors that are legitimate repair subjects
        # should be included explicitly by the candidate-list builder, not allowed through a side path.
        # None outside topk_list/topk_id mode.
        self.candidate_list: Optional[list[str]] = list(candidate_list) if candidate_list else None
        self.answer_citation_cap = answer_citation_cap
        self.intervention_citation_cap = intervention_citation_cap
        self.downweight_inactive_threshold = downweight_inactive_threshold
        self._distrusted_edges: set[tuple[str, str, str]] = set()
        self._downweights: dict[tuple[str, str, str], float] = {}
        self._observed_nodes: set[str] = set()          # nodes seen in retrieval observations
        self._q_anchor_cache: Optional[list[str]] = None

        self.trajectory = Trajectory(
            query=query,
            gold_answer=gold_answer,
            gold_facts=gold_facts,
            initial_kg=self._initial_kg_snapshot,
        )

    # ============================================================
    # Public API
    # ============================================================

    def get_state(self) -> dict[str, Any]:
        """Return current state for the agent to condition on."""
        state = {
            "query": self.query,
            "history": [
                {"action": s.action.to_dict(), "observation": s.observation}
                for s in self.trajectory.steps
            ],
            "kg_context": self._kg_context(),
            "step": self.trajectory.num_actions(),
            "t_max": self.t_max,
            "trust_overlay": {
                "distrusted_edges": [list(e) for e in sorted(self._distrusted_edges)],
                "downweights": [
                    {"edge": list(e), "weight": w}
                    for e, w in sorted(self._downweights.items())
                ],
            },
        }
        # topk_list/topk_id: present precomputed candidate subjects as executable IDs so the model
        # CHOOSES from them instead of free-forming the intervention subject. The env enforces
        # exact membership at intervention time.
        if self.constrained_candidates in {"topk_list", "topk_id"} and self.candidate_list:
            state["candidate_subjects"] = self.candidate_list
            state["candidate_subject_ids"] = [
                {"id": f"C{i + 1:02d}", "name": c}
                for i, c in enumerate(self.candidate_list)
            ]
        return state

    def step(self, action: Action) -> dict[str, Any]:
        """Execute one action, return observation, update trajectory."""
        if self.is_done():
            raise RuntimeError("Episode already done; cannot step further")

        observation = self._execute(action)
        self.trajectory.steps.append(Step(action=action, observation=observation))

        if action.type == ActionType.ANSWER:
            self.trajectory.terminated = True
            self.trajectory.final_answer = self._answer_text(action)
            self.trajectory.final_citations = list(action.args.get("citations", []))
        elif self.trajectory.num_actions() >= self.t_max:
            self.trajectory.truncated = True

        return observation

    def is_done(self) -> bool:
        return self.trajectory.terminated or self.trajectory.truncated

    def get_trajectory(self) -> Trajectory:
        return self.trajectory

    # ============================================================
    # Internal: action dispatcher
    # ============================================================

    def _execute(self, action: Action) -> dict[str, Any]:
        atype = action.type
        args = action.args

        if atype == ActionType.RETRIEVE_NODE:
            results = self._filter_active_edges(self.kg.query_node(
                args["entity"], k=self.retrieve_k, directed=not self.undirected_retrieve
            ))
            for (su, _, ob) in results:
                self._observed_nodes.add(su)
                self._observed_nodes.add(ob)
            return {"results": results}
        if atype == ActionType.RETRIEVE_EDGE:
            results = self._filter_active_edges(self.kg.query_relation(args["relation"], k=self.retrieve_k))
            return {"results": results}
        if atype == ActionType.EXPAND_SUBGRAPH:
            results = self._filter_active_edges(self.kg.expand(
                args["node_set"], k_hop=self.expand_k_hop, cap=self.expand_cap
            ))
            return {"results": results}
        if atype == ActionType.THINK:
            return {}  # think doesn't change state or produce obs
        if atype == ActionType.ANSWER:
            args["citations"] = self._cap_citations(args.get("citations", []), self.answer_citation_cap)
            return {
                "terminated": True,
                "text": args["text"],
                "citations": list(args["citations"]),
                "citation_count": len(args["citations"]),
            }
        if atype == ActionType.INTERVENE_EDGE:
            citations = self._cap_citations(args.get("citations", []), self.intervention_citation_cap)
            args["citations"] = citations
            mode = args["mode"]
            if mode == "add":
                return self._execute_add_edge(args, mode="intervene_edge:add", citations=citations)
            edge = (args["subject"], args["relation"], args["object"])
            if mode == "distrust":
                self._distrusted_edges.add(edge)
                return {
                    "mode": mode,
                    "validated": True,
                    "distrusted": True,
                    "edge": list(edge),
                    "citations": list(citations),
                    "citation_count": len(citations),
                }
            if mode == "downweight":
                weight = float(args.get("weight", 0.0))
                self._downweights[edge] = weight
                return {
                    "mode": mode,
                    "validated": True,
                    "downweighted": True,
                    "edge": list(edge),
                    "weight": weight,
                    "active": self._edge_active(edge),
                    "citations": list(citations),
                    "citation_count": len(citations),
                }
            return {"mode": mode, "validated": False, "error": "unknown_intervention_mode"}
        if atype == ActionType.READ_SOURCE:
            if self.constrained_candidates in {"topk_list", "topk_id"}:
                mapped = self._snap_to_list(args["entity"])
                if mapped is not None:
                    args["entity"] = mapped
            return {"source": self._read_source(args["entity"])}
        return {"error": f"unknown action type: {atype}"}

    @staticmethod
    def _answer_text(action: Action) -> str:
        return str(action.args.get("text", ""))

    @staticmethod
    def _cap_citations(citations, cap: int) -> list[str]:
        if not isinstance(citations, list):
            return []
        return [str(c) for c in citations if isinstance(c, str) and c][:cap]

    def _edge_active(self, edge: tuple[str, str, str]) -> bool:
        if edge in self._distrusted_edges:
            return False
        return self._downweights.get(edge, 1.0) >= self.downweight_inactive_threshold

    def _filter_active_edges(self, edges: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        return [e for e in edges if self._edge_active(tuple(e))]

    def _execute_add_edge(self, args: dict[str, Any], *, mode: str, citations: list[str]) -> dict[str, Any]:
        if self.constrained_candidates in {"topk_list", "topk_id"}:
            # top-k constrained selection: the model was shown candidate_list and must pick
            # its subject by exact candidate name or stable ID. Off-list free-form subjects are
            # invalid no-ops; fuzzy snapping created false confidence in wrong subjects.
            snapped = self._snap_to_list(args["subject"])
            if snapped is None:
                return {
                    "mode": mode,
                    "validated": False,
                    "added": False,
                    "already_exists": False,
                    "invalid_subject": True,
                    "citations": list(citations),
                    "citation_count": len(citations),
                }
            args["subject"] = snapped
        elif self.constrained_candidates == "anchor_top1":
            # entity-linking style: OVERRIDE subject with the candidate ranked #1 by
            # anchor_proximity. Relation/object are left to the model.
            top1 = self._anchor_top1()
            if top1:
                args["subject"] = top1
        elif self.constrained_candidates != "off":
            # snap the proposed subject to the nearest candidate node.
            args["subject"] = self._snap_subject(args["subject"])
        s, r, o = args["subject"], args["relation"], args["object"]
        schema_ok = self.kg.schema_valid(s, r, o)
        already = self.kg.has_edge(s, r, o)
        added = self.kg.add_edge(s, r, o)
        return {
            "mode": mode,
            "validated": schema_ok,
            "added": added,
            "already_exists": already,
            "citations": list(citations),
            "citation_count": len(citations),
        }

    @staticmethod
    def _norm(s: str) -> str:
        import re
        return re.sub(r"\s*\([^)]*\)", "", str(s)).strip().lower()

    @staticmethod
    def _candidate_exact_key(s: str) -> str:
        import re
        return re.sub(r"\s+", " ", str(s)).strip().lower()

    def _read_source(self, entity: str) -> list[str]:
        """Provenance evidence for `entity`: the supporting-fact sentence(s) whose title
        matches the entity. These spans can support cited answers and interventions, but
        Support_src must be computed from source provenance rather than added edges.

        Supported `gold_facts` entry formats:
        - "<title> :: <sentence>"
        - "<span_id> || <title> :: <sentence>"

        The second form exposes an auditable source span id for GraphWrite-RL cite-then-
        answer evaluation while preserving the same entity-title matching rule.
        """
        ent = self._norm(entity)
        if not ent:
            return []
        out = []
        for fact in self.gold_facts:
            title_part = fact.split(" || ", 1)[1] if " || " in fact else fact
            title = title_part.split(" :: ", 1)[0] if " :: " in title_part else title_part
            tn = self._norm(title)
            if tn == ent or ent in tn or tn in ent:
                out.append(fact)
        return out

    def _query_anchors(self) -> list[str]:
        """KG nodes the query anchors to (uni/bi/tri-gram exact match; same logic as
        _kg_context). Cached per episode."""
        if self._q_anchor_cache is not None:
            return self._q_anchor_cache
        toks = [t.strip(".,?!\"'") for t in self.query.split()]
        toks = [t for t in toks if t]
        cands = set(toks)
        for i in range(len(toks) - 1):
            cands.add(f"{toks[i]} {toks[i+1]}")
        for i in range(len(toks) - 2):
            cands.add(f"{toks[i]} {toks[i+1]} {toks[i+2]}")
        self._q_anchor_cache = sorted(
            (c for c in cands if c in self.kg.G),
            key=lambda s: (-len(str(s)), str(s)),
        )
        return self._q_anchor_cache

    def _candidate_nodes(self) -> set[str]:
        """Candidate set for constrained intervention subject selection.
        observed: nodes seen in retrieval observations this episode.
        qreach:   nodes within expand_k_hop+1 undirected hops of a query anchor (the repair
                  target sits near the question entity; confusable distractors often do not)."""
        if self.constrained_candidates == "observed":
            return set(self._observed_nodes)
        if self.constrained_candidates == "qreach":
            import networkx as nx
            anchors = [a for a in self._query_anchors() if a in self.kg.G]
            if not anchors:
                return set(self._observed_nodes)        # no anchor -> fall back to observed
            Gu = self.kg.G.to_undirected(as_view=True)
            cutoff = self.expand_k_hop + 1
            reach: set[str] = set()
            for a in anchors:
                reach |= set(nx.single_source_shortest_path_length(Gu, a, cutoff=cutoff))
            return reach
        return set()

    def _snap_subject(self, subject: str) -> str:
        """Snap a proposed intervention subject to the most token-similar candidate node
        (Jaccard >= 0.5), else leave unchanged. Fixes alias/surface near-misses; a genuinely
        different (confusable) entity has no similar candidate -> left as-is (no fake repair)."""
        cands = self._candidate_nodes()
        sn = set(self._norm(subject).split())
        if not cands or not sn:
            return subject
        best, bo = subject, 0.0
        for c in sorted(cands, key=str):
            cn = set(self._norm(c).split())
            if cn:
                ov = len(sn & cn) / len(sn | cn)
                if ov > bo:
                    best, bo = c, ov
        return best if bo >= 0.5 else subject

    def _snap_to_list(self, subject: str) -> Optional[str]:
        """Resolve a top-k subject reference to a precomputed candidate.

        Accepted forms are stable IDs (C01, #1, candidate 1) or an exact normalized candidate
        name. Deliberately no fuzzy token snapping and no implicit query-anchor fallback:
        in real-IE repair, weak overlap or anchor salience often maps a missing bridge repair
        into a valid but wrong KG edit. If a query anchor is a legitimate repair subject, the
        candidate-list builder must include it explicitly.
        """
        cands = self.candidate_list or []
        if not cands:
            return None
        idx = self._parse_candidate_id(subject)
        if idx is not None and 0 <= idx < len(cands):
            return cands[idx]
        subj_norm = self._candidate_exact_key(subject)
        for c in cands:
            if self._candidate_exact_key(c) == subj_norm:
                return c
        return None

    @staticmethod
    def _parse_candidate_id(subject: str) -> Optional[int]:
        import re
        s = str(subject).strip().lower()
        m = re.fullmatch(r"(?:#|c|candidate[\s_-]*)0*([1-9][0-9]?)", s)
        if not m:
            return None
        return int(m.group(1)) - 1

    def _reachable_nodes(self, cutoff: int) -> set[str]:
        """Nodes within `cutoff` undirected hops of any question anchor (qreach)."""
        import networkx as nx
        anchors = [a for a in self._query_anchors() if a in self.kg.G]
        if not anchors:
            return set()
        Gu = self.kg.G.to_undirected(as_view=True)
        reach: set[str] = set()
        for a in anchors:
            reach |= set(nx.single_source_shortest_path_length(Gu, a, cutoff=cutoff))
        return reach

    def _source_cooccur_nodes(self) -> set[str]:
        """KG nodes whose normalized tokens are all mentioned in the readable source text."""
        src_toks = set(self._norm(" ".join(self.gold_facts)).split())
        return {n for n in self.kg.G.nodes
                if (nt := set(self._norm(n).split())) and nt <= src_toks}

    def _anchor_top1(self) -> Optional[str]:
        """anchor_proximity rank-1: the candidate in (qreach ∪ source_cooccur) minus the question
        anchors that is CLOSEST to a question anchor in the current KG. The oracle put the correct
        repair subject `pred` here ~0.515 of the time (vs ~0.013 random)."""
        import networkx as nx
        anchors = [a for a in self._query_anchors() if a in self.kg.G]
        if not anchors:
            return None
        cands = (self._reachable_nodes(self.expand_k_hop + 1) | self._source_cooccur_nodes()) - set(anchors)
        if not cands:
            return None
        Gu = self.kg.G.to_undirected(as_view=True)

        def hop(c):
            return min((nx.shortest_path_length(Gu, a, c) for a in anchors
                        if a in Gu and c in Gu and nx.has_path(Gu, a, c)), default=10 ** 9)
        return min(cands, key=lambda c: (hop(c), str(c)))

    def _kg_context(self) -> list[tuple[str, str, str]]:
        """Return query-relevant KG context for the agent's prompt.

        Tries to match KG nodes against query at both unigram and bigram level
        (so "Scott Derrickson" can be matched as a single entity, not just "Scott").
        TODO(Stage 1+): replace with proper NER + entity linking.
        """
        # Build candidate substrings from query (unigrams and bigrams)
        tokens = [t.strip(".,?!\"'") for t in self.query.split()]
        tokens = [t for t in tokens if t]  # drop empties
        candidates: set[str] = set(tokens)
        for i in range(len(tokens) - 1):
            candidates.add(f"{tokens[i]} {tokens[i+1]}")
        for i in range(len(tokens) - 2):
            candidates.add(f"{tokens[i]} {tokens[i+1]} {tokens[i+2]}")

        # Filter to those that exist as nodes in the KG
        relevant_nodes = [c for c in candidates if c in self.kg.G]
        # Prefer longer (multi-word) matches first
        relevant_nodes.sort(key=lambda s: (-len(str(s)), str(s)))

        if not relevant_nodes:
            return []
        edges: list[tuple[str, str, str]] = []
        for n in relevant_nodes[:3]:  # cap at 3 seed entities
            edges.extend(self.kg.query_node(n, k=5))
        return edges
