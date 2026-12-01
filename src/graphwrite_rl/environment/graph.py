"""KnowledgeGraph: in-memory mutable KG with schema validation.

Wraps NetworkX MultiDiGraph, adding schema-validated add/drop/query operations.
Used as the mutable graph state in the GraphWrite-RL environment.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable

import networkx as nx


Triple = tuple[str, str, str]  # (subject, relation, object)
SchemaEntry = tuple[set[str], set[str]]  # (valid_subject_types, valid_object_types)
Schema = dict[str, SchemaEntry]
EntityTypes = dict[str, str]


class KnowledgeGraph:
    """Mutable KG storing (s, r, o) triples with schema validation.

    Internal storage: NetworkX MultiDiGraph where each edge has key=relation.
    Schema enforces type constraints on add_edge.
    """

    def __init__(
        self,
        initial_edges: Iterable[Triple] | None = None,
        schema: Schema | None = None,
        entity_types: EntityTypes | None = None,
    ):
        """
        Args:
            initial_edges: Iterable of (s, r, o) triples to initialize KG.
            schema: dict {relation: (valid_s_types, valid_o_types)}.
                If None or empty, all add_edge succeeds (no schema validation).
            entity_types: dict {entity: type} pre-computed (e.g., spaCy NER).
                Entities not in this dict are treated as type "Unknown",
                which means **schema validation will fail** for them unless
                "Unknown" is in the relation's allowed types.
                ⚠ Common pitfall: if schema is provided but entity_types is
                empty, *all* add_edge will fail.
        """
        self.G: nx.MultiDiGraph = nx.MultiDiGraph()
        self.schema: Schema = schema or {}
        self.entity_types: EntityTypes = entity_types or {}

        if initial_edges:
            for s, r, o in initial_edges:
                # Bypass schema check on init (assume initial KG is trusted)
                self.G.add_edge(s, o, key=r, relation=r)

    # ============================================================
    # Modification (returns True if successful, False if rejected)
    # ============================================================

    def add_edge(self, s: str, r: str, o: str, validate: bool = True) -> bool:
        """Add edge if (optionally) schema-valid.

        Returns:
            True if edge was added; False if rejected (schema violation OR
            edge already exists). Callers needing to distinguish the two should
            use `schema_valid` and `has_edge` separately.
        """
        if validate and not self.schema_valid(s, r, o):
            return False
        if self.G.has_edge(s, o, key=r):
            return False  # already exists
        self.G.add_edge(s, o, key=r, relation=r)
        return True

    def drop_edge(self, s: str, r: str, o: str) -> bool:
        """Remove edge. Returns True if removed, False if not found."""
        if self.G.has_edge(s, o, key=r):
            self.G.remove_edge(s, o, key=r)
            return True
        return False

    def has_edge(self, s: str, r: str, o: str) -> bool:
        return self.G.has_edge(s, o, key=r)

    # ============================================================
    # Query
    # ============================================================

    def query_node(self, entity: str, k: int = 10, directed: bool = True) -> list[Triple]:
        """Return up to k edges incident to entity (1-hop).

        directed=True (default): outgoing edges only — matches a directed walk.
        directed=False: outgoing THEN incoming edges (undirected neighborhood), so the agent
        can traverse reverse edges. Needed for real-IE KGs whose predicate directions are
        arbitrary (a q->answer bridge is often reverse-directed, unreachable by out-edges)."""
        edges: list[Triple] = []
        seen: set[Triple] = set()
        if entity not in self.G:
            return edges
        for u, v, key in self.G.out_edges(entity, keys=True):
            t = (u, key, v)
            if t not in seen:
                seen.add(t)
                edges.append(t)
                if len(edges) >= k:
                    return edges
        if not directed:
            for u, v, key in self.G.in_edges(entity, keys=True):
                t = (u, key, v)
                if t not in seen:
                    seen.add(t)
                    edges.append(t)
                    if len(edges) >= k:
                        return edges
        return edges

    def query_relation(self, relation: str, k: int = 10) -> list[Triple]:
        """Return up to k edges of given relation type."""
        edges: list[Triple] = []
        for u, v, key in self.G.edges(keys=True):
            if key == relation:
                edges.append((u, relation, v))
                if len(edges) >= k:
                    break
        return edges

    def expand(self, seed_nodes: list[str], k_hop: int = 2, cap: int = 50) -> list[Triple]:
        """k-hop expansion from seed nodes, capped at `cap` edges."""
        edges: list[Triple] = []
        frontier = set(seed_nodes)
        visited = set(seed_nodes)
        for _ in range(k_hop):
            new_frontier: set[str] = set()
            for node in sorted(frontier):
                if node not in self.G:
                    continue
                for u, v, key in self.G.out_edges(node, keys=True):
                    edges.append((u, key, v))
                    if len(edges) >= cap:
                        return edges
                    if v not in visited:
                        new_frontier.add(v)
                        visited.add(v)
            frontier = new_frontier
            if not frontier:
                break
        return edges

    # ============================================================
    # Schema check
    # ============================================================

    def schema_valid(self, s: str, r: str, o: str) -> bool:
        """Public schema validity check (used by env for richer obs)."""
        if not self.schema:
            # No schema defined → allow everything
            return True
        if r not in self.schema:
            return False
        s_type = self.entity_types.get(s, "Unknown")
        o_type = self.entity_types.get(o, "Unknown")
        valid_s, valid_o = self.schema[r]
        return s_type in valid_s and o_type in valid_o

    # Back-compat alias (deprecated)
    _schema_valid = schema_valid

    # ============================================================
    # Utility
    # ============================================================

    def num_edges(self) -> int:
        return self.G.number_of_edges()

    def num_nodes(self) -> int:
        return self.G.number_of_nodes()

    def all_edges(self) -> list[Triple]:
        return [(u, key, v) for u, v, key in self.G.edges(keys=True)]

    def copy(self) -> KnowledgeGraph:
        """Deep copy of the KG (graph structure only; schema/entity_types shared)."""
        new_kg = KnowledgeGraph.__new__(KnowledgeGraph)
        new_kg.G = self.G.copy()
        new_kg.schema = self.schema  # shared (immutable in this design)
        new_kg.entity_types = self.entity_types  # shared
        return new_kg

    # ============================================================
    # Persistence
    # ============================================================

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "edges": self.all_edges(),
                    "schema": self.schema,
                    "entity_types": self.entity_types,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeGraph:
        with Path(path).open("rb") as f:
            data = pickle.load(f)
        return cls(
            initial_edges=data["edges"],
            schema=data["schema"],
            entity_types=data["entity_types"],
        )

    def __repr__(self) -> str:
        return f"KnowledgeGraph(nodes={self.num_nodes()}, edges={self.num_edges()})"
