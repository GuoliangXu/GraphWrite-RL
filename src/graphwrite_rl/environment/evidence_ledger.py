"""Evidence ledger for GraphWrite-RL open-retrieval episodes.

The ledger is the anti-hacking boundary:

* retrieved candidates are not automatically full source evidence;
* only raw source spans opened through ``read_source(span_id)`` can support
  final answers or graph interventions;
* policy-added edges, KG edge ids, and generated summaries are never ledger
  entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SourceCandidate:
    """A source candidate returned by ``retrieve_source``."""

    span_id: str
    dataset: str
    title: str
    snippet: str = ""
    first_retrieved_turn: int | None = None
    source_corpus_hash: str = ""


@dataclass(frozen=True)
class LedgerEntry:
    """A raw source span opened by ``read_source(span_id)``."""

    span_id: str
    dataset: str
    title: str
    text: str
    first_retrieved_turn: int | None
    first_read_turn: int
    source_corpus_hash: str = ""


class EvidenceLedger:
    """Track source candidates and read raw evidence for one episode."""

    def __init__(self) -> None:
        self._candidates: dict[str, SourceCandidate] = {}
        self._entries: dict[str, LedgerEntry] = {}

    def record_retrieved(
        self,
        *,
        span_id: str,
        dataset: str,
        title: str,
        turn: int,
        snippet: str = "",
        source_corpus_hash: str = "",
    ) -> SourceCandidate:
        """Record a retrieved candidate.

        This does not make the candidate valid answer/intervention evidence.
        """

        sid = _clean_id(span_id)
        if not sid:
            raise ValueError("span_id must be non-empty")
        existing = self._candidates.get(sid)
        if existing is not None:
            return existing
        cand = SourceCandidate(
            span_id=sid,
            dataset=str(dataset),
            title=str(title),
            snippet=str(snippet),
            first_retrieved_turn=int(turn),
            source_corpus_hash=str(source_corpus_hash),
        )
        self._candidates[sid] = cand
        return cand

    def record_read(
        self,
        *,
        span_id: str,
        dataset: str,
        title: str,
        text: str,
        turn: int,
        source_corpus_hash: str = "",
    ) -> LedgerEntry:
        """Record a raw source span opened by ``read_source(span_id)``."""

        sid = _clean_id(span_id)
        if not sid:
            raise ValueError("span_id must be non-empty")
        if not str(text).strip():
            raise ValueError("text must be non-empty")
        existing = self._entries.get(sid)
        if existing is not None:
            return existing
        candidate = self._candidates.get(sid)
        entry = LedgerEntry(
            span_id=sid,
            dataset=str(dataset),
            title=str(title),
            text=str(text),
            first_retrieved_turn=(
                candidate.first_retrieved_turn if candidate is not None else None
            ),
            first_read_turn=int(turn),
            source_corpus_hash=str(source_corpus_hash),
        )
        self._entries[sid] = entry
        return entry

    def has_read(self, span_id: str) -> bool:
        return _clean_id(span_id) in self._entries

    def entry(self, span_id: str) -> LedgerEntry | None:
        return self._entries.get(_clean_id(span_id))

    def candidate(self, span_id: str) -> SourceCandidate | None:
        return self._candidates.get(_clean_id(span_id))

    def read_span_ids(self) -> set[str]:
        return set(self._entries)

    def valid_citation(self, span_id: str, *, turn: int) -> bool:
        """Return whether ``span_id`` can support an action at ``turn``."""

        entry = self.entry(span_id)
        return entry is not None and entry.first_read_turn <= int(turn)

    def valid_citations(self, citations: Iterable[str], *, turn: int) -> list[str]:
        """Filter citations down to ledger-valid raw source ids."""

        out: list[str] = []
        for citation in citations:
            sid = _clean_id(citation)
            if sid and self.valid_citation(sid, turn=turn):
                out.append(sid)
        return out

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        return {
            "candidates": [c.__dict__.copy() for c in self._candidates.values()],
            "entries": [e.__dict__.copy() for e in self._entries.values()],
        }


def _clean_id(value: object) -> str:
    return str(value or "").strip()
