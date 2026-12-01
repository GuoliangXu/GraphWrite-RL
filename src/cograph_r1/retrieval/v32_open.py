"""Deterministic open-source retrieval substrate for V3.2 gates.

This module is intentionally lightweight: it gives V3.2 a testable retrieval
interface before the dense index is added. The final campaign can replace or
extend the channels, but the output schema and fusion semantics should stay
stable.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class SourceSpan:
    """A public-corpus source span."""

    span_id: str
    dataset: str
    title: str
    text: str


@dataclass(frozen=True)
class RetrievalHit:
    """A fused retrieval hit exposed to the agent."""

    span_id: str
    dataset: str
    title: str
    snippet: str
    score: float
    channels: tuple[str, ...]
    rank: int

    def to_dict(self) -> dict[str, object]:
        return {
            "span_id": self.span_id,
            "dataset": self.dataset,
            "title": self.title,
            "snippet": self.snippet,
            "score": self.score,
            "channels": list(self.channels),
            "rank": self.rank,
        }


class InMemoryOpenRetriever:
    """Small deterministic retriever for V3.2 gate development.

    Channels:
    - lexical: BM25-like token overlap with IDF;
    - title: title/entity token overlap;
    - kg_guided: optional terms from the current KG context.

    Dense retrieval should be added behind the same output schema once the
    source corpus and embedding model are frozen.
    """

    def __init__(self, spans: Sequence[SourceSpan], *, snippet_chars: int = 320):
        if not spans:
            raise ValueError("spans must be non-empty")
        self.spans = list(spans)
        self.snippet_chars = int(snippet_chars)
        self._by_id = {s.span_id: s for s in self.spans}
        if len(self._by_id) != len(self.spans):
            raise ValueError("span_id values must be unique")
        self._doc_tokens = {s.span_id: tokenize(f"{s.title} {s.text}") for s in self.spans}
        self._title_tokens = {s.span_id: tokenize(s.title) for s in self.spans}
        self._idf = self._compute_idf(self._doc_tokens.values())

    def get(self, span_id: str) -> SourceSpan | None:
        return self._by_id.get(str(span_id))

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        kg_terms: Iterable[str] = (),
    ) -> list[RetrievalHit]:
        if k <= 0:
            return []
        query_tokens = tokenize(query)
        channel_ranks: dict[str, list[str]] = {
            "lexical": self._rank_lexical(query_tokens),
            "title": self._rank_title(query_tokens),
        }
        kg_tokens = tokenize(" ".join(str(t) for t in kg_terms))
        if kg_tokens:
            channel_ranks["kg_guided"] = self._rank_kg_guided(kg_tokens)

        fused = reciprocal_rank_fusion(channel_ranks)
        hits: list[RetrievalHit] = []
        for rank, (span_id, score) in enumerate(fused[:k], start=1):
            span = self._by_id[span_id]
            channels = tuple(
                name for name, ranking in channel_ranks.items() if span_id in set(ranking[:k])
            )
            hits.append(
                RetrievalHit(
                    span_id=span.span_id,
                    dataset=span.dataset,
                    title=span.title,
                    snippet=span.text[: self.snippet_chars],
                    score=float(score),
                    channels=channels,
                    rank=rank,
                )
            )
        return hits

    @staticmethod
    def _compute_idf(docs: Iterable[list[str]]) -> dict[str, float]:
        docs = list(docs)
        df: Counter[str] = Counter()
        for toks in docs:
            df.update(set(toks))
        n_docs = max(1, len(docs))
        return {
            tok: math.log((n_docs + 1.0) / (count + 0.5)) + 1.0
            for tok, count in df.items()
        }

    def _rank_lexical(self, query_tokens: list[str]) -> list[str]:
        q = Counter(query_tokens)
        scores: list[tuple[str, float]] = []
        for span_id, toks in self._doc_tokens.items():
            doc = Counter(toks)
            score = sum(min(q[t], doc.get(t, 0)) * self._idf.get(t, 1.0) for t in q)
            if score > 0:
                scores.append((span_id, score))
        return [sid for sid, _ in sorted(scores, key=lambda x: (-x[1], x[0]))]

    def _rank_title(self, query_tokens: list[str]) -> list[str]:
        q = set(query_tokens)
        scores: list[tuple[str, float]] = []
        for span_id, toks in self._title_tokens.items():
            overlap = q & set(toks)
            if overlap:
                scores.append((span_id, float(len(overlap))))
        return [sid for sid, _ in sorted(scores, key=lambda x: (-x[1], x[0]))]

    def _rank_kg_guided(self, kg_tokens: list[str]) -> list[str]:
        q = set(kg_tokens)
        scores: list[tuple[str, float]] = []
        for span_id, toks in self._doc_tokens.items():
            overlap = q & set(toks)
            if overlap:
                scores.append((span_id, float(len(overlap))))
        return [sid for sid, _ in sorted(scores, key=lambda x: (-x[1], x[0]))]


def reciprocal_rank_fusion(
    channel_ranks: Mapping[str, Sequence[str]],
    *,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse ranked span ids with deterministic reciprocal-rank fusion."""

    scores: dict[str, float] = defaultdict(float)
    for ranking in channel_ranks.values():
        seen: set[str] = set()
        for rank, span_id in enumerate(ranking, start=1):
            sid = str(span_id)
            if sid in seen:
                continue
            seen.add(sid)
            scores[sid] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())
