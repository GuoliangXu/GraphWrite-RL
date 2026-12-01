"""Conservative source-support checks for GraphWrite-RL graph interventions.

This module is intentionally deterministic and fail-closed.  It is not the
final semantic verifier; it is the fast training-time guard used by GraphWrite-RL smoke
experiments until the LLM-audited verifier gate proves the rule set is usable on
true open-retrieval source text.
"""

from __future__ import annotations

import re
from typing import Any


RELATION_CUES = {
    "award received": ("award", "received", "winner", "won"),
    "cause of death": ("cause of death", "died of", "died from", "death"),
    "composer": ("composer", "composed", "music was composed", "music by", "score by"),
    "country of citizenship": ("nationality", "citizen", "citizenship", "was a", "is a"),
    "date of birth": ("born", "date of birth", "birthday"),
    "date of death": ("died", "date of death", "death"),
    "director": ("directed", "director", "written and directed"),
    "father": ("father", "son of", "daughter of", "parents were", "second son"),
    "mother": ("mother", "son of", "daughter of", "parents were", "by his wife", "by her husband"),
    "occupation": (
        "occupation",
        "profession",
        "worked as",
        "served as",
        "known as",
        "is a",
        "is an",
        "was a",
        "was an",
        "became a",
        "became an",
    ),
    "place of birth": ("born in", "birthplace", "place of birth"),
    "place of death": ("died in", "place of death"),
    "spouse": ("spouse", "wife", "husband", "married", "consort"),
    "child": ("child", "children", "daughter", "son", "mother of", "father of"),
    "has part": ("featured", "featuring", "member", "members", "lead guitarist", "vocalist"),
}


NO_INFORMATION_OBJECTS = {
    "no information",
    "no information available",
    "no information available in the provided sources",
    "none",
    "not available",
    "not provided",
    "unknown",
}


def source_supports_edge(title: str, text: str, edge: tuple[str, str, str]) -> dict[str, Any]:
    """Return a conservative support decision for ``edge`` from one source span."""

    source_text = f"{title} :: {text}"
    if is_no_information_object(edge[2]):
        return {
            "supported": False,
            "subject_supported": source_contains(source_text, edge[0]),
            "relation_supported": False,
            "object_supported": False,
            "fail_closed_reason": "no_information_object_is_not_source_supported",
        }
    subject_supported = source_contains(source_text, edge[0])
    object_supported = source_contains(source_text, edge[2])
    if norm(edge[1]) == "country of citizenship":
        relation_supported = citizenship_supported_by_text(edge[0], edge[2], source_text)
    else:
        relation_supported = relation_supported_by_text(edge[1], source_text)
    return {
        "supported": bool(subject_supported and object_supported and relation_supported),
        "subject_supported": subject_supported,
        "relation_supported": relation_supported,
        "object_supported": object_supported,
    }


def source_supports_answer(title: str, text: str, answer: str) -> bool:
    """Conservative answer support check used for the GraphWrite-RL smoke reward."""

    del title
    n_answer = norm(answer)
    if not n_answer:
        return False
    return whole_phrase_contains(norm(text), n_answer)


def is_no_information_object(value: str | None) -> bool:
    n_value = norm(value)
    if not n_value:
        return True
    if n_value in NO_INFORMATION_OBJECTS:
        return True
    return n_value.startswith("no information available")


def relation_supported_by_text(relation: str, text: str) -> bool:
    n_relation = norm(relation)
    n_text = norm(text)
    if not n_relation or not n_text:
        return False
    if n_relation == "place of birth" and re.search(r"\bborn\b.{0,80}\bin\b", n_text):
        return True
    if whole_phrase_contains(n_text, n_relation):
        return True
    return any(cue in n_text for cue in RELATION_CUES.get(n_relation, ()))


def citizenship_supported_by_text(subject: str, obj: str, text: str) -> bool:
    """Fail-closed person-nationality support.

    The generic cue check is too loose for sentences like "a British film
    directed by Perry Bhandal": the film is British, not necessarily the
    director.  For GraphWrite-RL training-time reward, only reward citizenship edges when
    the source explicitly attributes the nationality/citizenship to the subject.
    """

    n_subject = norm(subject)
    n_obj = norm(obj)
    if not n_subject or not n_obj:
        return False
    for sentence in sentence_norms(text):
        if not whole_phrase_contains(sentence, n_subject) or not whole_phrase_contains(sentence, n_obj):
            continue
        if re.search(rf"{re.escape(n_subject)}\s+(?:is|was|became|remained)\s+(?:an?\s+)?[^.]*{re.escape(n_obj)}", sentence):
            return True
        if re.search(rf"{re.escape(n_subject)}\s+[^.]*\b(?:citizen|citizenship|nationality|national)\b[^.]*{re.escape(n_obj)}", sentence):
            return True
        if re.search(rf"{re.escape(n_subject)}\s+was\s+born\s+in\s+{re.escape(n_obj)}", sentence):
            return True
    return False


def source_contains(text: str, value: str | None) -> bool:
    n_text = norm(text)
    n_value = norm(value)
    if not n_text or not n_value:
        return False
    return whole_phrase_contains(n_text, n_value)


def whole_phrase_contains(text: str, phrase: str) -> bool:
    if not text or not phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def norm(text: object) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def sentence_norms(text: object) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", str(text))
    return [norm(part) for part in raw if norm(part)]
