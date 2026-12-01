"""Frozen candidate-proposer manifest helpers for V4-RL FE-4P.

The proposer is part of the action interface.  Its manifest must be stable and
auditable so FE-4 cannot silently improve by adding relation rules after seeing
held-out failures.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


GPROP_MANIFEST_SCHEMA_VERSION = "v4_gprop_manifest_1"
DEFAULT_ALLOWED_INPUTS = (
    "question",
    "action_history",
    "ledger_raw_source",
    "retrieval_query_provenance",
)
DEFAULT_FORBIDDEN_INPUTS = (
    "gold_answer",
    "gold_support_labels",
    "heldout_failures",
    "row_local_oracle_source",
    "policy_generated_edge_as_evidence",
)
FORMAL_BANK_SCOPES = frozenset({"full_public_corpus", "predeclared_public_subset"})


@dataclass(frozen=True)
class FrozenCandidateProposerManifest:
    """A hashable manifest for one frozen ``G_prop`` configuration."""

    proposer_version: str
    proposer_type: str
    code_identity: str
    calibration_split: str
    candidate_budget_k_edge: int
    relation_inventory: tuple[str, ...]
    allowed_inputs: tuple[str, ...] = DEFAULT_ALLOWED_INPUTS
    forbidden_inputs: tuple[str, ...] = DEFAULT_FORBIDDEN_INPUTS
    model_name: str = "none"
    prompt_hash: str = "none"
    bank_scope: str = "debug_unspecified"
    predeclared_scope_id: str = ""
    formal_claim_allowed: bool = False
    formal_claim_blockers: tuple[str, ...] = ("formal_scope_not_declared",)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": GPROP_MANIFEST_SCHEMA_VERSION,
            "proposer_version": self.proposer_version,
            "proposer_type": self.proposer_type,
            "code_identity": self.code_identity,
            "model_name": self.model_name,
            "prompt_hash": self.prompt_hash,
            "calibration_split": self.calibration_split,
            "candidate_budget_k_edge": int(self.candidate_budget_k_edge),
            "bank_scope": self.bank_scope,
            "predeclared_scope_id": self.predeclared_scope_id,
            "formal_claim_allowed": bool(self.formal_claim_allowed),
            "formal_claim_blockers": list(self.formal_claim_blockers),
            "allowed_inputs": list(self.allowed_inputs),
            "forbidden_inputs": list(self.forbidden_inputs),
            "relation_inventory": list(self.relation_inventory),
            "notes": self.notes,
        }
        payload["manifest_hash"] = stable_hash(payload)
        return payload


def stable_hash(payload: Any) -> str:
    blob = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def pattern_signature(patterns: Sequence[tuple[str, Sequence[str]]]) -> str:
    canonical = [
        {"relation": str(relation), "patterns": [str(pattern) for pattern in relation_patterns]}
        for relation, relation_patterns in patterns
    ]
    return stable_hash(canonical)


def build_debug_regex_manifest(
    patterns: Sequence[tuple[str, Sequence[str]]],
    *,
    candidate_budget_k_edge: int = 3,
    calibration_split: str = "debug_only_no_formal_claim",
) -> FrozenCandidateProposerManifest:
    """Build the frozen manifest for the deterministic debug regex proposer.

    This proposer is intentionally low coverage.  It is useful for FE plumbing
    and action-mask debugging, but it cannot support a formal FE-4 pass unless
    it is frozen before held-out subset selection and passes FE-4P.
    """

    relations = tuple(sorted({str(relation) for relation, _ in patterns}))
    return FrozenCandidateProposerManifest(
        proposer_version="debug_regex_v0",
        proposer_type="deterministic_regex_source_local",
        code_identity=f"edge_candidate_patterns_sha256:{pattern_signature(patterns)}",
        calibration_split=calibration_split,
        candidate_budget_k_edge=int(candidate_budget_k_edge),
        relation_inventory=relations,
        bank_scope="debug_regex_no_bank",
        formal_claim_allowed=False,
        formal_claim_blockers=("debug_regex_proposer",),
        notes=(
            "Debug proposer for FE interface tests. Relation rules must not be "
            "edited after inspecting FE/test failures without creating a new "
            "manifest and fresh held-out subset."
        ),
    )


def build_frozen_oie_manifest(
    *,
    candidate_bank_path: str,
    candidate_bank_hash: str,
    relation_inventory: Sequence[str],
    model_name: str,
    prompt_hash: str,
    candidate_budget_k_edge: int = 3,
    calibration_split: str,
    bank_scope: str = "debug_unspecified",
    predeclared_scope_id: str = "",
    formal_claim_allowed: bool = False,
    formal_claim_blockers: Sequence[str] = ("formal_scope_not_declared",),
    notes: str = "",
) -> FrozenCandidateProposerManifest:
    """Build a manifest for the formal offline OIE candidate-bank proposer."""

    return FrozenCandidateProposerManifest(
        proposer_version="frozen_oie_v1",
        proposer_type="offline_oie_candidate_bank",
        code_identity=f"candidate_bank_sha256:{candidate_bank_hash};path:{candidate_bank_path}",
        model_name=str(model_name),
        prompt_hash=str(prompt_hash),
        calibration_split=str(calibration_split),
        candidate_budget_k_edge=int(candidate_budget_k_edge),
        bank_scope=str(bank_scope),
        predeclared_scope_id=str(predeclared_scope_id),
        formal_claim_allowed=bool(formal_claim_allowed),
        formal_claim_blockers=tuple(str(blocker) for blocker in formal_claim_blockers),
        relation_inventory=tuple(sorted({str(relation) for relation in relation_inventory})),
        notes=notes
        or (
            "Formal FE-4 candidate proposer. Candidate bank must be generated "
            "offline from raw source text using a frozen extractor/prompt and "
            "must not be edited after FE/test inspection."
        ),
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_candidate_bank(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load and lightly validate a frozen OIE candidate bank JSONL file."""

    bank: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            errors = validate_candidate_bank_row(row)
            if errors:
                raise ValueError(f"invalid candidate bank row {line_no}: {errors}")
            span_id = str(row["source_span_id"])
            bank.setdefault(span_id, []).append(row)
    return bank


def relation_inventory_from_bank(bank: dict[str, list[dict[str, Any]]]) -> tuple[str, ...]:
    relations = {
        str(row.get("relation_normalized") or "").strip()
        for rows in bank.values()
        for row in rows
    }
    return tuple(sorted(relation for relation in relations if relation))


def validate_candidate_bank_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {
        "source_span_id",
        "source_title",
        "source_quote",
        "source_char_offsets",
        "subject",
        "relation_surface",
        "relation_normalized",
        "object",
    }
    missing = sorted(required - set(row))
    if missing:
        errors.append(f"missing_required_fields:{','.join(missing)}")
    for field in ("source_span_id", "source_title", "source_quote", "subject", "relation_normalized", "object"):
        if not str(row.get(field, "")).strip():
            errors.append(f"empty_field:{field}")
    if str(row.get("relation_surface", "")).strip().casefold() in {"", "unknown", "none"}:
        errors.append("empty_or_unknown_relation_surface")
    offsets = row.get("source_char_offsets")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(x, int) for x in offsets)
        or offsets[0] < 0
        or offsets[1] < offsets[0]
    ):
        errors.append("invalid_source_char_offsets")
    if str(row.get("source_span_id", "")).startswith("added_edge:"):
        errors.append("source_span_id_cannot_be_generated_edge")
    return errors


def candidate_id_for(
    *,
    manifest_hash: str,
    source_span_id: str,
    subject: str,
    relation: str,
    obj: str,
    quote: str,
) -> str:
    key = {
        "manifest_hash": manifest_hash,
        "source_span_id": str(source_span_id),
        "subject": str(subject),
        "relation": str(relation),
        "object": str(obj),
        "quote": str(quote),
    }
    return f"edgecand:{stable_hash(key)[:16]}"


def validate_gprop_manifest(payload: dict[str, Any]) -> list[str]:
    """Return validation errors for a proposer manifest payload."""

    errors: list[str] = []
    required = {
        "schema_version",
        "proposer_version",
        "proposer_type",
        "code_identity",
        "model_name",
        "prompt_hash",
        "calibration_split",
        "candidate_budget_k_edge",
        "bank_scope",
        "predeclared_scope_id",
        "formal_claim_allowed",
        "formal_claim_blockers",
        "allowed_inputs",
        "forbidden_inputs",
        "relation_inventory",
        "manifest_hash",
    }
    missing = sorted(required - set(payload))
    if missing:
        errors.append(f"missing_required_fields:{','.join(missing)}")
    if payload.get("schema_version") != GPROP_MANIFEST_SCHEMA_VERSION:
        errors.append("wrong_schema_version")
    if int(payload.get("candidate_budget_k_edge", 0) or 0) <= 0:
        errors.append("candidate_budget_k_edge_must_be_positive")
    allowed = set(_as_strings(payload.get("allowed_inputs", [])))
    forbidden = set(_as_strings(payload.get("forbidden_inputs", [])))
    if allowed & forbidden:
        errors.append("allowed_inputs_overlap_forbidden_inputs")
    if "ledger_raw_source" not in allowed:
        errors.append("ledger_raw_source_not_allowed_input")
    for forbidden_key in ("gold_answer", "gold_support_labels", "heldout_failures"):
        if forbidden_key not in forbidden:
            errors.append(f"missing_forbidden_input:{forbidden_key}")
    blockers = _as_strings(payload.get("formal_claim_blockers", []))
    if payload.get("formal_claim_allowed"):
        bank_scope = str(payload.get("bank_scope", ""))
        calibration_split = str(payload.get("calibration_split", "")).casefold()
        if bank_scope not in FORMAL_BANK_SCOPES:
            errors.append("formal_claim_requires_formal_bank_scope")
        if "debug" in calibration_split or "no_formal_claim" in calibration_split:
            errors.append("formal_claim_uses_debug_calibration_split")
        if blockers:
            errors.append("formal_claim_allowed_with_blockers")
        if bank_scope == "predeclared_public_subset" and not str(payload.get("predeclared_scope_id", "")).strip():
            errors.append("predeclared_public_subset_requires_scope_id")
    if payload.get("manifest_hash"):
        without_hash = dict(payload)
        declared_hash = str(without_hash.pop("manifest_hash"))
        actual_hash = stable_hash(without_hash)
        if declared_hash != actual_hash:
            errors.append("manifest_hash_mismatch")
    return errors


def _as_strings(values: Iterable[Any]) -> list[str]:
    return [str(value) for value in values]
