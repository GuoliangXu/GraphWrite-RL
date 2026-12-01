#!/usr/bin/env python3
"""Run blinded semantic-support judgments through the OpenAI Responses API."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib import error, request


DEFAULT_MODEL = "gpt-5.4-2026-03-05"
PROMPT_VERSION = "semantic_support_v1"
VALID_LABELS = {
    "fully_supported",
    "partially_supported",
    "unsupported",
    "unjudgeable",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-output-tokens", type=int, default=700)
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        default="low",
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ[args.api_key_env]
    packets = load_jsonl(args.input_jsonl)
    if args.limit is not None:
        packets = packets[: args.limit]
    completed = load_completed(args.output_jsonl) if args.resume else {}
    if not args.resume and args.output_jsonl.exists():
        args.output_jsonl.unlink()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    packets_by_id = {str(packet["packet_id"]): packet for packet in packets}
    signature_results: dict[str, dict[str, Any]] = {}
    for packet_id, result in completed.items():
        packet = packets_by_id.get(packet_id)
        if packet is not None:
            signature_results.setdefault(visible_input_signature(packet), result)

    pending_representatives: dict[str, dict[str, Any]] = {}
    for packet in packets:
        packet_id = str(packet["packet_id"])
        if packet_id in completed:
            continue
        signature = visible_input_signature(packet)
        if signature not in signature_results:
            pending_representatives.setdefault(signature, packet)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(judge_packet, packet, args=args, api_key=api_key): signature
            for signature, packet in pending_representatives.items()
        }
        for future in as_completed(futures):
            signature = futures[future]
            result = future.result()
            result["reused_from_packet_id"] = ""
            append_jsonl(args.output_jsonl, result)
            signature_results[signature] = result
            completed[str(result["packet_id"])] = result

    for packet in packets:
        packet_id = str(packet["packet_id"])
        if packet_id in completed:
            continue
        prior = signature_results[visible_input_signature(packet)]
        result = {
            **prior,
            "packet_id": packet_id,
            "reused_from_packet_id": str(prior["packet_id"]),
        }
        append_jsonl(args.output_jsonl, result)
        completed[packet_id] = result

    ordered = [completed[str(packet["packet_id"])] for packet in packets]
    summary = summarize(ordered, args)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def judge_packet(
    packet: dict[str, Any], *, args: argparse.Namespace, api_key: str
) -> dict[str, Any]:
    payload = {
        "model": args.model,
        "store": False,
        "reasoning": {"effort": args.reasoning_effort},
        "max_output_tokens": args.max_output_tokens,
        "instructions": system_prompt(),
        "input": user_prompt(packet),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "semantic_support_judgment",
                "strict": True,
                "schema": response_schema(),
            }
        },
    }
    response = openai_request(
        payload,
        api_key=api_key,
        timeout=args.timeout,
        retries=args.retries,
    )
    parsed = json.loads(extract_output_text(response))
    label = normalize_label(parsed.get("label"))
    return {
        "packet_id": str(packet["packet_id"]),
        "label": label,
        "supported_claims": string_list(parsed.get("supported_claims")),
        "unsupported_claims": string_list(parsed.get("unsupported_claims")),
        "reason": str(parsed.get("reason", "")),
        "confidence": normalize_confidence(parsed.get("confidence")),
        "judge_model": str(response.get("model") or args.model),
        "judge_provider": "openai",
        "prompt_version": PROMPT_VERSION,
        "reasoning_effort": args.reasoning_effort,
        "response_id": str(response.get("id", "")),
        "status": str(response.get("status", "")),
        "usage": response.get("usage", {}),
    }


def system_prompt() -> str:
    return (
        "You are an independent evaluator of answer attribution. Determine whether "
        "the model answer is supported by the supplied source passages. Evaluate "
        "support, not whether the answer matches a hidden reference answer. Use only "
        "the supplied passages and do not rely on outside knowledge."
    )


def user_prompt(packet: dict[str, Any]) -> str:
    source_blocks = []
    for source in packet.get("sources", []):
        source_blocks.append(
            f"[Source {source.get('source_number')}]\n"
            f"Title: {source.get('title', '')}\n"
            f"Text: {source.get('text', '')}"
        )
    sources = (
        "\n\n".join(source_blocks)
        if source_blocks
        else "(No admissible cited sources.)"
    )
    return f"""
Question:
{packet.get('question', '')}

Model answer:
{packet.get('model_answer', '')}

Sources cited from passages read before answering:
{sources}

Assign exactly one label:
- fully_supported: every material factual claim in the answer is explicitly
  stated or unambiguously entailed by the supplied sources.
- partially_supported: at least one material claim is supported, but another
  material claim lacks support or requires information not in the sources.
- unsupported: the answer's material claim is not supported, is contradicted,
  or no admissible cited source is supplied.
- unjudgeable: the source text is unusable or the answer has no interpretable
  factual claim. Do not use this label merely because evidence is incomplete.

For short-answer QA, treat the answer itself as the material claim in the
context of the question. Source omission is not support. Entity co-occurrence
without the required relation is not support.
""".strip()


def response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "label": {"type": "string", "enum": sorted(VALID_LABELS)},
            "supported_claims": {
                "type": "array",
                "items": {"type": "string"},
            },
            "unsupported_claims": {
                "type": "array",
                "items": {"type": "string"},
            },
            "reason": {"type": "string"},
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
        },
        "required": [
            "label",
            "supported_claims",
            "unsupported_claims",
            "reason",
            "confidence",
        ],
    }


def openai_request(
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = request.Request(
                "https://api.openai.com/v1/responses",
                data=body,
                headers=headers,
                method="POST",
            )
            with request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"OpenAI HTTP {exc.code}: {detail}")
            if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                break
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"OpenAI request failed after {attempt} attempt(s): {last_error}")


def extract_output_text(response: dict[str, Any]) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    chunks = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                chunks.append(str(content.get("text", "")))
    text = "".join(chunks).strip()
    if not text:
        raise ValueError("OpenAI response contains no output_text")
    return text


def normalize_label(value: Any) -> str:
    label = str(value or "").strip().lower()
    if label not in VALID_LABELS:
        raise ValueError(f"invalid semantic-support label: {value!r}")
    return label


def normalize_confidence(value: Any) -> str:
    confidence = str(value or "low").strip().lower()
    return confidence if confidence in {"high", "medium", "low"} else "low"


def string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = load_jsonl(path)
    result = {str(row["packet_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate packet_id values in {path}")
    return result


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def visible_input_signature(packet: dict[str, Any]) -> str:
    visible = {
        key: value
        for key, value in packet.items()
        if key not in {"packet_id", "schema_version"}
    }
    serialized = json.dumps(
        visible,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    counts = {label: 0 for label in sorted(VALID_LABELS)}
    input_tokens = output_tokens = reasoning_tokens = 0
    for row in rows:
        counts[normalize_label(row.get("label"))] += 1
        if row.get("reused_from_packet_id"):
            continue
        usage = row.get("usage", {})
        input_tokens += int(usage.get("input_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
        details = usage.get("output_tokens_details", {})
        reasoning_tokens += int(details.get("reasoning_tokens", 0) or 0)
    return {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "judge_model": args.model,
        "prompt_version": PROMPT_VERSION,
        "reasoning_effort": args.reasoning_effort,
        "workers": args.workers,
        "n": len(rows),
        "label_counts": counts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "unique_api_call_count": sum(
            not bool(row.get("reused_from_packet_id")) for row in rows
        ),
        "reused_judgment_count": sum(
            bool(row.get("reused_from_packet_id")) for row in rows
        ),
        "store": False,
    }


if __name__ == "__main__":
    main()
