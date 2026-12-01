#!/usr/bin/env python3
"""Pinned KGEIR prompts with a real shared-corpus retriever.

No model is started here. A separately provisioned OpenAI-compatible local
endpoint and local tokenizer are required. Gold answers are used only after
generation. Every frozen test ID is retained, including failed predictions.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import string
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cograph_r1.retrieval.v32_open import InMemoryOpenRetriever, SourceSpan

UPSTREAM_COMMIT = "c0bf0d2110657e5fcb477e00dda409cdc45cca31"
UPSTREAM_SHA256 = "5968e6d10cb26645619bade6dd873b55a1c3cdfa177404b90a62844b13633d3c"
UPSTREAM_FILE = HERE / "vendor" / "kg_enhanced_mhqa.py"
DATASETS = ("2wiki", "hotpotqa", "musique")
OFFICIAL_FUNCTIONS = {
    "extract_kg_from_paragraphs", "simple_fix_json",
    "identify_missing_information", "reason_over_kg", "print_knowledge_graph",
}


class BudgetExceeded(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_official_functions() -> dict[str, Any]:
    if sha256(UPSTREAM_FILE) != UPSTREAM_SHA256:
        raise ValueError("The pinned upstream source hash changed")
    tree = ast.parse(UPSTREAM_FILE.read_text(encoding="utf-8"))
    # The core dict-graph functions do not use RDFLib. Keep their ASTs exactly
    # as distributed; omit only unused imports and unused entry points.
    nodes = [node for node in tree.body if (
        isinstance(node, ast.Import) and all(a.name in {"json", "re", "ast", "copy"} for a in node.names)
    ) or (isinstance(node, ast.ImportFrom) and node.module == "typing")
       or (isinstance(node, ast.FunctionDef) and node.name in OFFICIAL_FUNCTIONS)]
    found = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    if found != OFFICIAL_FUNCTIONS:
        raise ValueError(f"Upstream function mismatch: {found}")
    namespace: dict[str, Any] = {"print": lambda *args, **kwargs: None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(UPSTREAM_FILE), "exec"), namespace)
    return namespace


def merge_graph(current: dict, incoming: dict, source_paragraphs: list[dict]) -> dict:
    """Preserve entity meanings when a new extraction reuses local e1/e2 IDs."""
    result = copy.deepcopy(current)
    result.setdefault("entities", [])
    result.setdefault("triples", [])
    batch_index = int(result.get("_merge_batches", 0)) + 1
    result["_merge_batches"] = batch_index
    unresolved = result.setdefault("_unresolved_references", [])
    by_name = {str(e.get("name", "")): e for e in result["entities"]}
    used_ids = {str(e.get("id", "")) for e in result["entities"]}
    remap: dict[str, str] = {}
    local_ids: set[str] = set()
    for entity in incoming.get("entities", []):
        name, old_id = str(entity.get("name", "")), str(entity.get("id", ""))
        if not name or not old_id or old_id in local_ids:
            raise ValueError("Malformed or duplicate local entity ID in extracted graph")
        local_ids.add(old_id)
        if name in by_name:
            remap[old_id] = str(by_name[name]["id"])
            # Refinement can discover a new attribute of an existing entity.
            # Keep both values if sources disagree; do not silently overwrite.
            attributes = by_name[name].setdefault("attributes", [])
            for attribute in entity.get("attributes", []):
                if attribute not in attributes:
                    attributes.append(copy.deepcopy(attribute))
            continue
        new_id = f"e{len(used_ids) + 1}"
        while new_id in used_ids:
            new_id = f"e{int(new_id[1:]) + 1}"
        copied = copy.deepcopy(entity)
        copied["id"] = new_id
        result["entities"].append(copied)
        by_name[name] = copied
        used_ids.add(new_id)
        remap[old_id] = new_id
    for triple in incoming.get("triples", []):
        copied = copy.deepcopy(triple)
        for key in ("subject", "object"):
            value = str(copied.get(key, ""))
            if value in remap:
                copied[key] = remap[value]
            elif re.fullmatch(r"e[0-9]+", value):
                # Preserve the generated triple without inventing an entity or
                # accidentally linking this local reference to an older eN.
                replacement = f"unresolved_b{batch_index}_{value}"
                copied[key] = replacement
                unresolved.append({"batch": batch_index, "local_id": value,
                                   "reference": replacement, "role": key,
                                   "triple_index": len(result["triples"])})
        source = str(copied.get("source", ""))
        if source.isdigit() and 1 <= int(source) <= len(source_paragraphs):
            paragraph = source_paragraphs[int(source) - 1]
            copied["source_span_id"] = paragraph["span_id"]
            copied["source"] = str(paragraph.get("source_number", source))
        result["triples"].append(copied)
    return result


class TokenCounter:
    def __init__(self, tokenizer_path: Path):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        if not self.tokenizer.chat_template:
            raise ValueError("A local tokenizer with the served model's chat template is required")

    def text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def prompt(self, text: str) -> int:
        return len(self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True))


class OpenAIClient:
    def __init__(self, args: argparse.Namespace, counter: TokenCounter):
        self.args, self.counter = args, counter
        self.phase = "unknown"
        self.calls: list[dict] = []
        self.total_output_tokens = 0

    def complete(self, prompt: str) -> str:
        if len(self.calls) >= self.args.max_llm_calls:
            raise BudgetExceeded("max_llm_calls")
        count = self.counter.prompt(prompt)
        if count > self.args.max_input_tokens:
            raise BudgetExceeded(f"prompt has {count} tokens, cap is {self.args.max_input_tokens}")
        remaining = self.args.max_total_output_tokens - self.total_output_tokens
        cap = self.args.graph_output_tokens if self.phase == "extract_graph" else self.args.max_output_tokens
        cap = min(cap, remaining)
        if cap <= 0:
            raise BudgetExceeded("max_total_output_tokens")
        payload = {"model": self.args.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": self.args.temperature, "top_p": 1.0, "max_tokens": cap,
                   "seed": self.args.seed, "stream": False}
        event = {"phase": self.phase, "prompt": prompt, "input_tokens_local": count,
                 "output_cap": cap, "started": time.time()}
        self.calls.append(event)
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.args.api_key_env, "")
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(self.args.base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.args.timeout_seconds) as response:
                obj = json.load(response)
            choice = obj["choices"][0]
            if obj.get("model") != self.args.model:
                raise ValueError(f"Served model does not match requested model: {obj.get('model')!r}")
            answer = choice["message"].get("content") or ""
            if not isinstance(answer, str):
                raise ValueError("Endpoint returned a non-text completion")
            usage = obj.get("usage") or {}
            out_tokens = int(usage.get("completion_tokens", self.counter.text(answer)))
            self.total_output_tokens += out_tokens
            event.update(response=answer, usage=usage, output_tokens=out_tokens,
                         served_model=obj.get("model"),
                         finish_reason=choice.get("finish_reason"), elapsed_seconds=time.time() - event["started"])
            return answer
        except Exception as error:
            event.update(error=type(error).__name__, elapsed_seconds=time.time() - event["started"])
            raise


class RetrievalSession:
    def __init__(self, retriever: InMemoryOpenRetriever, counter: Any, k: int):
        self.retriever, self.counter, self.k = retriever, counter, k
        self.paragraphs: list[dict] = []
        self.graph_snapshot: dict = {}
        self.seen: set[str] = set()
        self.calls: list[dict] = []

    def search(self, query: str) -> list[dict]:
        # Extra ranking entries allow exclusion of already exposed documents;
        # exactly top-k NEW sources at most are returned to the model.
        hits = self.retriever.search(query, k=self.k + len(self.seen))
        selected: list[dict] = []
        for hit in hits:
            if hit.span_id in self.seen:
                continue
            source = self.retriever.get(hit.span_id)
            if source is None:
                raise ValueError(f"Retriever returned absent span {hit.span_id}")
            item = {"span_id": source.span_id, "title": source.title,
                    "paragraph_text": source.text, "source_tokens": self.counter.text(source.text),
                    "dataset": source.dataset,
                    "source_number": len(self.paragraphs) + len(selected) + 1}
            selected.append(item)
            self.seen.add(source.span_id)
            if len(selected) == self.k:
                break
        self.paragraphs.extend(selected)
        self.calls.append({"query": query, "source_ids": [x["span_id"] for x in selected]})
        return selected


def missing_query(question: str, missing: dict) -> str:
    terms = []
    for key in ("query_expansion", "missing_entities", "alias_search_terms"):
        for value in missing.get(key, []) or []:
            if isinstance(value, str) and value.strip() and value.strip() not in terms:
                terms.append(value.strip())
    # A single query uses all generated search terms, not gold support IDs.
    return " ".join(terms) if terms else question


def run_pipeline(question: str, llm: Any, retrieval: RetrievalSession,
                 official: dict, max_refinements: int, reason_attempts: int) -> tuple[dict, dict]:
    graph: dict = {"entities": [], "triples": []}

    def extract(paragraphs: list[dict]) -> None:
        nonlocal graph
        llm.phase = "extract_graph"
        new = official["extract_kg_from_paragraphs"](llm, paragraphs)
        if not isinstance(new, dict):
            raise ValueError("Upstream graph extraction did not return an object")
        graph = merge_graph(graph, new, paragraphs)
        retrieval.graph_snapshot = copy.deepcopy(graph)

    def reason() -> dict:
        last_error = "no result"
        for attempt in range(reason_attempts):
            llm.phase = "reason"
            result = official["reason_over_kg"](llm, question, graph, retrieval.paragraphs)
            if isinstance(result, dict) and all(k in result for k in ("answer", "answerable", "reason")):
                if isinstance(result["answerable"], str) and result["answerable"].lower() in {"yes", "no"}:
                    answerable = result["answerable"].lower()
                    answer = result["answer"]
                    if isinstance(result["reason"], str) and (
                        answerable == "no" or (isinstance(answer, (str, int, float)) and str(answer).strip())
                    ):
                        return result
            last_error = "missing or invalid answer/answerable/reason fields"
        raise ValueError(f"reason parsing failed after {reason_attempts} attempts: {last_error}")

    initial = retrieval.search(question)
    if not initial:
        raise ValueError("initial retrieval returned no source passages")
    extract(initial)
    result = reason()
    initial_result = copy.deepcopy(result)
    if result["answerable"].lower() == "yes":
        return result, graph
    for _ in range(max_refinements):
        llm.phase = "identify_gap"
        # Match upstream: its gap-analysis call conditions on initial_result,
        # alongside the updated graph and accumulated retrieved paragraphs.
        missing = official["identify_missing_information"](llm, question, graph, retrieval.paragraphs, initial_result)
        if not isinstance(missing, dict):
            raise ValueError("gap analysis did not return an object")
        added = retrieval.search(missing_query(question, missing))
        if not added:
            break
        extract(added)
        result = reason()
        if result["answerable"].lower() == "yes":
            return result, graph
    # Preserve upstream's final best-effort reasoning after the refinement loop.
    return reason(), graph


def normalize_answer(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(c for c in text if c not in string.punctuation)
    return " ".join(text.split())


def score_answer(prediction: str, gold: Any) -> tuple[float, float]:
    aliases = gold if isinstance(gold, list) else [gold]
    pred = normalize_answer(prediction)
    scores = []
    for answer in aliases:
        truth = normalize_answer(answer)
        p, g = pred.split(), truth.split()
        overlap = sum((Counter(p) & Counter(g)).values())
        f1 = 2 * overlap / (len(p) + len(g)) if p and g and overlap else 0.0
        scores.append((float(bool(pred) and pred == truth), f1))
    return max((s[0] for s in scores), default=0), max((s[1] for s in scores), default=0)


def load_questions(args: argparse.Namespace) -> list[dict]:
    manifest = json.loads(args.split_manifest.read_text())
    rows = []
    for dataset in DATASETS:
        ids = [str(x) for x in manifest[dataset]["test_ids" if args.split == "test" else "formal_train_ids"]]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate split IDs")
        if args.split == "test" and len(ids) != 200:
            raise ValueError(f"formal test requires 200 IDs in {dataset}, found {len(ids)}")
        filename = "questions_test20.jsonl" if args.split == "test" else "questions_train80.jsonl"
        by_id = {str(x.get("question_id") or x.get("qid")): x for x in read_jsonl(args.data_dir / dataset / filename)}
        if args.limit_per_dataset is not None:
            ids = ids[:args.limit_per_dataset]
        for qid in ids:
            original = by_id[qid]
            # No supporting-fact field or row-local context reaches the solver.
            rows.append({"question_id": qid, "dataset": dataset,
                         "question": original["question"], "gold_answer": original["answer"]})
    return rows


def load_retrievers(data_dir: Path) -> dict[str, InMemoryOpenRetriever]:
    result = {}
    for dataset in DATASETS:
        rows = read_jsonl(data_dir / dataset / "source_spans.jsonl")
        spans = [SourceSpan(span_id=str(r["span_id"]), dataset=str(r.get("dataset") or dataset),
                            title=str(r.get("title", "")), text=str(r.get("text") or r.get("passage") or "")) for r in rows]
        result[dataset] = InMemoryOpenRetriever(spans)
    return result


def evaluate_question(row: dict, args: argparse.Namespace, counter: TokenCounter,
                      retrievers: dict, official: dict) -> dict:
    started = time.time()
    llm = OpenAIClient(args, counter)
    retrieval = RetrievalSession(retrievers[row["dataset"]], counter, args.source_k)
    result, graph, error = {}, {}, None
    try:
        result, graph = run_pipeline(row["question"], llm, retrieval, official,
                                     args.max_refinements, args.reason_attempts)
        answer = result.get("answer")
        prediction = str(answer) if answer is not None else ""
        if prediction.strip().lower() in {"none", "null"}:
            prediction = ""
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:600]}
        graph = retrieval.graph_snapshot
        prediction = ""
    em, f1 = score_answer(prediction, row["gold_answer"])
    extraction_diagnostics = []
    for index, call in enumerate(llm.calls):
        if call["phase"] != "extract_graph":
            continue
        raw = call.get("response", "")
        valid_graph = False
        parsed = {}
        try:
            parsed, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
            valid_graph = isinstance(parsed, dict) and isinstance(parsed.get("entities"), list) and isinstance(parsed.get("triples"), list)
        except (ValueError, TypeError):
            pass
        extraction_diagnostics.append({"call_index": index, "complete_graph_json": valid_graph,
            "finish_reason": call.get("finish_reason"), "output_tokens": call.get("output_tokens", 0),
            "declared_entities": len(parsed["entities"]) if valid_graph else None,
            "declared_triples": len(parsed["triples"]) if valid_graph else None})
    unresolved = graph.get("_unresolved_references", [])
    return {"schema": "kgeir_shared_retrieval_eval_v1", "run_id": args.run_id,
            "method": "KGEIR_shared_retrieval", "dataset": row["dataset"], "split": args.split,
            "question_id": row["question_id"], "paired_eval_key": f"{row['dataset']}:{args.split}:{row['question_id']}",
            "question": row["question"], "pred_ans": prediction, "gold_answer": row["gold_answer"],
            "em": em, "f1": f1, "status": "error" if error else "completed", "error": error,
            "model": args.model, "official_result": result, "graph": graph,
            "graph_extraction_diagnostics": extraction_diagnostics,
            "graph_empty_edges": len(graph.get("triples", [])) == 0,
            "unresolved_reference_count": len(unresolved),
            "unresolved_local_id_count": len({(x["batch"], x["local_id"]) for x in unresolved}),
            "source_exposed": retrieval.paragraphs, "retrieval_calls": retrieval.calls,
            "unique_source_tokens": sum(p["source_tokens"] for p in retrieval.paragraphs),
            "llm_calls": llm.calls, "input_tokens_local": sum(c["input_tokens_local"] for c in llm.calls),
            "output_tokens": llm.total_output_tokens, "elapsed_seconds": time.time() - started}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--base-url", required=True, help="Local OpenAI-compatible base URL ending in /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, help="Read completed rows from an identical run into a NEW output directory")
    p.add_argument("--run-id", required=True)
    p.add_argument("--split", choices=["test", "formal_train"], default="test")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit-per-dataset", type=int)
    p.add_argument("--source-k", type=int, default=5)
    p.add_argument("--max-refinements", type=int, default=3)
    p.add_argument("--max-input-tokens", type=int, required=True)
    p.add_argument("--max-output-tokens", type=int, default=512)
    p.add_argument("--graph-output-tokens", type=int, default=4096)
    p.add_argument("--max-total-output-tokens", type=int, default=32768)
    p.add_argument("--max-llm-calls", type=int, default=40)
    p.add_argument("--reason-attempts", type=int, default=3)
    p.add_argument("--timeout-seconds", type=float, default=180)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--api-key-env", default="KGEIR_LOCAL_API_KEY")
    args = p.parse_args(argv)
    if args.smoke:
        if args.split != "formal_train" or not args.limit_per_dataset:
            p.error("smoke requires formal_train and --limit-per-dataset")
    elif args.split != "test" or args.limit_per_dataset is not None:
        p.error("formal run must use the complete frozen test split")
    if not 0 <= args.max_refinements <= 3:
        p.error("max-refinements must be between 0 and 3")
    for key in ("source_k", "max_input_tokens", "max_output_tokens", "graph_output_tokens",
                "max_total_output_tokens", "max_llm_calls", "reason_attempts", "workers"):
        if getattr(args, key) <= 0:
            p.error(f"{key} must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to modify existing output directory {args.output_dir}")
    questions = load_questions(args)
    official = load_official_functions()
    retrievers = load_retrievers(args.data_dir)
    counter = TokenCounter(args.tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(upstream_commit=UPSTREAM_COMMIT, upstream_source_sha256=UPSTREAM_SHA256,
                  wrapper_source_sha256=sha256(Path(__file__)),
                  split_manifest_sha256=sha256(args.split_manifest), expected_count=len(questions),
                  retriever_source_sha256=sha256(ROOT / "src/cograph_r1/retrieval/v32_open.py"),
                  source_sha256={ds: sha256(args.data_dir / ds / "source_spans.jsonl") for ds in DATASETS},
                  questions_sha256={ds: sha256(args.data_dir / ds / (
                      "questions_test20.jsonl" if args.split == "test" else "questions_train80.jsonl"
                  )) for ds in DATASETS},
                  adaptations=["frozen complete split, no gold-based filtering", "shared real corpus retrieval",
                               "bounded reasoning retries", "entity-ID and source-number remapping on graph merge",
                               "retain newly extracted attributes of existing entities",
                               "namespace undeclared local IDs without inventing entities or dropping triples"],
                  source_budget="top-k new raw passages per retrieval; no hidden all-corpus prompt or average-based cap")
    reused = []
    if args.resume_from is not None:
        previous = json.loads((args.resume_from / "manifest.json").read_text())
        ignored = {"run_id", "output_dir", "resume_from", "workers"}
        current_core = {k: v for k, v in config.items() if k not in ignored}
        previous_core = {k: v for k, v in previous.items() if k not in ignored}
        if current_core != previous_core:
            raise ValueError("Resume configuration differs; refusing to mix experiments")
        reused = read_jsonl(args.resume_from / "eval_rows.jsonl")
        old_ids = [(r["dataset"], r["question_id"]) for r in reused]
        valid_ids = {(r["dataset"], r["question_id"]) for r in questions}
        if len(old_ids) != len(set(old_ids)) or not set(old_ids) <= valid_ids:
            raise ValueError("Resume contains duplicate or unknown question IDs")
        # Preserve failures as well as successes; no outcome-based reruns.
        for row in reused:
            row["origin_run_id"] = row.get("origin_run_id", row["run_id"])
            row["run_id"] = args.run_id
    (args.output_dir / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    started, rows = time.time(), []
    with (args.output_dir / "eval_rows.jsonl").open("x", encoding="utf-8") as out:
        reused_ids = {(r["dataset"], r["question_id"]) for r in reused}
        for row in reused:
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_question, row, args, counter, retrievers, official) for row in questions
                       if (row["dataset"], row["question_id"]) not in reused_ids]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                status = {"completed": len(rows), "expected": len(questions),
                          "errors": sum(r["status"] == "error" for r in rows),
                          "elapsed_seconds": time.time() - started}
                tmp = args.output_dir / "progress.tmp"
                tmp.write_text(json.dumps(status) + "\n")
                tmp.replace(args.output_dir / "progress.json")
                print(json.dumps(status), flush=True)
    def metrics(rr):
        graph_calls = [d for r in rr for d in r.get("graph_extraction_diagnostics", [])]
        return {"n": len(rr), "em": 100 * sum(r["em"] for r in rr) / len(rr),
                "f1": 100 * sum(r["f1"] for r in rr) / len(rr),
                "errors": sum(r["status"] == "error" for r in rr),
                "graph_extraction_calls": len(graph_calls),
                "graph_extraction_length_stops": sum(d["finish_reason"] == "length" for d in graph_calls),
                "graph_extraction_incomplete_json": sum(not d["complete_graph_json"] for d in graph_calls),
                "empty_graph_rows": sum(r.get("graph_empty_edges", False) for r in rr),
                "rows_with_unresolved_ids": sum(r.get("unresolved_local_id_count", 0) > 0 for r in rr)}
    summary = {"schema": "kgeir_shared_retrieval_summary_v1", "run_id": args.run_id,
               "complete": len(rows) == len(questions), "expected": len(questions),
               "overall": metrics(rows), "datasets": {ds: metrics([r for r in rows if r["dataset"] == ds]) for ds in DATASETS},
               "elapsed_seconds": time.time() - started,
               "note": "Errors are zero-score rows, not excluded examples. This is a shared-retrieval adaptation, not the original GPT-4o protocol."}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
