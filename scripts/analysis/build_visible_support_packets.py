#!/usr/bin/env python3
"""Recover source text displayed by existing runs; never executes an LM or judge.

Remote mode reads preserved traces/corpus and the original prompt formatter. It
uses only the original tokenizer to prove that no context compaction was needed,
with max_new_tokens as an upper bound for every recorded generated action.
Local packet mode blinds the normalized rows and validates paired coverage.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any

SEED = 20261026
PURE_FUNCTIONS = {
    "v32_system_prompt", "format_v32_state_for_prompt", "compact_v32_obs_text",
    "_source_candidate_hint_text", "format_v32_observation_turn",
    "_next_action_guidance_from_state", "_intervention_disabled_for_state",
    "_next_action_guidance_no_intervention", "_has_raw_source_ledger_entries",
    "_edge_selectivity_guidance", "_post_intervention_status",
}

def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def original_formatter(path):
    tree = ast.parse(Path(path).read_text())
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in PURE_FUNCTIONS:
            kept.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("V32_") for t in node.targets):
            # The retained original assignments are prompt strings, not imports.
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                kept.append(node)
    found = {n.name for n in kept if isinstance(n, ast.FunctionDef)}
    if not PURE_FUNCTIONS <= found:
        raise ValueError(f"Missing formatter functions: {PURE_FUNCTIONS-found}")
    names = {n.attr for n in ast.walk(ast.Module(body=kept, type_ignores=[]))
             if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "ActionType"}
    ns = {"json": json, "Any": Any,
          "ActionType": SimpleNamespace(**{n: SimpleNamespace(value=n.lower()) for n in names})}
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(path), "exec"), ns)
    return ns

def add_piece(pieces, sid, title, text, origin):
    if not text:
        return
    entry = pieces.setdefault(sid, {"source_id": sid, "title": title, "chunks": [], "origins": []})
    if any(text in prev for prev in entry["chunks"]):
        entry["origins"].append(origin)
        return
    entry["chunks"] = [prev for prev in entry["chunks"] if prev not in text]
    entry["chunks"].append(text)
    entry["origins"].append(origin)

def recover_ours(trace_path, formatter_path, tokenizer_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
    fmt = original_formatter(formatter_path)
    result, maxima = [], []
    for tr in rows(trace_path):
        cfg = tr["generation_config"]
        system = fmt["v32_system_prompt"](allow_intervention=True, disable_ledger_admissibility=False, text_only_search=False)
        state = {"query": tr["row"]["question"], "step": 0, "t_max": tr["env_config"]["t_max"],
                 "source_k": tr["env_config"]["source_k"], "history": [], "source_candidates": [],
                 "edge_candidates": [], "evidence_ledger": {"entries": []}, "kg_context": {"edges": []},
                 "action_constraints": {"intervene_edge_available": True, "commit_edge_available": False,
                                        "freeform_intervention_available": False, "intervene_edge_blocked_until": None}}
        initial = tok.apply_chat_template([{"role": "system", "content": system},
                 {"role": "user", "content": fmt["format_v32_state_for_prompt"](state)}],
                 tokenize=False, add_generation_prompt=True)
        upper = len(tok.encode(initial, add_special_tokens=False))
        threshold = cfg["max_model_len"]-cfg["max_new_tokens"]-1
        peak = upper
        source_candidates, edge_candidates, ledger, pieces = {}, {}, {}, {}
        cooldown = False
        for action in tr["actions"]:
            # If even the generation-length upper bound fits, the original
            # compaction branches could not have executed at this step.
            if upper > threshold:
                raise ValueError(f"Compaction unresolved for {tr['paired_eval_key']}: {upper}>{threshold}")
            if action["type"] == "answer":
                break
            obs = action["observation"]
            if action["type"] == "retrieve_source":
                for hit in obs.get("results", []):
                    if isinstance(hit, dict) and hit.get("span_id"):
                        source_candidates[hit["span_id"]] = hit
                # compact_v32_obs_text displays only the first five and 100 chars.
                for hit in obs.get("results", [])[:5]:
                    if isinstance(hit, dict) and hit.get("span_id"):
                        add_piece(pieces, hit["span_id"], hit.get("title", ""), str(hit.get("snippet", ""))[:100],
                                  {"turn": action["turn"], "operation": "search", "display_chars": 100})
            if action["type"] == "read_source" and obs.get("validated") and obs.get("source"):
                src = obs["source"]
                ledger[src["span_id"]] = src
                cooldown = False
                for candidate in obs.get("edge_candidates", []):
                    edge_candidates[candidate["candidate_id"]] = candidate
                add_piece(pieces, src["span_id"], src.get("title", ""), str(src.get("text", ""))[:420],
                          {"turn": action["turn"], "operation": "read", "display_chars": 420})
            if action["type"] in {"intervene_edge", "commit_edge"} and obs.get("error"):
                cooldown = True
            if obs.get("added") and obs.get("edge"):
                state["kg_context"]["edges"].append(obs["edge"])
            state["history"].append({"action": {"type": action["type"], **action["args"]}, "observation": obs})
            state["step"] = action["turn"]
            state["source_candidates"] = list(source_candidates.values())
            state["edge_candidates"] = list(edge_candidates.values())
            state["evidence_ledger"]["entries"] = list(ledger.values())
            state["action_constraints"] = {"intervene_edge_available": not cooldown,
                "commit_edge_available": not cooldown and bool(edge_candidates),
                "freeform_intervention_available": False,
                "intervene_edge_blocked_until": "read_source" if cooldown else None}
            rendered = fmt["format_v32_observation_turn"](state, obs)
            # All model-generated action spans are bounded by the original cap.
            observation_tokens = len(tok.encode(rendered, add_special_tokens=False))
            if observation_tokens > cfg["max_input_tokens"]:
                raise ValueError(f"Fresh observation exceeds input window: {tr['paired_eval_key']}")
            upper += cfg["max_new_tokens"] + observation_tokens
            peak = max(peak, upper)
        ev = tr["eval_row"]
        if tr["final_answer"] != ev["prediction"]:
            raise ValueError("Trace/final answer mismatch")
        maxima.append(peak)
        result.append({"method": "GraphWrite-RL", "paired_eval_key": tr["paired_eval_key"],
            "dataset": tr["dataset"], "question": tr["row"]["question"], "answer": tr["final_answer"],
            "em": ev["em"], "f1": ev["f1"], "sources": list(pieces.values()),
            "recovery": {"kind": "recorded_tool_observations_with_original_formatter", "no_compaction_proved": True,
                         "context_token_upper_bound": peak, "compaction_threshold": threshold}})
    return result, {"n": len(result), "max_context_token_upper_bound": max(maxima),
                    "formatter_sha256": sha(formatter_path), "trace_sha256": sha(trace_path),
                    "tokenizer_json_sha256": sha(Path(tokenizer_path)/"tokenizer.json")}

def clean(x):
    return "\n".join(line.rstrip() for line in str(x or "").splitlines()).strip()

def recover_search(eval_path, corpus_root, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    corpus = {}
    input_files = []
    for record in manifest["source_files"]:
        original = Path(record["path"])
        ds = original.parent.name
        p = Path(corpus_root)/ds/"source_spans.jsonl"
        actual = sha(p)
        if actual != record["sha256"]:
            raise ValueError(f"Original Search-R1 source hash mismatch: {ds}")
        input_files.append({"dataset": ds, "sha256": actual})
        for i, row in enumerate(rows(p), 1):
            sid = str(row.get("span_id") or row.get("id") or f"{ds}:{i}")
            corpus[f"{ds}:{sid}"] = {"title": clean(row.get("title") or row.get("doc_title")),
                "text": clean(row.get("text") or row.get("passage") or row.get("content"))}
    result = []
    for row in rows(eval_path):
        pieces = {}
        ids = row["retrieved_passage_ids"]
        for sid in ids:
            src = corpus[sid]
            add_piece(pieces, sid, src["title"], src["text"],
                      {"operation": "search", "display": "full text returned by frozen service"})
        word_count = sum(len(corpus[sid]["text"].split()) for sid in ids)
        if word_count != row["tokens_exposed"]:
            raise ValueError(f"Search-R1 exposed-text count mismatch: {row['paired_eval_key']}")
        result.append({"method": "Search-R1", "paired_eval_key": row["paired_eval_key"],
            "dataset": row["dataset"], "question": row["question"], "answer": row["prediction"],
            "em": row["em"], "f1": row["f1"], "sources": list(pieces.values()),
            "recovery": {"kind": "saved_retrieved_ids_plus_hash_identical_original_service_corpus", "exposed_text_word_count_matches": True}})
    return result, {"n": len(result), "eval_sha256": sha(eval_path), "corpus_files": input_files,
                    "cache_manifest_sha256": sha(manifest_path)}

def build_packets(normalized, output):
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    all_rows = normalized["rows"]
    by_method = {}
    for row in all_rows:
        m = by_method.setdefault(row["method"], {})
        if row["paired_eval_key"] in m:
            raise ValueError("Duplicate method/question")
        m[row["paired_eval_key"]] = row
    sets = [set(m) for m in by_method.values()]
    if len(by_method) < 2 or any(s != sets[0] for s in sets):
        raise ValueError("Unpaired inputs")
    rng = random.Random(SEED)
    packets, private = [], []
    for method in sorted(by_method):
        for key, row in sorted(by_method[method].items()):
            if any(other[key]["question"] != row["question"] for other in by_method.values()):
                raise ValueError("Question text differs across methods")
            pid = f"gsp-{rng.getrandbits(128):032x}"
            sources = [{"source_number": i+1, "title": src["title"], "text": "\n\n".join(src["chunks"])}
                       for i, src in enumerate(row["sources"])]
            packets.append({"schema_version": "v4_semantic_support_packet_v1", "packet_id": pid,
                            "question": row["question"], "model_answer": row["answer"], "sources": sources})
            private.append({"packet_id": pid, "method": method, "paired_eval_key": key,
                            "dataset": row["dataset"], "em": row["em"], "f1": row["f1"],
                            "recovery": row["recovery"], "source_provenance": row["sources"]})
    rng.shuffle(packets)
    out.mkdir(parents=True)
    for name, data in [("packets.jsonl", packets), ("private_map.jsonl", private)]:
        with (out/name).open("x") as f:
            for row in data: f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")
    manifest = {"protocol": "raw source text actually displayed before final answer; generated graph state excluded",
                "n_packets": len(packets), "n_pairs": len(sets[0]), "methods": {m: len(x) for m,x in by_method.items()},
                "empty_answers": sum(not p["model_answer"].strip() for p in packets),
                "zero_source_packets": sum(not p["sources"] for p in packets), "judge_called": False,
                "input_recovery": normalized["manifest"], "seed": SEED,
                "packet_sha256": sha(out/"packets.jsonl"), "private_sha256": sha(out/"private_map.jsonl"),
                "note": "New cross-method evidence protocol; prior cited-only 35.83% is not a directly comparable row."}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--normalized")
    ap.add_argument("--output")
    ap.add_argument("--ours-trace")
    ap.add_argument("--formatter")
    ap.add_argument("--tokenizer")
    ap.add_argument("--search-rows")
    ap.add_argument("--search-corpus")
    ap.add_argument("--search-cache-manifest")
    args=ap.parse_args()
    if args.normalized:
        build_packets(json.loads(Path(args.normalized).read_text()), args.output)
        return
    ours, om=recover_ours(args.ours_trace, args.formatter, args.tokenizer)
    search, sm=recover_search(args.search_rows, args.search_corpus, args.search_cache_manifest)
    print(json.dumps({"rows": ours+search, "manifest": {"ours": om, "search": sm}}, ensure_ascii=False))

if __name__ == "__main__":
    main()
