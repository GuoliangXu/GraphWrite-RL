#!/usr/bin/env python3
"""CPU-only final KGEIR summary. Refuses incomplete runs and existing outputs.

No model/API imports or calls. The Table 1 GraphWrite-RL reference is read
from the already-validated 600-row primary-policy score map. Failed KGEIR
questions remain zero-score rows in all denominators.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import string

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("2wiki", "hotpotqa", "musique")

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def jsonl(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def frozen_scorer(path):
    names={"_normalize_answer","compute_f1","exact_match"}
    tree=ast.parse(Path(path).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names: raise ValueError("Frozen scorer functions missing")
    ns={"re":re,"string":string,"Counter":Counter}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
    return ns

def score(prediction,gold,scorer):
    aliases=gold if isinstance(gold,list) else [gold]
    prediction=str(prediction or "")
    if not scorer["_normalize_answer"](prediction): return 0.0,0.0
    return (max((float(scorer["exact_match"](prediction,str(g or ""))) for g in aliases),default=0.0),
            max((scorer["compute_f1"](prediction,str(g or "")) for g in aliases),default=0.0))

def numeric(value):
    x=float(value)
    if not math.isfinite(x): raise ValueError("Nonfinite metric")
    return x

def paired_ci(deltas,rng,reps):
    counts=Counter(deltas);values=sorted(counts);weights=[counts[v] for v in values];n=len(deltas)
    sampled=sorted(100*sum(rng.choices(values,weights=weights,k=n))/n for _ in range(reps))
    def q(p):
        x=(len(sampled)-1)*p;i=int(x);j=min(i+1,len(sampled)-1)
        return sampled[i]+(sampled[j]-sampled[i])*(x-i)
    return q(.025),q(.975)

def error_category(error):
    if not error: return "none"
    kind=str(error.get("type","unknown"));msg=str(error.get("message",""))
    if kind=="BudgetExceeded":
        if "max_llm_calls" in msg: return "budget_llm_calls"
        if "max_total_output_tokens" in msg: return "budget_output_tokens"
        if "prompt has" in msg: return "budget_input_tokens"
        return "budget_other"
    if kind=="HTTPError": return "http"
    if kind in {"URLError","TimeoutError"}: return "transport_or_timeout"
    if kind=="JSONDecodeError" or "reason parsing failed" in msg: return "json_or_reason_schema"
    if any(x in msg for x in ["graph extraction did not return", "gap analysis did not return", "entity ID"]):
        return "graph_or_gap_schema"
    return kind

def compact_resource(row):
    calls=row.get("llm_calls",[]);extract=row.get("graph_extraction_diagnostics",[])
    local=sum(int(c.get("input_tokens_local",0)) for c in calls)
    output=sum(int(c.get("output_tokens",0)) for c in calls)
    if local!=int(row.get("input_tokens_local",0)) or output!=int(row.get("output_tokens",0)):
        raise ValueError("Recorded token totals disagree with call records")
    reported=[c["usage"] for c in calls if isinstance(c.get("usage"),dict) and c["usage"]]
    return {"llm_calls":len(calls),"calls_with_errors":sum(bool(c.get("error")) for c in calls),
        "input_tokens_local":local,"output_tokens":output,"server_usage_calls":len(reported),
        "input_tokens_server_reported":sum(int(u.get("prompt_tokens",0)) for u in reported),
        "output_tokens_server_reported":sum(int(u.get("completion_tokens",0)) for u in reported),
        "length_stop_calls":sum(c.get("finish_reason")=="length" for c in calls),
        "extraction_calls":len(extract),
        "extraction_length_stops":sum(c.get("finish_reason")=="length" for c in extract),
        "extraction_incomplete_json":sum(not c.get("complete_graph_json",False) for c in extract),
        "empty_edge_graph":bool(row.get("graph_empty_edges",False)),
        "unresolved_reference_count":int(row.get("unresolved_reference_count",0)),
        "retrieval_calls":len(row.get("retrieval_calls",[])),
        "unique_source_tokens":int(row.get("unique_source_tokens",0)),
        "question_elapsed_seconds":numeric(row.get("elapsed_seconds",0)),
        "call_phase_counts":dict(Counter(c.get("phase","unknown") for c in calls))}

def resources(rows):
    integer_fields=["llm_calls","calls_with_errors","input_tokens_local","output_tokens","server_usage_calls",
        "input_tokens_server_reported","output_tokens_server_reported","length_stop_calls","extraction_calls",
        "extraction_length_stops","extraction_incomplete_json","unresolved_reference_count","retrieval_calls",
        "unique_source_tokens"]
    res={field:sum(r["resource"][field] for r in rows) for field in integer_fields}
    res.update(n=len(rows),terminal_error_rows=sum(r["status"]=="error" for r in rows),
        error_categories=dict(Counter(r["error_category"] for r in rows if r["status"]=="error")),
        empty_answer_rows=sum(r["answer_empty"] for r in rows),
        empty_edge_graph_rows=sum(r["resource"]["empty_edge_graph"] for r in rows),
        rows_with_length_stop=sum(r["resource"]["length_stop_calls"]>0 for r in rows),
        rows_with_incomplete_graph_json=sum(r["resource"]["extraction_incomplete_json"]>0 for r in rows),
        mean_llm_calls=res["llm_calls"]/len(rows),
        mean_input_tokens_local=res["input_tokens_local"]/len(rows),
        mean_output_tokens=res["output_tokens"]/len(rows),
        median_question_elapsed_seconds=statistics.median(r["resource"]["question_elapsed_seconds"] for r in rows))
    phases=Counter()
    for r in rows: phases.update(r["resource"]["call_phase_counts"])
    res["call_phase_counts"]=dict(phases)
    return res

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir",type=Path,required=True)
    ap.add_argument("--exit-code-file",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--ours-csv",type=Path,required=True)
    ap.add_argument("--scorer-source",type=Path,default=ROOT/"src/cograph_r1/reward/compute.py")
    ap.add_argument("--bootstrap-replicates",type=int,default=20000)
    ap.add_argument("--seed",type=int,default=20261026)
    a=ap.parse_args()
    if a.output_dir.exists(): raise FileExistsError("Refusing to modify an existing analysis directory")
    # Gate before reading predictions or computing any score.
    if not a.exit_code_file.is_file() or a.exit_code_file.read_text().strip()!="0":
        raise RuntimeError("Formal run has not ended successfully; no partial metrics will be reported")
    manifest_path=a.run_dir/"manifest.json";summary_path=a.run_dir/"summary.json";rows_path=a.run_dir/"eval_rows.jsonl"
    manifest,recorded=read_json(manifest_path),read_json(summary_path)
    if manifest.get("smoke") or manifest.get("split")!="test" or manifest.get("expected_count")!=600:
        raise ValueError("This is not the complete formal 600-question test run")
    if recorded.get("complete") is not True or recorded.get("expected")!=600 or recorded.get("overall",{}).get("n")!=600:
        raise ValueError("Formal completion summary is missing or incomplete")
    if recorded.get("run_id")!=manifest.get("run_id"): raise ValueError("Manifest/summary run IDs differ")
    for ds in DATASETS:
        if recorded.get("datasets",{}).get(ds,{}).get("n")!=200:
            raise ValueError("Formal summary must contain 200 cases in every dataset")
    with a.ours_csv.open() as f:
        ours=[dict(r,em=numeric(r["em"]),f1=numeric(r["f1"])) for r in csv.DictReader(f) if r["method"]=="GraphWrite-RL"]
    om={r["paired_eval_key"]:r for r in ours}
    if len(ours)!=600 or len(om)!=600 or Counter(r["dataset"] for r in ours)!=Counter({d:200 for d in DATASETS}):
        raise ValueError("Invalid primary-policy reference coverage")
    reference_f1=100*sum(r["f1"] for r in ours)/600
    if not 54.125<=reference_f1<54.135:
        raise ValueError("Reference is not the Table 1 54.13 F1 policy; refusing Table 2 or other checkpoint mixing")
    scorer=frozen_scorer(a.scorer_source);compact=[];seen=set()
    for r in jsonl(rows_path):
        key=r["paired_eval_key"]
        if key in seen: raise ValueError("Duplicate KGEIR evaluation key")
        seen.add(key)
        if key not in om or r["dataset"]!=om[key]["dataset"] or r["split"]!="test":
            raise ValueError("KGEIR and primary-policy questions do not match")
        if r.get("run_id")!=manifest["run_id"]: raise ValueError("Row run ID differs from manifest")
        if r.get("status") not in {"completed","error"}: raise ValueError("Unexpected terminal status")
        pred=str(r.get("pred_ans") or "")
        if r["status"]=="error":
            if not r.get("error") or pred.strip(): raise ValueError("Failure row is not a zero-answer terminal record")
            em,f1=0.0,0.0
        else:
            if r.get("error"): raise ValueError("Completed row contains a terminal error")
            em,f1=score(pred,r["gold_answer"],scorer)
        if abs(em-numeric(r["em"]))>1e-10 or abs(f1-numeric(r["f1"]))>1e-10:
            raise ValueError(f"Frozen-score mismatch at {key}; no final analysis written")
        compact.append({"paired_eval_key":key,"dataset":r["dataset"],"status":r["status"],
            "error_category":error_category(r.get("error")),"answer_empty":not pred.strip(),
            "kgeir_em":em,"kgeir_f1":f1,"ours_em":om[key]["em"],"ours_f1":om[key]["f1"],
            "resource":compact_resource(r)})
    if len(compact)!=600 or seen!=set(om) or Counter(r["dataset"] for r in compact)!=Counter({d:200 for d in DATASETS}):
        raise ValueError("Incomplete row coverage; no partial metrics will be reported")
    compact.sort(key=lambda r:r["paired_eval_key"])
    metrics=[];deltas=[];quality={};rng=random.Random(a.seed)
    for group in ("overall",*DATASETS):
        rr=[r for r in compact if group=="overall" or r["dataset"]==group]
        vals={"group":group,"n":len(rr)}
        saved=recorded["overall"] if group=="overall" else recorded["datasets"][group]
        for metric in ("em","f1"):
            vals["GraphWrite-RL_"+metric]=100*sum(r["ours_"+metric] for r in rr)/len(rr)
            vals["KGEIR_"+metric]=100*sum(r["kgeir_"+metric] for r in rr)/len(rr)
            if abs(vals["KGEIR_"+metric]-numeric(saved[metric]))>1e-8:
                raise ValueError("Completed summary does not agree with independently checked rows")
            diff=[r["ours_"+metric]-r["kgeir_"+metric] for r in rr]
            lo,hi=paired_ci(diff,rng,a.bootstrap_replicates)
            deltas.append({"group":group,"metric":metric,"n_pairs":len(rr),
                "difference_ours_minus_kgeir_pp":100*sum(diff)/len(diff),"ci95_low":lo,"ci95_high":hi})
        metrics.append(vals);quality[group]=resources(rr)
    files=[manifest_path,summary_path,rows_path,a.exit_code_file,a.ours_csv,a.scorer_source]
    report={"complete":True,"n_pairs":600,"reference":"Table 1 GraphWrite-RL primary policy, 54.13 F1",
        "run_id":manifest["run_id"],"metrics":metrics,"paired_differences":deltas,"resources_and_failures":quality,
        "wall_clock_elapsed_seconds":recorded.get("elapsed_seconds"),
        "run_budget":{k:manifest.get(k) for k in ["model","source_k","max_refinements","max_input_tokens",
            "max_output_tokens","graph_output_tokens","max_total_output_tokens","max_llm_calls","reason_attempts","temperature","seed"]},
        "bootstrap":{"replicates":a.bootstrap_replicates,"seed":a.seed,"method":"paired percentile over frozen question keys"},
        "independent_frozen_scorer_verified_rows":600,"error_denominator_policy":"All terminal failures retained as zero scores; no failed question removed or outcome-based rerun.",
        "diagnostic_note":"Incomplete graph extraction, output length stops and empty-edge graphs are reported separately; a completed valid answer retains its frozen score. Server token totals cover only calls with recorded usage; local prompt-token totals are a separate field.",
        "input_sha256":{str(p):digest(p) for p in files}}
    a.output_dir.mkdir(parents=True,exist_ok=False)
    for name,data in [("metrics.csv",metrics),("paired_differences.csv",deltas)]:
        with (a.output_dir/name).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (a.output_dir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    with (a.output_dir/"paired_rows.jsonl").open("x") as f:
        for r in compact: f.write(json.dumps(r,sort_keys=True)+"\n")
    print(json.dumps({"metrics":metrics,"paired_differences":deltas,"output_dir":str(a.output_dir)},indent=2))

if __name__=="__main__":
    main()
