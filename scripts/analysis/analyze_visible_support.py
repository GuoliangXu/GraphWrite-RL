#!/usr/bin/env python3
"""Summarize completed cross-method judgments and paired strict-support CIs."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

LABELS = {"fully_supported", "partially_supported", "unsupported", "unjudgeable"}

def read(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def quantile(values, p):
    pos=(len(values)-1)*p
    lo=int(pos); hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)

def paired_ci(deltas, rng, reps):
    counts=Counter(deltas)
    values=sorted(counts)
    weights=[counts[v] for v in values]
    n=len(deltas)
    # Resampling the paired {-1,0,+1} differences is equivalent to
    # resampling question IDs and then taking the difference of rates.
    bs=sorted(100*sum(rng.choices(values,weights=weights,k=n))/n for _ in range(reps))
    return [quantile(bs,.025),quantile(bs,.975)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--packets",type=Path,required=True)
    ap.add_argument("--private-map",type=Path,required=True)
    ap.add_argument("--judgments",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--bootstrap-replicates",type=int,default=20000)
    ap.add_argument("--seed",type=int,default=20261026)
    a=ap.parse_args()
    packets,private,judgments=read(a.packets),read(a.private_map),read(a.judgments)
    pp={p["packet_id"]:p for p in packets}; mm={p["packet_id"]:p for p in private}
    jj={p["packet_id"]:p for p in judgments}
    if len(pp)!=len(packets) or len(mm)!=len(private) or len(jj)!=len(judgments):
        raise ValueError("Duplicate packet IDs")
    if set(pp)!=set(mm) or set(pp)!=set(jj) or len(pp)!=1200:
        raise ValueError("Incomplete or mismatched packet set")
    bad=[p for p in judgments if p.get("status")!="completed" or p.get("label") not in LABELS]
    if bad:
        raise ValueError(f"{len(bad)} judgments are incomplete/invalid; refusing final statistics")
    model=set(j.get("judge_model") for j in judgments)
    rubric=set(j.get("prompt_version") for j in judgments)
    effort=set(j.get("reasoning_effort") for j in judgments)
    if model!={"gpt-5.4-2026-03-05"} or rubric!={"semantic_support_v1"} or effort!={"low"}:
        raise ValueError("Unexpected judge configuration")
    joined=[]
    pairs=defaultdict(dict)
    for pid,m in mm.items():
        p,j=pp[pid],jj[pid]
        r={"packet_id":pid,"method":m["method"],"dataset":m["dataset"],
           "paired_eval_key":m["paired_eval_key"],"label":j["label"],
           "strict_support":int(j["label"]=="fully_supported"),
           "answer_empty":not p["model_answer"].strip(),"zero_sources":not p["sources"],
           "em":m["em"],"f1":m["f1"]}
        joined.append(r); pairs[r["paired_eval_key"]][r["method"]]=r
    if len(pairs)!=600 or any(set(x)!={"GraphWrite-RL","Search-R1"} for x in pairs.values()):
        raise ValueError("Expected 600 paired two-method questions")
    rates=[]
    for group in ["overall","2wiki","hotpotqa","musique"]:
        for method in ["GraphWrite-RL","Search-R1"]:
            rr=[r for r in joined if r["method"]==method and (group=="overall" or r["dataset"]==group)]
            c=Counter(r["label"] for r in rr)
            rates.append({"group":group,"method":method,"n":len(rr),
                "strict_support_rate":100*c["fully_supported"]/len(rr),
                **{label:c[label] for label in sorted(LABELS)},
                "empty_answers":sum(r["answer_empty"] for r in rr),
                "zero_sources":sum(r["zero_sources"] for r in rr),
                "mean_em":100*sum(r["em"] for r in rr)/len(rr),
                "mean_f1":100*sum(r["f1"] for r in rr)/len(rr)})
    rng=random.Random(a.seed); differences=[]
    for group in ["overall","2wiki","hotpotqa","musique"]:
        subset=[pair for key,pair in sorted(pairs.items()) if group=="overall" or pair["GraphWrite-RL"]["dataset"]==group]
        deltas=[p["GraphWrite-RL"]["strict_support"]-p["Search-R1"]["strict_support"] for p in subset]
        ci=paired_ci(deltas,rng,a.bootstrap_replicates)
        differences.append({"group":group,"n_pairs":len(subset),
            "difference_pp":100*sum(deltas)/len(deltas),"ci95_low":ci[0],"ci95_high":ci[1],
            "ours_only_supported":sum(d==1 for d in deltas),"search_only_supported":sum(d==-1 for d in deltas)})
    if a.output_dir.exists():
        raise FileExistsError("Refusing to overwrite analysis directory")
    a.output_dir.mkdir(parents=True)
    for name,data in [("metrics.csv",rates),("paired_differences.csv",differences),("per_example.csv",joined)]:
        with (a.output_dir/name).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={"n_packets":1200,"n_pairs":600,"judge_model":next(iter(model)),
        "prompt_version":next(iter(rubric)),"reasoning_effort":"low",
        "metric":"strict semantic support from raw source text actually displayed before answer",
        "denominator_policy":"All 600 questions per method, including empty answers and source-free packets",
        "bootstrap":{"paired":True,"replicates":a.bootstrap_replicates,"seed":a.seed,"interval":"percentile"},
        "rates":rates,"paired_differences":differences,
        "input_hashes":{str(p):digest(p) for p in [a.packets,a.private_map,a.judgments]},
        "comparison_note":"New common exposed-source protocol; not the prior cited-only Full versus F1-only evaluation."}
    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
