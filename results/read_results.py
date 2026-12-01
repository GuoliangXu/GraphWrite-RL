"""Inspect scored examples or expand a saved trajectory against the frozen source text."""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parent


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check():
    manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest:
        path = RESULTS / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"{path}: archive digest mismatch")
        counts = Counter()
        keys = set()
        for row in records(path):
            key = row.get("judgment_key") or row["paired_eval_key"]
            if key in keys:
                raise ValueError(f"{path}: duplicate key {key}")
            keys.add(key)
            counts[row["dataset"]] += 1
        if len(keys) != item["examples"] or counts != item["by_dataset"]:
            raise ValueError(f"{path}: question coverage mismatch")
    print(f"Verified {len(manifest)} archives.")


def summary(path):
    rows = list(records(path))
    if not rows or not all("em" in r and "f1" in r for r in rows):
        raise ValueError("Use a scored file with EM and F1 fields.")
    print("dataset        n       EM       F1")
    for label in sorted({r["dataset"] for r in rows}) + ["overall"]:
        subset = [r for r in rows if label == "overall" or r["dataset"] == label]
        em = 100 * mean(r["em"] for r in subset)
        f1 = 100 * mean(r["f1"] for r in subset)
        print(f"{label:<12} {len(subset):>3}  {em:7.2f}  {f1:7.2f}")


def load_spans(directory):
    files = sorted(directory.glob("*/source_spans.jsonl"))
    if not files:
        raise ValueError(f"No <dataset>/source_spans.jsonl files under {directory}")
    spans = {}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["span_id"] in spans:
                    raise ValueError(f"Duplicate span {row['span_id']}")
                spans[row["span_id"]] = row["text"]
    return spans


def expand(value, spans):
    if isinstance(value, list):
        return [expand(item, spans) for item in value]
    if not isinstance(value, dict):
        return value
    if "$span" not in value:
        return {key: expand(item, spans) for key, item in value.items()}
    text = spans[value["$span"]]
    if value["normalization"] == "fold_whitespace":
        text = " ".join(text.split())
    elif value["normalization"] != "verbatim":
        raise ValueError(f"Unrecognized normalization: {value['normalization']}")
    text = text[value["start"]:value["end"]]
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != value["sha256"]:
        raise ValueError(f"Passage digest mismatch for {value['$span']}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("verify", help="check file hashes and per-dataset coverage")
    score = cmds.add_parser("summary", help="print EM and F1 on a 0–100 scale")
    score.add_argument("file", type=Path)
    cmd = cmds.add_parser("expand", help="write expanded JSONL to stdout")
    cmd.add_argument("file", type=Path)
    cmd.add_argument("--corpora", required=True, type=Path)
    cmd.add_argument("--id", help="print just this paired_eval_key")
    cmd.add_argument("--kgeir-source", type=Path,
                     help="restore KGEIR prompts using the pinned upstream kg_enhanced_mhqa.py")
    args = parser.parse_args()
    if args.command == "verify":
        check()
    elif args.command == "summary":
        summary(args.file)
    else:
        spans = load_spans(args.corpora)
        prompt_templates = None
        if args.kgeir_source:
            from kgeir_prompts import restore_model_prompts, templates
            prompt_templates = templates(args.kgeir_source)
        emitted = 0
        for row in records(args.file):
            if args.id is None or row["paired_eval_key"] == args.id:
                resolved = expand(row, spans)
                if prompt_templates is not None:
                    restore_model_prompts(resolved, prompt_templates)
                print(json.dumps(resolved, ensure_ascii=False))
                emitted += 1
        if emitted == 0:
            sys.exit("No matching example.")


if __name__ == "__main__":
    main()
