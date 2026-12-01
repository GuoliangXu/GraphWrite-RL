#!/usr/bin/env python3
"""Rebuild the frozen question and passage JSONL files from pinned upstream data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Iterable


def fetch_inputs(cache: Path, manifest: dict) -> None:
    for name, spec in manifest.items():
        path = cache / name
        if path.is_file() and sha256_file(path) == spec["sha256"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            fetched = Path(temp) / path.name
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "2", "--output", str(fetched), spec["url"]], check=True)
            if sha256_file(fetched) != spec["sha256"]:
                raise ValueError(f"Upstream checksum mismatch: {name}")
            fetched.replace(path)


def load_corpus_docs(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    docs = obj.get("docs") if isinstance(obj, dict) else obj
    if not isinstance(docs, list):
        raise ValueError(f"Corpus docs must be a list: {path}")
    return [d for d in docs if isinstance(d, dict)]


def load_questions(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(obj, list):
        return [q for q in obj if isinstance(q, dict)]
    if isinstance(obj, dict) and isinstance(obj.get("questions"), list):
        return [q for q in obj["questions"] if isinstance(q, dict)]
    raise ValueError(f"Unsupported question format: {path}")


def iter_source_records(
    dataset: str,
    docs: list[dict[str, Any]],
    corpus_path: Path,
) -> Iterable[dict[str, Any]]:
    corpus_hash = sha256_file(corpus_path)
    for i, doc in enumerate(docs):
        raw_idx = str(doc.get("idx", i))
        yield {
            "span_id": f"{dataset}:doc:{raw_idx}",
            "dataset": dataset,
            "doc_idx": raw_idx,
            "title": str(doc.get("title", "")),
            "text": str(doc.get("text") or doc.get("passage") or ""),
            "passage": str(doc.get("passage") or doc.get("text") or ""),
            "extracted_entities": doc.get("extracted_entities") or [],
            "extracted_triples": doc.get("extracted_triples") or [],
            "source_corpus": "graphrag_r1_public",
            "source_corpus_sha256": corpus_hash,
        }


def iter_question_records(
    dataset: str,
    questions: list[dict[str, Any]],
    *,
    split: str,
    offset: int,
) -> Iterable[dict[str, Any]]:
    for j, q in enumerate(questions):
        i = offset + j
        yield {
            "question_id": str(q.get("id") or q.get("_id") or f"{dataset}:q:{i}"),
            "dataset": dataset,
            "split": split,
            "question_index": i,
            "question": str(q.get("question", "")),
            "answer": str(q.get("answer") or q.get("label") or ""),
            "label": str(q.get("label") or q.get("answer") or ""),
            "source_corpus": "graphrag_r1_public",
            "hidden_labels": {},
        }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_hidden_labels(
    dataset: str,
    row: dict[str, Any],
    support_index: dict[str, Any],
) -> dict[str, Any]:
    if dataset in {"2wiki", "hotpotqa"}:
        support_titles = [
            str(item[0])
            for item in row.get("supporting_facts", [])
            if isinstance(item, list) and item
        ]
        support_span_ids = span_ids_for_titles(support_titles, support_index)
        labels: dict[str, Any] = {
            "support_titles": support_titles,
            "support_span_ids": support_span_ids,
            "support_label_source": "hipporag_reproduce",
        }
        if dataset == "2wiki":
            labels["critical_edges"] = row.get("evidences", [])
            labels["critical_edge_ids"] = row.get("evidences_id", [])
        return labels

    if dataset == "musique":
        support_paragraphs = [
            p for p in row.get("paragraphs", [])
            if isinstance(p, dict) and p.get("is_supporting")
        ]
        support_titles = [str(p.get("title", "")) for p in support_paragraphs]
        support_span_ids = []
        for p in support_paragraphs:
            sid = span_id_for_title_text(
                str(p.get("title", "")),
                str(p.get("paragraph_text", "")),
                support_index,
            )
            if sid:
                support_span_ids.append(sid)
        return {
            "support_titles": support_titles,
            "support_span_ids": dedupe_keep_order(support_span_ids),
            "question_decomposition": row.get("question_decomposition", []),
            "support_label_source": "hipporag_reproduce",
        }

    return {}


def build_source_index(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_title: dict[str, list[str]] = {}
    by_title_text: dict[tuple[str, str], str] = {}
    for row in rows:
        sid = str(row["span_id"])
        title = inferred_title(row)
        text = str(row.get("text") or row.get("passage") or "")
        by_title.setdefault(norm_title(title), []).append(sid)
        by_title_text[(norm_title(title), norm_text(text))] = sid
    return {"by_title": by_title, "by_title_text": by_title_text}


def inferred_title(row: dict[str, Any]) -> str:
    """Return the best available title for a source row.

    Some packaged HotpotQA corpora store ``title = "No title"`` and place the
    real Wikipedia title on the first line of ``text`` / ``passage``. Support
    facts are keyed by that real title, so exact matching on the literal title
    field produces zero labels.
    """

    title = str(row.get("title", "")).strip()
    if title and norm_title(title) not in {"no title", "none", "null"}:
        return title
    text = str(row.get("text") or row.get("passage") or "").strip()
    first_line = text.splitlines()[0].strip() if text else ""
    return first_line or title


def span_ids_for_titles(titles: Iterable[str], support_index: dict[str, Any]) -> list[str]:
    out: list[str] = []
    by_title = support_index["by_title"]
    for title in titles:
        out.extend(by_title.get(norm_title(title), []))
    return dedupe_keep_order(out)


def span_id_for_title_text(title: str, text: str, support_index: dict[str, Any]) -> str | None:
    key = (norm_title(title), norm_text(text))
    sid = support_index["by_title_text"].get(key)
    if sid:
        return sid
    candidates = support_index["by_title"].get(norm_title(title), [])
    return candidates[0] if len(candidates) == 1 else None


def norm_question(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def norm_title(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def norm_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def write_hotpotqa(rows: list[dict], out_dir: Path) -> None:
    expected = 1000
    span_index: dict[tuple[str, str], str] = {}
    spans: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    missing_support: list[dict[str, Any]] = []

    for idx, row in enumerate(rows[:expected]):
        context_map: dict[str, str] = {}
        for title, sentences in row.get("context", []):
            text = context_text(title, sentences)
            key = (norm(title), norm(text))
            span_id = span_index.get(key)
            if span_id is None:
                span_id = f"hotpotqa:doc:{len(spans)}"
                span_index[key] = span_id
                spans.append(
                    {
                        "dataset": "hotpotqa",
                        "span_id": span_id,
                        "title": str(title),
                        "text": text,
                        "source_corpus": "hipporag_reproduce_hotpotqa_context",
                        "source_row_id": str(row.get("_id") or idx),
                    }
                )
            context_map[norm(title)] = span_id

        support_titles = []
        support_sentence_ids = []
        support_span_ids = []
        for fact in row.get("supporting_facts", []):
            if not isinstance(fact, list) or not fact:
                continue
            title = str(fact[0])
            support_titles.append(title)
            if len(fact) > 1:
                support_sentence_ids.append([title, fact[1]])
            span_id = context_map.get(norm(title))
            if span_id and span_id not in support_span_ids:
                support_span_ids.append(span_id)
            elif not span_id:
                missing_support.append(
                    {
                        "row_index": idx,
                        "question_id": str(row.get("_id") or f"hotpotqa:q:{idx}"),
                        "missing_support_title": title,
                    }
                )

        questions.append(
            {
                "dataset": "hotpotqa",
                "question_id": str(row.get("_id") or f"hotpotqa:q:{idx}"),
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "type": row.get("type"),
                "level": row.get("level"),
                "hidden_labels": {
                    "support_titles": dedupe_keep_order(support_titles),
                    "support_sentence_ids": support_sentence_ids,
                    "support_span_ids": support_span_ids,
                    "support_label_source": "hipporag_reproduce_context_supporting_facts",
                },
                "initial_edges": [],
            }
        )

    train_rows = questions[: 800]
    test_rows = questions[800 : expected]
    write_jsonl(out_dir / "source_spans.jsonl", spans)
    write_jsonl(out_dir / "questions_train80.jsonl", train_rows)
    write_jsonl(out_dir / "questions_test20.jsonl", test_rows)


def context_text(title: str, sentences: Any) -> str:
    if isinstance(sentences, list):
        body = " ".join(str(s).strip() for s in sentences if str(s).strip())
    else:
        body = str(sentences or "").strip()
    return f"{title}\n{body}".strip()


def norm(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def build_corpus(dataset: str, cache: Path, output: Path) -> None:
    hippo_name = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa", "musique": "musique"}[dataset]
    labels = json.loads((cache / "hipporag" / f"{hippo_name}.json").read_text(encoding="utf-8"))
    if dataset == "hotpotqa":
        write_hotpotqa(labels, output)
        return
    dataset_dir = cache / "upstream" / ("2wikimultihop" if dataset == "2wiki" else "musique")
    corpus_file = dataset_dir / "Corpus.json"
    spans = list(iter_source_records(dataset, load_corpus_docs(corpus_file), corpus_file))
    write_jsonl(output / "source_spans.jsonl", spans)
    index = build_source_index(spans)
    lookup = {norm_question(row["question"]): extract_hidden_labels(dataset, row, index) for row in labels}
    questions = load_questions(dataset_dir / "Question.json")
    for split, subset, offset in [("train80", questions[:800], 0), ("test20", questions[800:], 800)]:
        records = list(iter_question_records(dataset, subset, split=split, offset=offset))
        for row in records:
            row["hidden_labels"] = lookup.get(norm_question(row["question"]), {})
        write_jsonl(output / f"questions_{split}.jsonl", records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Reusable cache for the seven upstream JSON files")
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("source_checksums.json").read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        cache = args.cache or staging / "downloads"
        fetch_inputs(cache, spec["upstream_files"])
        for dataset, expected in spec["output_sha256"].items():
            folder = staging / dataset
            folder.mkdir()
            build_corpus(dataset, cache, folder)
            for stem, expected_hash in expected.items():
                if sha256_file(folder / f"{stem}.jsonl") != expected_hash:
                    raise ValueError(f"Output checksum mismatch: {dataset}/{stem}.jsonl")
        for dataset, expected in spec["output_sha256"].items():
            destination = output / dataset
            destination.mkdir(exist_ok=True)
            for stem in expected:
                name = stem + ".jsonl"
                (staging / dataset / name).replace(destination / name)
    print("Verified all nine files against the frozen question and corpus hashes.")


if __name__ == "__main__":
    main()
