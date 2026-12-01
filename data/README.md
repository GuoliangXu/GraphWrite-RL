# Data for GraphWrite-RL

Run the commands below from the repository root. The primary 7B policy and the separately trained ablation policies share the held-out questions, corpus and frozen candidate bank. They use two different Stage A action datasets. Both original action files are included here in compressed form.

## Ready-to-use files

| File | Contents |
|---|---|
| `evaluation_split_ids.json` | Ordered question IDs for 800 training and 200 held-out questions per benchmark. The full three-benchmark split has 2,400 training and 600 held-out questions. |
| `bank.merged.jsonl` | All 10,746 candidate records: 4,584 from 2WikiMultiHopQA, 3,405 from HotpotQA and 2,757 from MuSiQue. Each record retains the original relation, source ID, quote and character offsets. |
| `manifest.merged.json` | Frozen extractor and bank metadata. The relative paths in this original manifest record provenance. Pass the two files in this directory explicitly to the evaluator. |
| `stage_a/table1.jsonl.gz` | 27,506 supervised action turns used for the primary cross-method model (Table 1, 54.13 F1). |
| `stage_a/table2.jsonl.gz` | 27,555 supervised action turns used for the separately trained ablation and stability runs (Table 2 Full, 53.29 F1). |
| `passage_attribution.csv.gz` | Corpus span IDs, source titles and Wikipedia article links for crediting excerpts. |
| `admissibility_stress/` | Frozen test cases and outcomes for the Evidence Ledger stress suite. |

## Questions and source passages

The following command downloads seven source files pinned to specific upstream commits and reconstructs the exact in-domain inputs. It needs Python and curl. The optional cache avoids repeat downloads. All nine generated JSONL files are checked against the SHA256 recorded at the experiment freeze before they are installed.

```bash
python data/prepare_sources.py --output work/corpora --cache work/downloads
```

Each corpus directory contains `source_spans.jsonl`, `questions_train80.jsonl` and `questions_test20.jsonl`. The three source files contain 6,119, 9,811 and 11,656 passages for 2Wiki, HotpotQA and MuSiQue respectively. Gold answers and supporting-passage labels in the question files are for training and evaluation. At inference the policy obtains passages by searching and reading. Input URLs and file digests are recorded in [source_checksums.json](source_checksums.json).

## Stage A action data

For an existing training run, decompress the file corresponding to the paper table:

```bash
mkdir -p work/stage_a
gzip -dc data/stage_a/table1.jsonl.gz > work/stage_a/table1.jsonl
gzip -dc data/stage_a/table2.jsonl.gz > work/stage_a/table2.jsonl
```

Each JSONL record contains the chat history (`messages`) and one supervised JSON action (`completion`). Both uncompressed file digests match the original training records. See [checksums.json](stage_a/checksums.json).

| Policy | Source-only | Graph navigation | Rejected-write recovery | Total |
|---|---:|---:|---:|---:|
| Primary (Table 1) | 12,000 | 1,106 | 14,400 | 27,506 |
| Ablations (Table 2) | 12,000 | 1,155 | 14,400 | 27,555 |

In the source-only trajectories, the policy searches for and reads each of two supporting passages, then answers with citations. A source-supported bridge between those passages produces a seven-action graph-navigation trajectory when it passes the version's relevance check. The original primary run admitted 158 such questions (131/21/6 across 2Wiki/HotpotQA/MuSiQue). The later ablation runs admitted 165 (131/27/7). In the recovery trajectories a rejected write appears in the history. Supervision resumes at the next source search. Each file is ordered by the three trajectory types above, then by benchmark within each type.

To reconstruct either dataset from the verified question and source files:

```bash
PYTHONPATH=src python scripts/prepare_parquet.py --data-dir work/corpora \
  --split-manifest data/evaluation_split_ids.json --out-dir work/formal \
  --prefix formal --splits formal_train test
bash scripts/build_stage_a.sh work/formal/formal_mixed_formal_train_n2400.parquet \
  work/corpora work/rebuilt/table1 table1
bash scripts/build_stage_a.sh work/formal/formal_mixed_formal_train_n2400.parquet \
  work/corpora work/rebuilt/table2 table2
```

## Sources, attribution and licenses

Guoliang Xu and James E. Corter contributed the GraphWrite-RL split, action supervision and extraction pipeline. The actions are scripted from benchmark training questions, gold answers and supporting passages. Candidate records contain extracted relations and short source excerpts. Upstream text, questions and annotations retain their respective licenses. Passage IDs and article titles are preserved so original contributors can be identified.

- **HotpotQA:** Zhilin Yang and colleagues distribute the questions and processed Wikipedia under CC BY-SA 4.0. The adapted HotpotQA portions of the released data use that same license. [Dataset and citation](https://hotpotqa.github.io/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **MuSiQue:** Harsh Trivedi and colleagues distribute the dataset under CC BY 4.0. [Dataset and citation](https://github.com/StonyBrookNLP/musique) · [License](licenses/MuSiQue-CC-BY-4.0.txt)
- **2WikiMultiHopQA:** Xanh Ho and colleagues provide the dataset and construction tools in their Apache-2.0 repository. Its sources include Wikidata and Wikipedia. Wikipedia passages retain their applicable attribution and share-alike terms. [Dataset and citation](https://github.com/Alab-NII/2wikimultihop) · [Upstream license](licenses/2wikimultihop-Apache-2.0.txt)
- **Preprocessed inputs:** GraphRAG-R1 supplies the source corpus and question order for 2Wiki and MuSiQue. HippoRAG supplies their supporting annotations and the 1,000 HotpotQA examples with contexts. The preparation script fixes the revisions and records the transformations. [GraphRAG-R1](https://github.com/ycygit/GraphRAG-R1) · [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) · [Upstream license notices](licenses/)
- **Wikipedia:** Article links in the passage attribution file identify the contributors through each article's history. The data reproduce excerpts, normalize some text and add relation or supervision annotations. [Wikimedia terms of use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)

When using these data, please cite [GraphWrite-RL](../README.md#citation) and the relevant benchmark papers listed above.
