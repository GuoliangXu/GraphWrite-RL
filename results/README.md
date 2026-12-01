# Evaluation results and trajectories

From the repository root, verify the archives and reproduce the two GraphWrite-RL F1 values with Python 3. No GPU or model download is required.

```sh
python results/read_results.py verify
python results/read_results.py summary results/table1/in_domain/graphwrite_rl.jsonl.gz
python results/read_results.py summary results/table2/full_seed42.jsonl.gz
```

The first evaluation reports 54.13 F1 for the primary policy. The second reports 53.29 F1 for the separately trained full policy used in the controlled ablations. Each uses the same 600 questions, 200 per dataset. In scored files the EM and F1 fields are fractions. The summary command reports points on the 0–100 scale. The field `paired_eval_key` identifies the same question across runs. Some paired differences in the paper use unrounded scores.

[Table 2 paired intervals](table2_paired_intervals.csv) contains the archived bootstrap contrasts by dataset and overall. Differences in EM, F1 and support are on a 0–1 scale. Multiply by 100 for paper-scale points.

## Recorded GraphWrite-RL trajectories

| File in `trajectories/` | Coverage | Contents |
| --- | ---: | --- |
| `table1_graphwrite_7b.jsonl.gz` | 600 questions, 3,438 turns | Every recorded action, raw action string, arguments, observation, answer and citation from the primary policy's separate trace-capture run. All 600 answers, F1 scores, retrieved IDs, ledger IDs, added edges and cited IDs agree with the primary evaluation rows. |
| `heuristic.jsonl.gz` | 600 questions | SFT plus the fixed first-eligible write/use rule. The file includes each action and observation, marks the forced actions, and records the final answer and citations. |
| `drop50.jsonl.gz` | 600 questions | Every recorded action and observation under random candidate deletion at inference. Control metadata records the actual mask setting. |
| `replay_visible_masked.jsonl.gz` | 211 pairs, 422 branch traces | Shared-prefix replay on questions where the reference policy wrote and queried a relation. The two branches, recorded actions, observations and final scores are paired within each row. |

Passage text is stored by reference wherever an observation contains a search snippet, read passage, or quoted evidence. Each `$span` reference stores the frozen source ID, a half-open character interval, the text normalization and the SHA256 of the observed text. These references were expanded during export and compared with the recorded observations for every turn. This preserves the passage actually shown to the policy without copying the same source many times. Read a file directly to inspect actions, ranks, source IDs and answers. To recover the observation text, prepare the [frozen source corpora](../data/) and point `--corpora` at the directory containing `2wiki/source_spans.jsonl`, `hotpotqa/source_spans.jsonl`, and `musique/source_spans.jsonl`.

```sh
python results/read_results.py expand results/trajectories/table1_graphwrite_7b.jsonl.gz \
  --corpora /path/to/corpora --id 2wiki:test:2wiki:q:800
```

Omit `--id` to expand all records as JSONL. UTF-8 digests are verified when expanding. `fold_whitespace` first collapses runs of whitespace to single spaces before applying the character interval.

## Scored outputs

- **Table 1.** `table1/in_domain/` covers the primary GraphWrite-RL policy, Search-R1, and the six retrieval controls. `table1/popqa/` contains 1,000 PopQA rows per file. Schemas preserve recorded predictions, EM, F1, SBERT similarity, source IDs and any available raw generations. Some baseline schemas do not record a per-turn observation. The archived GraphRAG-R1 PopQA file is explicitly labelled `graphrag_r1_native_reference`. The public bundle does not identify an in-domain 600-row run for the retrained GraphRAG-R1 result of 45.58 F1.
- **Table 2.** `table2/` contains 11 sets of 600 scored records, including the seven configurations in the paper and four additional diagnostics or replications. Each has a prediction and measured outcomes for each question. The recorded row fields do not include full turn-by-turn observations for all eleven runs.
- **Additional comparisons.** `controls/heuristic.jsonl.gz` and `drop50.jsonl.gz` contain per-question outcomes for the two trajectory sets above. `kgeir.jsonl.gz` contains all 600 records of the prompt-based KGEIR comparison, including 63 pipeline failures scored as zero. It preserves retrieval queries, exposed source order and text references, graph, model-call phases and responses, and per-question answers and scores. All 3,648 recorded model prompts can be recovered exactly. Supply the [pinned original prompt source](https://github.com/TiandaSun/KGEIR/blob/c0bf0d2110657e5fcb477e00dda409cdc45cca31/kg_enhanced_mhqa.py) to the same expand command via `--kgeir-source /path/to/kg_enhanced_mhqa.py`. The reader loads the templates without executing that module and checks the SHA256 of every restored prompt.
- **Semantic evaluation.** `controls/cited_source_judgments.jsonl.gz` contains 600 labels per reward variant, scored on the cited sources. Fully supported counts are 215 for full credit and 139 for F1-only. `controls/visible_source_judgments.jsonl.gz` contains 600 labels per system, scored on sources visible before answering. Fully supported counts are 211 for GraphWrite-RL and 177 for Search-R1. These are different evaluation protocols.

| Published Table 2 condition | File in `table2/` |
| --- | --- |
| Full | `full_seed42.jsonl.gz` |
| Text only | `t0_seed42.jsonl.gz` |
| Masked edge candidates | `p0_seed42.jsonl.gz` |
| Write feedback without queryable writes | `w0_seed42.jsonl.gz` |
| Queryable writes without auxiliary graph credit | `d4_seed42.jsonl.gz` |
| F1-only reward | `d1_seed42.jsonl.gz` |
| SFT only | `d0_fullenv_seed42.jsonl.gz` |

[manifest.json](manifest.json) lists coverage, file hashes and the original input hash for each archive. The private machine paths, service request IDs and runtime-only metadata in the original job records have been excluded from the export.

## Benchmark attribution

These experiments use the questions and source collections of [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) (Ho et al., 2020), [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018), [MuSiQue](https://github.com/StonyBrookNLP/musique) (Trivedi et al., 2022), and [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) (Mallen et al., 2023). Existing questions and passages, including Wikipedia contributions, retain their original terms. HotpotQA and its processed Wikipedia corpus are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). MuSiQue is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our exported fields pair the original items with generated actions, answers, and observed metrics.

Please cite [GraphWrite-RL](../README.md#citation) when using the released trajectories or evaluation results.
