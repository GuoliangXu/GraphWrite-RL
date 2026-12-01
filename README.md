# GraphWrite-RL

Official implementation of **GraphWrite-RL: Writable Graph Control with Source-Admissible Reinforcement Learning**. Guoliang Xu and James E. Corter, AAAI 2027.

GraphWrite-RL trains an agent to retain relations from passages it has read. The agent can query those relations to find more evidence for a multi-hop question. Its Evidence Ledger restricts final answer citations to original passages read before answering.

## Models and results

| Paper result | Policy | Mean EM | Mean F1 | Resources |
| --- | --- | ---: | ---: | --- |
| Table 1, main comparison | Qwen2.5-7B-Instruct, Stage C | 45.33 | 54.13 | [Final model](https://huggingface.co/GleonXu/GraphWrite-RL-7B) · [600 trajectories](results/trajectories/table1_graphwrite_7b.jsonl.gz) |
| Table 2, Full | Independently trained ablation policy, seed 42 | 45.33 | 53.29 | [600 evaluation records](results/table2/full_seed42.jsonl.gz) |
| Table 2, queryable writes without auxiliary graph credit | Same ablation protocol, graph bonus disabled | 46.00 | 54.94 | [600 evaluation records](results/table2/d4_seed42.jsonl.gz) |

Each comparison uses 200 frozen questions from each of 2WikiMultiHopQA, HotpotQA and MuSiQue. The main model includes an adapter in `lora_adapter/`. The evaluation command below loads it explicitly. The action-format initializer is only used during training.

## Inspect the paper results on CPU

From the repository root, run these commands with Python 3. They use the archived outputs and require no model download.

```sh
python scripts/check_ledger.py
python results/read_results.py verify
python results/read_results.py summary results/table1/in_domain/graphwrite_rl.jsonl.gz
python results/read_results.py summary results/table2/full_seed42.jsonl.gz
```

The first command checks the six controls and 36 traps in the admissibility stress suite. The last two commands reproduce the Table 1 and Table 2 Full scores above. To rerun the stress cases against the source corpus, follow the [evaluation guide](scripts/README.md). The [trajectory guide](results/README.md) identifies which runs contain complete actions and observations and explains how to recover passage text from the frozen source corpus.

The Table 1 baselines are NaiveGeneration, NaiveRAG, StandardRAG, LightRAG, PathRAG, HyperGraphRAG, Search-R1 and GraphRAG-R1. The additional matched comparison uses KGEIR.

## Run the primary policy

The [final policy on Hugging Face](https://huggingface.co/GleonXu/GraphWrite-RL-7B) includes the four model shards and the matching nested adapter. The command below downloads the verified release revision.

Use a Python environment with a compatible PyTorch installation. From the repository root:

```sh
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('GleonXu/GraphWrite-RL-7B', revision='055174d418fa2d877994bf8542f761da73802899', local_dir='checkpoints/graphwrite-7b')"
python data/prepare_sources.py --output artifacts/formal
mkdir -p runs/demo
PYTHONPATH=src python scripts/evaluate.py \
  --model checkpoints/graphwrite-7b --nested-lora-adapter-mode require \
  --data-dir artifacts/formal --split-manifest data/evaluation_split_ids.json \
  --candidate-bank data/bank.merged.jsonl --candidate-manifest data/manifest.merged.json \
  --datasets hotpotqa --limit-per-dataset 1 --run-id demo \
  --output-jsonl runs/demo/rows.jsonl --summary-json runs/demo/summary.json
```

For the full in-domain evaluation, set `--datasets 2wiki hotpotqa musique`, remove `--limit-per-dataset 1`, and choose a fresh output directory. The runner writes the prediction, citations and scoring fields for each question.

## Data and training

The [data guide](data/README.md) lists the frozen question IDs, source revisions, candidate bank and Stage A action targets. Stage A teaches the tool format, citation and recovery. Stages B and C train graph-assisted retrieval and answer generation with the source gate. The [training and evaluation guide](scripts/README.md) lists the commands and environment for each stage. Use the Table 1 targets for the main comparison and the Table 2 targets for the matched ablations.

Stage A starts from a separately trained action-format checkpoint. Supply that checkpoint to `scripts/train_stage_a.sh` as its second argument. This release distributes the final inference policy. The two Stage A datasets contain 27,506 action turns for Table 1 and 27,555 for Table 2, respectively.

## License

Our source code is released under the [MIT License](LICENSE). The benchmark data and source text retain their original licenses. See the [data guide](data/README.md) for attribution and derived data terms. The final checkpoint derives from Qwen2.5-7B-Instruct and is available under Apache 2.0. See the [model card](https://huggingface.co/GleonXu/GraphWrite-RL-7B).

## Citation

If you use GraphWrite-RL in your research, please cite the paper.

```bibtex
@article{xu2027graphwriterl,
  author  = {Xu, Guoliang and Corter, James E.},
  title   = {{GraphWrite-RL}: Writable Graph Control with Source-Admissible Reinforcement Learning},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year    = {2027},
  note    = {Accepted for publication at AAAI-27}
}
```
