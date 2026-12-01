# GraphWrite-RL

**GraphWrite-RL: Writable Graph Control with Source-Admissible Reinforcement Learning**

Guoliang Xu and James E. Corter · AAAI 2027

GraphWrite-RL learns when to write a relation from a passage it has read and when to query that relation to find more evidence. The Evidence Ledger limits answer citations to the original passages read before answering.

The final 7B policy achieved **45.33 EM and 54.13 F1** on 600 held-out questions across 2WikiMultiHopQA, HotpotQA and MuSiQue. [Model weights](https://huggingface.co/GleonXu/GraphWrite-RL-7B) · [Trajectories and ablation results](results/README.md)

## Run the model

From the repository root, evaluate one HotpotQA question. The evaluator loads the final checkpoint together with its matching LoRA adapter in `lora_adapter/`.

```sh
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('GleonXu/GraphWrite-RL-7B', revision='0f927ef478ef597ba6fd49fd3923e7b8b0f7a15d', local_dir='checkpoints/graphwrite-7b')"
python data/prepare_sources.py --output artifacts/formal
mkdir -p runs/demo
PYTHONPATH=src python scripts/evaluate.py \
  --model checkpoints/graphwrite-7b --nested-lora-adapter-mode require \
  --data-dir artifacts/formal --split-manifest data/evaluation_split_ids.json \
  --candidate-bank data/bank.merged.jsonl --candidate-manifest data/manifest.merged.json \
  --datasets hotpotqa --limit-per-dataset 1 --run-id demo \
  --output-jsonl runs/demo/rows.jsonl --summary-json runs/demo/summary.json
```

## Training

To train your own policy, start Stage A from a local Qwen2.5-7B-Instruct checkpoint and fine-tune it on the released tool-use, citation and recovery demonstrations. Continue from Stage A in Stage B to learn graph-assisted retrieval with GRPO, then from Stage B in Stage C to emphasize answer quality under the same source-support rule. In the paper, Stage A started from a Qwen checkpoint that had already been trained on the tool-action format. [Training code and commands](scripts/README.md) · [Frozen data and action targets](data/README.md)

Table 1 baselines include NaiveGeneration, NaiveRAG, StandardRAG, LightRAG, PathRAG, HyperGraphRAG, Search-R1 and GraphRAG-R1. The additional comparison uses KGEIR.

## License

The code uses the [MIT License](LICENSE). The [data guide](data/README.md) lists the benchmark licenses, and the [model card](https://huggingface.co/GleonXu/GraphWrite-RL-7B) covers the weights.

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
