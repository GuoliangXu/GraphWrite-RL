#!/usr/bin/env python3
"""Train a small V3.2 action-format warm-start checkpoint from JSONL samples."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage1_sft_obs import NonFiniteTrainingError, train  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"refusing to overwrite existing output: {args.out_dir}")
        shutil.rmtree(args.out_dir)
    samples = load_samples(args.samples)
    if not samples:
        raise RuntimeError(f"no SFT samples loaded from {args.samples}")
    action_counts = Counter()
    for sample in samples:
        completion = str(sample.get("completion", ""))
        try:
            if "<|action|>" in completion:
                payload = completion.split("<|action|>", 1)[1].split("<|/action|>", 1)[0]
            else:
                payload = completion
            action_counts[json.loads(payload).get("type", "unknown")] += 1
        except Exception:
            action_counts["malformed"] += 1

    try:
        curve, n_trainable, lora_audit, rng_seed_audit = train(
            samples=samples,
            model_name=args.model,
            out_dir=str(args.out_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            max_len=args.max_len,
            seed=args.seed,
            dtype=args.dtype,
            grad_ckpt=args.grad_ckpt,
            lora=args.lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    except NonFiniteTrainingError as exc:
        report = build_report(
            args=args,
            samples=samples,
            action_counts=action_counts,
            status="failed_nonfinite",
            curve=exc.curve,
            n_trainable=exc.n_trainable,
            lora_audit={},
            rng_seed_audit={},
            numerical_health=exc.numerical_health,
        )
        write_report(args.report, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), file=sys.stderr, flush=True)
        return 3

    report = build_report(
        args=args,
        samples=samples,
        action_counts=action_counts,
        status="passed",
        curve=curve,
        n_trainable=n_trainable,
        lora_audit=lora_audit,
        rng_seed_audit=rng_seed_audit,
        numerical_health=lora_audit.get("numerical_health") or {},
    )
    write_report(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def build_report(
    *,
    args: argparse.Namespace,
    samples: list[dict],
    action_counts: Counter,
    status: str,
    curve: list[dict],
    n_trainable: int,
    lora_audit: dict,
    rng_seed_audit: dict,
    numerical_health: dict,
) -> dict:
    passed = status == "passed"
    return {
        "schema": "v32_warmstart_sft_train_2",
        "status": status,
        "usable_checkpoint_written": passed,
        "samples": str(args.samples),
        "model": args.model,
        "out_dir": str(args.out_dir),
        "final": str(args.out_dir / "final") if passed else "",
        "n_samples": len(samples),
        "n_trainable": n_trainable,
        "action_counts": dict(sorted(action_counts.items())),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "lr": args.lr,
        "max_len": args.max_len,
        "seed": args.seed,
        "rng_seed_audit": rng_seed_audit,
        "dtype": args.dtype,
        "lora": args.lora,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_adapter_config_path": lora_audit.get("adapter_config_path", ""),
        "lora_adapter_config_audit": lora_audit,
        "numerical_health": numerical_health,
        "curve": curve,
        "contract": "V3.2 action-format warm start; not a final RL result",
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_samples(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
