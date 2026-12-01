#!/usr/bin/env python3
"""Merge, inventory, and verify formal veRL FSDP LoRA checkpoints."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer


SHARD_NAME = re.compile(r"model_world_size_(?P<world_size>[1-9][0-9]*)_rank_(?P<rank>[0-9]+)\.pt")
MODEL_SHARD_NAME = re.compile(r"model-(?P<rank>[0-9]{5})-of-(?P<total>[0-9]{5})\.safetensors")
MANIFEST_SCHEMA = "v4_verl_fsdp_lora_merge_manifest_2"
MERGER_IDENTITY_SCHEMA = "v4_verl_merger_implementation_identity_1"
EXPECTED_VERL_VERSION = "0.9.0.dev0"
VERL_BASE_MODEL_MERGER_MODULE = "verl.model_merger.base_model_merger"
VERL_BASE_MODEL_MERGER_SOURCE = "verl/model_merger/base_model_merger.py"
EXPECTED_VERL_BASE_MODEL_MERGER_SHA256 = (
    "f1f81e1df85eed3d2aeff33c62a19f2f9150beb43f1a3407d4ea77c1438d5db9"
)
TEST_IDENTITY_OVERRIDE_ENV = "V4_TEST_ONLY_MERGER_IDENTITY_JSON"
REQUIRED_OUTPUT_CHECKS = {
    "config_json": True,
    "hf_config_loadable": True,
    "tokenizer": True,
    "hf_tokenizer_loadable": True,
    "model_weights": True,
    "model_safetensors_valid": True,
    "model_index_exact": True,
    "lora_adapter_config": True,
    "lora_adapter_weights": True,
    "lora_adapter_safetensors_valid": True,
}


class MergeValidationError(ValueError):
    """Raised when an input or exported checkpoint violates the formal contract."""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--merge-manifest", type=Path)
    ap.add_argument("--actor-dir", type=Path)
    ap.add_argument("--target-dir", type=Path)
    ap.add_argument("--expected-target-dir", type=Path)
    ap.add_argument("--out-manifest", type=Path)
    ap.add_argument("--expected-r", type=int, required=True)
    ap.add_argument("--expected-alpha", type=int, required=True)
    args = ap.parse_args()
    if args.verify_only:
        if args.merge_manifest is None or args.expected_target_dir is None:
            ap.error("--verify-only requires --merge-manifest and --expected-target-dir")
    elif args.actor_dir is None or args.target_dir is None or args.out_manifest is None:
        ap.error("merge requires --actor-dir, --target-dir, and --out-manifest")
    return args


def path_exists_or_symlink(path: Path) -> bool:
    return os.path.lexists(path)


def require_nonempty_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise MergeValidationError(f"{label} is missing or empty: {path}")


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    require_nonempty_file(path, label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MergeValidationError(f"cannot parse {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise MergeValidationError(f"{label} must be a JSON object: {path}")
    return payload


def validate_safe_tree(root: Path, label: str) -> tuple[Path, list[Path]]:
    lexical_root = Path(os.path.abspath(root))
    if lexical_root.is_symlink():
        raise MergeValidationError(f"{label} root must not be a symlink: {lexical_root}")
    if not lexical_root.is_dir():
        raise MergeValidationError(f"{label} directory is missing: {lexical_root}")
    try:
        resolved_root = lexical_root.resolve(strict=True)
    except OSError as exc:
        raise MergeValidationError(f"cannot resolve {label} root {lexical_root}: {exc}") from exc

    files: list[Path] = []
    for path in sorted(lexical_root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise MergeValidationError(f"{label} tree contains a symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise MergeValidationError(f"{label} tree contains a non-regular entry: {path}")
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(resolved_root)
        except (OSError, ValueError) as exc:
            raise MergeValidationError(
                f"{label} inventoried file resolves outside its root: {path}"
            ) from exc
        files.append(resolved)
    return resolved_root, files


def validate_local_hf_assets(directory: Path, label: str) -> None:
    try:
        AutoConfig.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise MergeValidationError(f"{label} AutoConfig local load failed: {exc}") from exc
    try:
        AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise MergeValidationError(f"{label} AutoTokenizer local load failed: {exc}") from exc


def choose_tokenizer_file(directory: Path, label: str) -> Path:
    tokenizer_json = directory / "tokenizer.json"
    tokenizer_config = directory / "tokenizer_config.json"
    if tokenizer_json.is_file():
        load_json_object(tokenizer_json, f"{label} tokenizer.json")
        return tokenizer_json
    load_json_object(tokenizer_config, f"{label} tokenizer_config.json")
    return tokenizer_config


def validate_actor_checkpoint(actor_dir: Path) -> Path:
    actor_dir, _ = validate_safe_tree(actor_dir, "actor")
    metadata = actor_dir / "huggingface"
    if not metadata.is_dir():
        raise MergeValidationError(f"actor huggingface metadata directory is missing: {metadata}")
    load_json_object(metadata / "config.json", "actor huggingface config.json")
    choose_tokenizer_file(metadata, "actor huggingface")
    validate_local_hf_assets(metadata, "actor huggingface")

    shards_by_world_size: dict[int, dict[int, Path]] = {}
    for path in actor_dir.iterdir():
        match = SHARD_NAME.fullmatch(path.name)
        if match is None:
            continue
        require_nonempty_file(path, "actor FSDP shard")
        world_size = int(match.group("world_size"))
        rank = int(match.group("rank"))
        ranks = shards_by_world_size.setdefault(world_size, {})
        if rank in ranks:
            raise MergeValidationError(
                f"actor FSDP shard rank is duplicated for world size {world_size}: {rank}"
            )
        ranks[rank] = path

    if not shards_by_world_size:
        raise MergeValidationError(f"actor FSDP shards are missing: {actor_dir}")
    if len(shards_by_world_size) != 1:
        observed = ", ".join(str(size) for size in sorted(shards_by_world_size))
        raise MergeValidationError(f"actor FSDP shard world sizes are inconsistent: {observed}")
    world_size, ranks = next(iter(shards_by_world_size.items()))
    expected_ranks = set(range(world_size))
    if set(ranks) != expected_ranks:
        observed = ", ".join(str(rank) for rank in sorted(ranks))
        expected = ", ".join(str(rank) for rank in sorted(expected_ranks))
        raise MergeValidationError(
            f"actor FSDP shards are incomplete: expected ranks [{expected}], observed [{observed}]"
        )
    return actor_dir


def safetensor_keys(path: Path, label: str) -> list[str]:
    require_nonempty_file(path, label)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
    except Exception as exc:
        raise MergeValidationError(f"{label} is not valid safetensors: {path}: {exc}") from exc
    if not keys:
        raise MergeValidationError(f"{label} safetensors contains no tensor keys: {path}")
    return keys


def validate_indexed_model_shards(target_dir: Path) -> None:
    index_path = target_dir / "model.safetensors.index.json"
    index = load_json_object(index_path, "merged model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise MergeValidationError("merged model.safetensors.index.json weight_map must be nonempty")

    referenced: set[str] = set()
    totals: set[int] = set()
    ranks: set[int] = set()
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise MergeValidationError(
                "merged model.safetensors.index.json weight_map has an invalid tensor name"
            )
        if not isinstance(shard_name, str) or Path(shard_name).name != shard_name:
            raise MergeValidationError(
                "merged model.safetensors.index.json weight_map shard values must be safe basenames"
            )
        match = MODEL_SHARD_NAME.fullmatch(shard_name)
        if match is None:
            raise MergeValidationError(
                "merged model.safetensors.index.json weight_map shard values must match "
                "model-NNNNN-of-NNNNN.safetensors"
            )
        rank = int(match.group("rank"))
        total = int(match.group("total"))
        if rank < 1 or rank > total:
            raise MergeValidationError(
                "merged model.safetensors.index.json weight_map has an invalid shard rank"
            )
        referenced.add(shard_name)
        ranks.add(rank)
        totals.add(total)
    if len(totals) != 1:
        raise MergeValidationError(
            "merged model.safetensors.index.json shard totals are inconsistent"
        )
    total = next(iter(totals))
    expected_names = {
        f"model-{rank:05d}-of-{total:05d}.safetensors" for rank in range(1, total + 1)
    }
    if ranks != set(range(1, total + 1)) or referenced != expected_names:
        raise MergeValidationError(
            "merged model.safetensors.index.json weight_map must reference complete ranks 1..N exactly"
        )

    actual_paths = sorted(target_dir.glob("model-*.safetensors"))
    actual_names = {path.name for path in actual_paths}
    if actual_names != expected_names:
        raise MergeValidationError(
            "merged model shard set does not exactly match the indexed shard set"
        )

    actual_tensor_map: dict[str, str] = {}
    for path in actual_paths:
        for tensor_name in safetensor_keys(path, "merged model shard"):
            if tensor_name in actual_tensor_map:
                raise MergeValidationError(
                    f"model tensor is duplicated across shards: {tensor_name}"
                )
            actual_tensor_map[tensor_name] = path.name
    if actual_tensor_map != weight_map:
        raise MergeValidationError(
            "model tensor mapping does not exactly match model.safetensors.index.json weight_map"
        )


def validate_merged_output(
    target_dir: Path, *, expected_r: int, expected_alpha: int
) -> tuple[Path, dict[str, bool]]:
    target_dir, _ = validate_safe_tree(target_dir, "target")
    load_json_object(target_dir / "config.json", "merged config.json")
    choose_tokenizer_file(target_dir, "merged")
    validate_local_hf_assets(target_dir, "merged")
    validate_indexed_model_shards(target_dir)

    adapter_dir = target_dir / "lora_adapter"
    adapter_config = load_json_object(
        adapter_dir / "adapter_config.json", "merged LoRA adapter config"
    )
    if adapter_config.get("r") != expected_r:
        raise MergeValidationError(
            f"LoRA adapter r mismatch: expected {expected_r}, got {adapter_config.get('r')}"
        )
    if adapter_config.get("lora_alpha") != expected_alpha:
        raise MergeValidationError(
            "LoRA adapter alpha mismatch: "
            f"expected {expected_alpha}, got {adapter_config.get('lora_alpha')}"
        )
    safetensor_keys(
        adapter_dir / "adapter_model.safetensors", "merged LoRA adapter weights"
    )
    return target_dir, dict(REQUIRED_OUTPUT_CHECKS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_merger_identity() -> tuple[str, str, str]:
    override_raw = os.environ.get(TEST_IDENTITY_OVERRIDE_ENV, "").strip()
    if not override_raw:
        return "formal_pinned", EXPECTED_VERL_VERSION, EXPECTED_VERL_BASE_MODEL_MERGER_SHA256
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        raise MergeValidationError(
            f"{TEST_IDENTITY_OVERRIDE_ENV} is test-only and is forbidden outside pytest"
        )
    try:
        override = json.loads(override_raw)
    except json.JSONDecodeError as exc:
        raise MergeValidationError(f"cannot parse {TEST_IDENTITY_OVERRIDE_ENV}: {exc}") from exc
    required = {"version", "source_file_sha256"}
    if not isinstance(override, dict) or set(override) != required:
        raise MergeValidationError(
            f"{TEST_IDENTITY_OVERRIDE_ENV} must be a JSON object with exactly {sorted(required)}"
        )
    version = override["version"]
    source_sha256 = override["source_file_sha256"]
    if not isinstance(version, str) or not version.strip():
        raise MergeValidationError("test-only expected veRL version must be a nonempty string")
    if not isinstance(source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None:
        raise MergeValidationError("test-only expected merger SHA256 must be 64 lowercase hex digits")
    return "pytest_only_override", version, source_sha256


def validate_merger_implementation() -> dict[str, str]:
    policy, expected_version, expected_source_sha256 = expected_merger_identity()
    try:
        version = importlib_metadata.version("verl")
    except importlib_metadata.PackageNotFoundError as exc:
        raise MergeValidationError("installed veRL distribution metadata is missing") from exc
    try:
        spec = importlib_util.find_spec(VERL_BASE_MODEL_MERGER_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError) as exc:
        raise MergeValidationError(
            f"cannot resolve {VERL_BASE_MODEL_MERGER_MODULE}: {exc}"
        ) from exc
    if spec is None or not isinstance(spec.origin, str):
        raise MergeValidationError(
            f"cannot resolve source file for {VERL_BASE_MODEL_MERGER_MODULE}"
        )
    source_path = Path(spec.origin).resolve()
    require_nonempty_file(source_path, "veRL base_model_merger source")
    source_sha256 = sha256_file(source_path)
    if version != expected_version:
        raise MergeValidationError(
            f"veRL version mismatch: expected {expected_version}, got {version}"
        )
    if source_sha256 != expected_source_sha256:
        raise MergeValidationError(
            "veRL base_model_merger source SHA256 mismatch: "
            f"expected {expected_source_sha256}, got {source_sha256}"
        )
    return {
        "schema": MERGER_IDENTITY_SCHEMA,
        "policy": policy,
        "distribution": "verl",
        "version": version,
        "module": VERL_BASE_MODEL_MERGER_MODULE,
        "source_file": VERL_BASE_MODEL_MERGER_SOURCE,
        "source_file_sha256": source_sha256,
    }


def inventory_tree(root: Path, label: str) -> dict[str, Any]:
    root, files = validate_safe_tree(root, label)
    records = [
        {
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(files, key=lambda item: item.relative_to(root).as_posix())
    ]
    aggregate = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"files": records, "aggregate_sha256": aggregate}


def merge_checkpoint(
    actor_dir: Path,
    target_dir: Path,
    out_manifest: Path,
    *,
    expected_r: int,
    expected_alpha: int,
) -> dict[str, Any]:
    if path_exists_or_symlink(target_dir):
        raise MergeValidationError(f"refusing to overwrite existing target directory: {target_dir}")
    if path_exists_or_symlink(out_manifest):
        raise MergeValidationError(f"refusing to overwrite existing merge manifest: {out_manifest}")
    merger_implementation = validate_merger_implementation()
    actor_dir = validate_actor_checkpoint(actor_dir)
    source_inventory = inventory_tree(actor_dir, "actor")
    target_dir = Path(os.path.abspath(target_dir))
    out_manifest = Path(os.path.abspath(out_manifest))

    command = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        str(actor_dir),
        "--target_dir",
        str(target_dir),
        "--use_cpu_initialization",
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise MergeValidationError(f"verl.model_merger merge failed with exit code {result.returncode}")

    target_dir, output_checks = validate_merged_output(
        target_dir, expected_r=expected_r, expected_alpha=expected_alpha
    )
    if inventory_tree(actor_dir, "actor") != source_inventory:
        raise MergeValidationError("source inventory changed during merge")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "status": "pass",
        "actor_dir": str(actor_dir),
        "target_dir": str(target_dir),
        "backend": "fsdp",
        "expected_lora_r": expected_r,
        "expected_lora_alpha": expected_alpha,
        "merger_implementation": merger_implementation,
        "output_checks": output_checks,
        "source_inventory": source_inventory,
        "target_inventory": inventory_tree(target_dir, "target"),
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def verify_manifest(
    merge_manifest: Path, expected_target_dir: Path, *, expected_r: int, expected_alpha: int
) -> dict[str, Any]:
    manifest = load_json_object(merge_manifest, "merge manifest")
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "pass":
        raise MergeValidationError(
            "merge manifest schema/status is not a passing formal merge manifest"
        )
    if manifest.get("backend") != "fsdp":
        raise MergeValidationError("merge manifest backend must be fsdp")
    merger_implementation = validate_merger_implementation()
    if manifest.get("merger_implementation") != merger_implementation:
        raise MergeValidationError(
            "merge manifest merger implementation does not match the live pinned veRL implementation"
        )
    if manifest.get("output_checks") != REQUIRED_OUTPUT_CHECKS:
        raise MergeValidationError(
            "merge manifest output_checks must equal the full passing check set"
        )
    if (
        manifest.get("expected_lora_r") != expected_r
        or manifest.get("expected_lora_alpha") != expected_alpha
    ):
        raise MergeValidationError(
            "merge manifest LoRA expectation does not match verify-only arguments"
        )
    if not isinstance(manifest.get("actor_dir"), str) or not isinstance(
        manifest.get("target_dir"), str
    ):
        raise MergeValidationError("merge manifest actor_dir and target_dir must be strings")

    actor_dir = validate_actor_checkpoint(Path(manifest["actor_dir"]))
    target_dir, _ = validate_merged_output(
        Path(manifest["target_dir"]), expected_r=expected_r, expected_alpha=expected_alpha
    )
    expected_target_dir, _ = validate_safe_tree(expected_target_dir, "expected target")
    if target_dir != expected_target_dir:
        raise MergeValidationError(
            f"merge manifest target binding mismatch: expected {expected_target_dir}, got {target_dir}"
        )
    if manifest.get("source_inventory") != inventory_tree(actor_dir, "actor"):
        raise MergeValidationError("source inventory identity mismatch")
    if manifest.get("target_inventory") != inventory_tree(target_dir, "target"):
        raise MergeValidationError("target inventory identity mismatch")
    return manifest


def main() -> int:
    args = parse_args()
    try:
        if args.verify_only:
            verify_manifest(
                args.merge_manifest,
                args.expected_target_dir,
                expected_r=args.expected_r,
                expected_alpha=args.expected_alpha,
            )
            print(json.dumps({"status": "pass", "merge_manifest": str(args.merge_manifest)}))
        else:
            manifest = merge_checkpoint(
                args.actor_dir,
                args.target_dir,
                args.out_manifest,
                expected_r=args.expected_r,
                expected_alpha=args.expected_alpha,
            )
            print(json.dumps({"status": manifest["status"], "out_manifest": str(args.out_manifest)}))
    except MergeValidationError as exc:
        print(f"merge validation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
