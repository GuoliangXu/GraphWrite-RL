"""Supervised LoRA training used by Stage A."""
from __future__ import annotations

import json
import math
from pathlib import Path


SPECIAL = ["<|query|>", "<|/query|>", "<|action|>", "<|/action|>",
           "<|observation|>", "<|/observation|>"]

class NonFiniteTrainingError(RuntimeError):
    """Raised before a non-finite Stage A update can produce a usable checkpoint."""

    def __init__(self, numerical_health: dict, curve: list[dict], n_trainable: int):
        self.numerical_health = numerical_health
        self.curve = list(curve)
        self.n_trainable = int(n_trainable)
        failure = numerical_health.get("first_nonfinite") or {}
        super().__init__(
            "non-finite Stage A training state: "
            f"phase={failure.get('phase')} micro_step={failure.get('micro_step')} "
            f"optimizer_step={failure.get('optimizer_step')} observed={failure.get('observed')}"
        )

def train(samples, model_name, out_dir, epochs, batch_size, lr, max_len, seed,
          dtype="float32", grad_ckpt=False, lora=False, lora_r=16, lora_alpha=32,
          grad_accum_steps=1, lora_dropout=0.05):
    import random

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    seed = int(seed)
    set_seed(seed)
    rng = random.Random(seed)
    rng_seed_audit = {
        "schema": "v4_stage_a_full_rng_seed_contract_1",
        "seed": seed,
        "transformers_set_seed_called_before_model_init": True,
        "python_random_seeded": True,
        "numpy_seeded": True,
        "torch_cpu_seeded": True,
        "torch_cuda_all_seeded": True,
        "data_order_random_seeded": True,
    }
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:        # some fine-tuned checkpoints save NO chat_template (newer
        tok.chat_template = (        # transformers then raises) -> restore ChatML. For system+user
            "{% for message in messages %}"          # this is byte-identical to Qwen2.5's template.
            "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}")
    n_added = tok.add_special_tokens({"additional_special_tokens": SPECIAL})
    tdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=tdtype)
    if n_added:
        model.resize_token_embeddings(len(tok))
    if grad_ckpt:                    # fit 7B on one 80G card: trade compute for activation memory
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    if lora:                         # memory-safe fallback (needs peft); merged to a plain model on save
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=float(lora_dropout), bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
    if grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()           # required for grad-ckpt (+LoRA) to backprop
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    # Robust completion-only masking: tokenize the prompt via the chat template (ends at
    # the assistant header), tokenize the completion IN ISOLATION, append the turn-end
    # token, and supervise only the completion. This does NOT rely on
    # apply_chat_template(messages+[assistant]) being a strict superstring of the prompt
    # (which broke under newer transformers and silently masked everything to -100).
    eot_id = tok.eos_token_id

    def encode(s):
        # tokenize=False -> formatted string, then tok(str) -> list[int]; robust across
        # transformers versions (apply_chat_template(tokenize=True) may return a
        # BatchEncoding, not list[int], which silently broke the prompt/label split).
        prompt_str = tok.apply_chat_template(s["messages"], add_generation_prompt=True, tokenize=False)
        prompt = tok(prompt_str, add_special_tokens=False)["input_ids"]
        comp = tok(s["completion"], add_special_tokens=False)["input_ids"]
        if eot_id is not None:
            comp = comp + [eot_id]
        ids = (prompt + comp)[:max_len]
        labels = ([-100] * len(prompt) + comp)[:max_len]
        return ids, labels

    enc = [encode(s) for s in samples]
    enc = [(i, l) for i, l in enc if any(x != -100 for x in l)]
    print(f"trainable samples: {len(enc)} / {len(samples)}")
    if not enc:
        raise RuntimeError(
            "0 trainable samples: completion masking produced all -100. Check "
            "tokenizer.apply_chat_template / completion tokenization (transformers version?).")
    grad_accum_steps = max(1, int(grad_accum_steps))
    curve, gstep, micro_step = [], 0, 0
    numerical_health = {
        "schema": "v4_stage_a_numerical_health_1",
        "pass": True,
        "loss_micro_steps_checked": 0,
        "grad_update_steps_checked": 0,
        "pre_save_trainable_tensors_checked": 0,
        "nonfinite_trainable_tensor_count": 0,
        "nonfinite_trainable_tensors": [],
        "first_nonfinite": None,
    }

    def fail_nonfinite(*, phase: str, epoch: int, next_micro_step: int,
                       next_optimizer_step: int, observed: str) -> None:
        numerical_health["pass"] = False
        numerical_health["first_nonfinite"] = {
            "phase": phase,
            "epoch": int(epoch),
            "micro_step": int(next_micro_step),
            "optimizer_step": int(next_optimizer_step),
            "observed": observed,
        }
        raise NonFiniteTrainingError(numerical_health, curve, len(enc))

    def scalar_text(value) -> str:
        number = float(value.detach().float().cpu().item())
        return repr(number) if math.isfinite(number) else str(number)

    for epoch in range(epochs):
        rng.shuffle(enc)
        for i in range(0, len(enc), batch_size):
            batch = enc[i:i + batch_size]
            mlen = max(len(ids) for ids, _ in batch)
            pad = tok.pad_token_id
            input_ids = torch.tensor([ids + [pad] * (mlen - len(ids)) for ids, _ in batch], device=device)
            attn = torch.tensor([[1] * len(ids) + [0] * (mlen - len(ids)) for ids, _ in batch], device=device)
            labels = torch.tensor([lab + [-100] * (mlen - len(lab)) for _, lab in batch], device=device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            next_micro_step = micro_step + 1
            numerical_health["loss_micro_steps_checked"] += 1
            if not torch.isfinite(out.loss.detach()).all().item():
                fail_nonfinite(
                    phase="forward_loss",
                    epoch=epoch,
                    next_micro_step=next_micro_step,
                    next_optimizer_step=gstep + 1,
                    observed=scalar_text(out.loss),
                )
            loss = out.loss / grad_accum_steps
            loss.backward()
            micro_step = next_micro_step
            is_epoch_tail = i + batch_size >= len(enc)
            if micro_step % grad_accum_steps == 0 or is_epoch_tail:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                numerical_health["grad_update_steps_checked"] += 1
                if not torch.isfinite(gn.detach()).all().item():
                    opt.zero_grad()
                    fail_nonfinite(
                        phase="gradient_norm",
                        epoch=epoch,
                        next_micro_step=micro_step,
                        next_optimizer_step=gstep + 1,
                        observed=scalar_text(gn),
                    )
                opt.step()
                opt.zero_grad()
                gstep += 1
                loss_value = float(out.loss.detach().float().cpu().item())
                grad_norm_value = float(gn.detach().float().cpu().item())
                if gstep % 10 == 0 or gstep == 1:
                    curve.append({
                        "step": gstep,
                        "micro_step": micro_step,
                        "loss": loss_value,
                        "grad_norm": grad_norm_value,
                        "grad_accum_steps": grad_accum_steps,
                        "effective_batch_size": batch_size * grad_accum_steps,
                    })
                    print(
                        f"  epoch {epoch} step {gstep} micro {micro_step} "
                        f"loss {loss_value:.4f} grad {grad_norm_value:.3f}",
                        flush=True,
                    )

    nonfinite_trainable_tensors = []
    trainable_tensor_count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable_tensor_count += 1
        if not torch.isfinite(parameter.detach()).all().item():
            nonfinite_trainable_tensors.append(name)
    numerical_health["pre_save_trainable_tensors_checked"] = trainable_tensor_count
    numerical_health["nonfinite_trainable_tensor_count"] = len(nonfinite_trainable_tensors)
    numerical_health["nonfinite_trainable_tensors"] = nonfinite_trainable_tensors[:32]
    if nonfinite_trainable_tensors:
        fail_nonfinite(
            phase="pre_save_trainable_parameters",
            epoch=max(0, epochs - 1),
            next_micro_step=micro_step,
            next_optimizer_step=gstep,
            observed=f"{len(nonfinite_trainable_tensors)} non-finite trainable tensors",
        )

    out_root = Path(out_dir)
    final = out_root / "final"
    final.mkdir(parents=True, exist_ok=True)
    lora_audit = {
        "lora_enabled": bool(lora),
        "requested_lora_r": int(lora_r),
        "requested_lora_alpha": int(lora_alpha),
        "requested_lora_dropout": float(lora_dropout),
        "adapter_config_path": "",
        "saved_lora_r": None,
        "saved_lora_alpha": None,
        "saved_lora_dropout": None,
        "target_modules": [],
        "numerical_health": numerical_health,
    }
    if lora:
        adapter_dir = out_root / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
        adapter_config_path = adapter_dir / "adapter_config.json"
        lora_audit["adapter_config_path"] = str(adapter_config_path)
        if adapter_config_path.exists():
            adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
            lora_audit.update(
                {
                    "saved_lora_r": adapter_config.get("r"),
                    "saved_lora_alpha": adapter_config.get("lora_alpha"),
                    "saved_lora_dropout": adapter_config.get("lora_dropout"),
                    "target_modules": sorted(str(x) for x in adapter_config.get("target_modules") or []),
                }
            )
        (out_root / "lora_adapter_config_audit.json").write_text(
            json.dumps(lora_audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        model = model.merge_and_unload()             # fold LoRA into base -> plain model the eval loads as-is
    model.save_pretrained(final)
    tok.save_pretrained(final)
    return curve, len(enc), lora_audit, rng_seed_audit
