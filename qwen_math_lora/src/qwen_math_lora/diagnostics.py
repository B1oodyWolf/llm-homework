from __future__ import annotations

from collections import Counter
from typing import Any

import torch


def print_cuda_memory(label: str) -> None:
    if not torch.cuda.is_available():
        print(f"[memory] {label}: cuda not available", flush=True)
        return
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    max_reserved = torch.cuda.max_memory_reserved() / 1024**3
    free = total = None
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free = free_bytes / 1024**3
        total = total_bytes / 1024**3
    except RuntimeError:
        pass
    device_info = ""
    if free is not None and total is not None:
        device_info = f", device_free={free:.3f}GB, device_total={total:.3f}GB"
    print(
        "[memory] "
        f"{label}: allocated={allocated:.3f}GB, reserved={reserved:.3f}GB, "
        f"max_allocated={max_allocated:.3f}GB, max_reserved={max_reserved:.3f}GB"
        f"{device_info}",
        flush=True,
    )


def _short(value: Any, limit: int = 500) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def print_quantization_diagnostics(model, requested_mode: str) -> None:
    is_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
    is_8bit = bool(getattr(model, "is_loaded_in_8bit", False))
    quant_config = getattr(getattr(model, "config", None), "quantization_config", None)
    device_map = getattr(model, "hf_device_map", None)

    class_counts: Counter[str] = Counter()
    bnb_counts: Counter[str] = Counter()
    for module in model.modules():
        name = type(module).__name__
        class_counts[name] += 1
        module_path = type(module).__module__
        if "bitsandbytes" in module_path or name in {"Linear8bitLt", "Linear4bit"}:
            bnb_counts[name] += 1

    print("[quant] requested_mode:", requested_mode, flush=True)
    print(f"[quant] model flags: is_loaded_in_8bit={is_8bit}, is_loaded_in_4bit={is_4bit}", flush=True)
    print(f"[quant] quantization_config: {_short(quant_config)}", flush=True)
    print(f"[quant] hf_device_map: {_short(device_map)}", flush=True)
    print(f"[quant] bitsandbytes module counts: {dict(bnb_counts)}", flush=True)
    print(
        "[quant] common linear counts: "
        f"Linear={class_counts.get('Linear', 0)}, "
        f"Linear8bitLt={class_counts.get('Linear8bitLt', 0)}, "
        f"Linear4bit={class_counts.get('Linear4bit', 0)}",
        flush=True,
    )

    if requested_mode == "8bit" and not (is_8bit or bnb_counts.get("Linear8bitLt", 0) > 0):
        raise SystemExit("[quant] requested 8-bit loading, but no 8-bit model flag or Linear8bitLt modules were found")
    if requested_mode == "4bit" and not (is_4bit or bnb_counts.get("Linear4bit", 0) > 0):
        raise SystemExit("[quant] requested 4-bit loading, but no 4-bit model flag or Linear4bit modules were found")


def print_trainable_diagnostics(model, max_ratio: float, allow_large_trainable: bool, sample_limit: int = 25) -> None:
    total = 0
    trainable = 0
    trainable_names: list[str] = []
    non_lora_trainable: list[str] = []

    for name, param in model.named_parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
            if len(trainable_names) < sample_limit:
                trainable_names.append(name)
            lowered = name.lower()
            if "lora" not in lowered and "adapter" not in lowered:
                if len(non_lora_trainable) < sample_limit:
                    non_lora_trainable.append(name)

    ratio = trainable / total if total else 0.0
    print(
        f"[trainable] trainable={trainable:,} total={total:,} ratio={ratio:.6%} "
        f"max_allowed={max_ratio:.6%}",
        flush=True,
    )
    print(f"[trainable] sample trainable parameter names: {trainable_names}", flush=True)
    if non_lora_trainable:
        print(f"[trainable][warn] non-LoRA trainable names sample: {non_lora_trainable}", flush=True)

    if ratio > max_ratio and not allow_large_trainable:
        raise SystemExit(
            "[trainable] Too many trainable parameters. This looks like full fine-tuning, not LoRA. "
            "If this is intentional, rerun with --allow-large-trainable."
        )
