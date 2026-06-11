#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_math_lora.formatting import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from qwen_math_lora.runtime import disable_transformers_sklearn_optional  # noqa: E402

disable_transformers_sklearn_optional()

import torch
from qwen_math_lora.diagnostics import (  # noqa: E402
    print_cuda_memory,
    print_quantization_diagnostics,
    print_trainable_diagnostics,
)


def require_peft():
    disable_transformers_sklearn_optional()
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise SystemExit(f"peft 导入失败：{exc}\n如果 peft 未安装，请运行：pip install -r requirements.txt") from exc
    return LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training


def pick_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def build_quantization_config(args: argparse.Namespace, compute_dtype: torch.dtype):
    if args.load_in_4bit and args.load_in_8bit:
        raise SystemExit("--load-in-4bit 和 --load-in-8bit 只能二选一")
    if not args.load_in_4bit and not args.load_in_8bit:
        return None
    try:
        import bitsandbytes as _bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit("bitsandbytes 量化需要 bitsandbytes，请在 ann 环境运行：python -m pip install bitsandbytes") from exc
    if args.load_in_8bit:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=args.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
    )


def to_dpo_text(example: dict, tokenizer) -> dict[str, str]:
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(example["question"])},
    ]
    return {
        "prompt": tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True),
        "chosen": str(example["chosen"]),
        "rejected": str(example["rejected"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DPO post-training for the Qwen3 GSM8K_zh LoRA experiment.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--sft-adapter", type=Path, default=None)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "qwen3_0_6b_gsm8k_zh_dpo")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--torch-empty-cache-steps",
        type=int,
        default=None,
        help="Call torch.cuda.empty_cache every N optimizer steps; useful when reserved memory keeps growing.",
    )
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 for QLoRA.")
    parser.add_argument("--load-in-8bit", action="store_true", help="Load base model in 8-bit for int8 LoRA.")
    parser.add_argument("--bnb-4bit-quant-type", default="nf4", choices=["nf4", "fp4"])
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    parser.add_argument("--reference-free", action="store_true", help="Avoid loading a separate reference model.")
    parser.add_argument("--max-trainable-ratio", type=float, default=0.05)
    parser.add_argument("--allow-large-trainable", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    disable_transformers_sklearn_optional()
    LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training = require_peft()
    from qwen_math_lora.trainer_logging import JsonlCsvLoggingCallback
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    print("[run] stage=DPO", flush=True)
    print(f"[run] model={args.model_name}", flush=True)
    print(f"[run] train_file={args.train_file}", flush=True)
    print(f"[run] output_dir={args.output_dir}", flush=True)
    print(f"[run] sft_adapter={args.sft_adapter}", flush=True)
    print("[run] loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("[run] tokenizer loaded", flush=True)

    dtype = pick_dtype(args.dtype)
    quantization_config = build_quantization_config(args, dtype)
    requested_quant_mode = "8bit" if args.load_in_8bit else "4bit" if args.load_in_4bit else "none"
    print(f"[run] dtype={dtype}, requested_quant_mode={requested_quant_mode}", flush=True)
    print(f"[run] target_modules={args.target_modules}", flush=True)
    print_cuda_memory("before policy model load")
    model_kwargs = {"trust_remote_code": True}
    if quantization_config is not None:
        model_kwargs.update({"quantization_config": quantization_config, "device_map": "auto"})
    else:
        model_kwargs.update({"torch_dtype": dtype})
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    print_cuda_memory("after policy base model load")
    print_quantization_diagnostics(model, requested_quant_mode)
    if args.load_in_4bit or args.load_in_8bit:
        model = prepare_model_for_kbit_training(model)
        print_cuda_memory("after policy prepare_model_for_kbit_training")
    if args.sft_adapter:
        model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=[x.strip() for x in args.target_modules.split(",") if x.strip()],
        )
        model = get_peft_model(model, lora_config)
    print_cuda_memory("after policy adapter attach")
    print_trainable_diagnostics(model, args.max_trainable_ratio, args.allow_large_trainable)
    model.print_trainable_parameters()

    ref_model = None
    if not args.reference_free:
        print_cuda_memory("before ref model load")
        ref_model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
        print_cuda_memory("after ref base model load")
        print_quantization_diagnostics(ref_model, requested_quant_mode)
        if args.sft_adapter:
            ref_model = PeftModel.from_pretrained(ref_model, str(args.sft_adapter), is_trainable=False)
        print_cuda_memory("after ref adapter attach")

    data_files = {"train": str(args.train_file)}
    if args.eval_file:
        data_files["eval"] = str(args.eval_file)
    dataset = load_dataset("json", data_files=data_files)
    train_dataset = dataset["train"].map(lambda x: to_dpo_text(x, tokenizer), remove_columns=dataset["train"].column_names)
    eval_dataset = None
    if "eval" in dataset:
        eval_dataset = dataset["eval"].map(lambda x: to_dpo_text(x, tokenizer), remove_columns=dataset["eval"].column_names)
    effective_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(train_dataset) / effective_batch)
    expected_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.num_train_epochs)
    print(
        "[run] train_examples="
        f"{len(train_dataset)}, eval_examples={len(eval_dataset) if eval_dataset else 0}, "
        f"effective_batch={effective_batch}, expected_optimizer_steps={expected_steps}",
        flush=True,
    )

    dpo_args = DPOConfig(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        do_train=True,
        do_eval=eval_dataset is not None,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.save_steps if eval_dataset is not None else None,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        optim=args.optim,
        logging_first_step=True,
        logging_steps=args.logging_steps,
        torch_empty_cache_steps=args.torch_empty_cache_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        bf16=dtype is torch.bfloat16,
        fp16=dtype is torch.float16,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        reference_free=args.reference_free,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[JsonlCsvLoggingCallback(args.output_dir)],
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
