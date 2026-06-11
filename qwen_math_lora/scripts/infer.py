#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_math_lora.formatting import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from qwen_math_lora.runtime import disable_transformers_sklearn_optional  # noqa: E402

disable_transformers_sklearn_optional()

import torch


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate one Chinese math answer with an optional LoRA adapter.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    args = parser.parse_args()

    disable_transformers_sklearn_optional()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    dtype = pick_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    if args.adapter:
        disable_transformers_sklearn_optional()
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise SystemExit(f"peft 导入失败：{exc}\n如果 peft 未安装，请运行：pip install -r requirements.txt") from exc
        model = PeftModel.from_pretrained(model, str(args.adapter))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(args.question)},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1] :]
    print(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
