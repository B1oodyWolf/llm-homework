#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_math_lora.formatting import (  # noqa: E402
    SYSTEM_PROMPT,
    answers_match,
    build_user_prompt,
    extract_final_answer,
)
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


def read_jsonl(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple answer exact-match evaluation for GSM8K_zh JSONL.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, default=ROOT / "reports" / "predictions.jsonl")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    args = parser.parse_args()

    disable_transformers_sklearn_optional()
    from tqdm import tqdm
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

    rows = read_jsonl(args.eval_file, args.limit)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    correct = 0
    with args.output_file.open("w", encoding="utf-8") as f:
        for row in tqdm(rows, desc="evaluate"):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(row["question"])},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=max(args.temperature, 1e-6),
                    pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
            ok = answers_match(text, row["answer"])
            correct += int(ok)
            f.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "question": row["question"],
                        "reference": row["answer"],
                        "prediction": text,
                        "reference_final": extract_final_answer(row["answer"]),
                        "prediction_final": extract_final_answer(text),
                        "correct": ok,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {"total": len(rows), "correct": correct, "accuracy": correct / len(rows) if rows else 0.0}
    summary_path = args.output_file.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
