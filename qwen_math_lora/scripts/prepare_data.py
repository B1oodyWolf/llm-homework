#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_math_lora.formatting import (  # noqa: E402
    ANSWER_KEYS,
    QUESTION_KEYS,
    build_chosen,
    build_rejected,
    build_sft_messages,
    find_field,
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rows(args: argparse.Namespace) -> list[dict]:
    if args.local_jsonl:
        return read_jsonl(args.local_jsonl)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("缺少 datasets，请先运行：pip install -r requirements.txt") from exc

    dataset = load_dataset(args.dataset_name, args.dataset_config, split=args.split)
    return [dict(row) for row in dataset]


def convert_examples(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    q_key = find_field(rows[0], QUESTION_KEYS)
    a_key = find_field(rows[0], ANSWER_KEYS)
    if not q_key or not a_key:
        raise SystemExit(f"无法识别 question/answer 字段，首条样本字段为：{list(rows[0].keys())}")

    converted = []
    for idx, row in enumerate(rows):
        question = str(row.get(q_key, "")).strip()
        answer = str(row.get(a_key, "")).strip()
        if not question or not answer:
            continue
        converted.append(
            {
                "id": row.get("id", idx),
                "question": question,
                "answer": answer,
                "messages": build_sft_messages(question, answer),
            }
        )
    return converted


def build_dpo_rows(rows: list[dict], size: int, seed: int) -> list[dict]:
    out = []
    rng = random.Random(seed)
    picked = rows[:]
    rng.shuffle(picked)
    for idx, row in enumerate(picked[:size]):
        out.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "chosen": build_chosen(row["answer"]),
                "rejected": build_rejected(row["answer"], idx),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare GSM8K_zh SFT and DPO JSONL files.")
    parser.add_argument("--dataset-name", default="meta-math/GSM8K_zh")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--local-jsonl", type=Path, default=None, help="Use a local JSONL instead of downloading from HF.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "gsm8k_zh")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-eval", type=int, default=200)
    parser.add_argument("--dpo-train-size", type=int, default=300)
    parser.add_argument("--dpo-eval-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_rows = load_rows(args)
    rows = convert_examples(raw_rows)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    eval_size = min(args.max_eval, max(1, len(rows) // 10))
    train_size = min(args.max_train, max(0, len(rows) - eval_size))
    eval_rows = rows[:eval_size]
    train_rows = rows[eval_size : eval_size + train_size]

    write_jsonl(train_rows, args.output_dir / "sft_train.jsonl")
    write_jsonl(eval_rows, args.output_dir / "sft_eval.jsonl")
    write_jsonl(build_dpo_rows(train_rows, min(args.dpo_train_size, len(train_rows)), args.seed), args.output_dir / "dpo_train.jsonl")
    write_jsonl(build_dpo_rows(eval_rows, min(args.dpo_eval_size, len(eval_rows)), args.seed + 1), args.output_dir / "dpo_eval.jsonl")

    metadata = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "raw_rows": len(raw_rows),
        "usable_rows": len(rows),
        "sft_train": len(train_rows),
        "sft_eval": len(eval_rows),
        "dpo_train": min(args.dpo_train_size, len(train_rows)),
        "dpo_eval": min(args.dpo_eval_size, len(eval_rows)),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

