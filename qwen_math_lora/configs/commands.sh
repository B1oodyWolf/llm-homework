#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

python -u scripts/prepare_data.py \
  --dataset-name meta-math/GSM8K_zh \
  --output-dir data/gsm8k_zh \
  --max-train 2000 \
  --max-eval 200 \
  --dpo-train-size 300 \
  --dpo-eval-size 80

python -u scripts/train_sft_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-file data/gsm8k_zh/sft_train.jsonl \
  --eval-file data/gsm8k_zh/sft_eval.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_lora \
  --max-length 1024 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --num-train-epochs 1 \
  --learning-rate 2e-4 \
  --logging-steps 10 \
  --torch-empty-cache-steps 1 \
  --save-steps 200

python -u scripts/train_dpo.py \
  --model-name Qwen/Qwen3-0.6B \
  --sft-adapter outputs/qwen3_0_6b_gsm8k_zh_lora \
  --train-file data/gsm8k_zh/dpo_train.jsonl \
  --eval-file data/gsm8k_zh/dpo_eval.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_dpo \
  --max-length 1024 \
  --max-prompt-length 512 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --num-train-epochs 1 \
  --learning-rate 5e-6 \
  --beta 0.1 \
  --logging-steps 10 \
  --torch-empty-cache-steps 1 \
  --save-steps 100
