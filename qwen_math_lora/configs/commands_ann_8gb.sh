#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

# 4-bit fallback profile for RTX 4070 Laptop / WSL:
# - no eval during training; run evaluate_gsm8k_zh.py after the adapter is saved
# - 4-bit NF4 base model loading for when int8 still spills into shared memory
# - attention-only LoRA to reduce trainable parameters and optimizer state
# - gradient checkpointing enabled

python -u scripts/train_sft_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-file data/gsm8k_zh/sft_train.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_lora_8gb \
  --max-length 512 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --num-train-epochs 1 \
  --learning-rate 2e-4 \
  --warmup-ratio 0.03 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --target-modules q_proj,k_proj,v_proj,o_proj \
  --optim adamw_torch \
  --logging-steps 5 \
  --torch-empty-cache-steps 1 \
  --save-steps 100 \
  --save-total-limit 2 \
  --dtype float16 \
  --load-in-4bit \
  --bnb-4bit-use-double-quant \
  --gradient-checkpointing \
  2>&1 | tee logs/lora_4bit_fallback_train.log

python -u scripts/plot_trainer_log.py \
  outputs/qwen3_0_6b_gsm8k_zh_lora_8gb/train_log.jsonl \
  --out-dir reports/lora_8gb_figures \
  2>&1 | tee logs/lora_4bit_fallback_plot.log

python -u scripts/evaluate_gsm8k_zh.py \
  --model-name Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0_6b_gsm8k_zh_lora_8gb \
  --eval-file data/gsm8k_zh/sft_eval.jsonl \
  --output-file reports/lora_8gb_eval_predictions.jsonl \
  --limit 100 \
  --max-new-tokens 256 \
  --dtype float16 \
  2>&1 | tee logs/lora_4bit_fallback_eval.log
