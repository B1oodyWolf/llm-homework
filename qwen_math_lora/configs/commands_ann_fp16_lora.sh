#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

# Non-quantized fp16 base model + LoRA. This is still LoRA training, not full fine-tuning.
# Use this after confirming the int8 run no longer spills into shared GPU memory.

python -u scripts/train_sft_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-file data/gsm8k_zh/sft_train.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_lora_fp16 \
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
  --gradient-checkpointing \
  2>&1 | tee logs/lora_fp16_train.log

python -u scripts/plot_trainer_log.py \
  outputs/qwen3_0_6b_gsm8k_zh_lora_fp16/train_log.jsonl \
  --out-dir reports/lora_fp16_figures \
  2>&1 | tee logs/lora_fp16_plot.log
