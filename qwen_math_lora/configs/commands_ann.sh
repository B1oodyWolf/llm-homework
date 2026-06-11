#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

python -u scripts/check_env.py --output-dir reports/ann_environment \
  2>&1 | tee logs/check_env_ann.log

# Default ann int8+fp16 template for consumer GPUs.
# If this still spills into WSL shared memory, use configs/commands_ann_8gb.sh
# as the 4-bit fallback.
python -u scripts/train_sft_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-file data/gsm8k_zh/sft_train.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_lora \
  --max-length 512 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --num-train-epochs 1 \
  --learning-rate 2e-4 \
  --lora-r 8 \
  --lora-alpha 16 \
  --target-modules q_proj,k_proj,v_proj,o_proj \
  --optim adamw_torch \
  --logging-steps 10 \
  --torch-empty-cache-steps 1 \
  --save-steps 100 \
  --dtype float16 \
  --load-in-8bit \
  --gradient-checkpointing \
  2>&1 | tee logs/lora_train.log

python -u scripts/plot_trainer_log.py \
  outputs/qwen3_0_6b_gsm8k_zh_lora/train_log.jsonl \
  --out-dir reports/lora_figures \
  2>&1 | tee logs/lora_plot.log

python -u scripts/train_dpo.py \
  --model-name Qwen/Qwen3-0.6B \
  --sft-adapter outputs/qwen3_0_6b_gsm8k_zh_lora \
  --train-file data/gsm8k_zh/dpo_train.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_dpo \
  --max-length 512 \
  --max-prompt-length 384 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --num-train-epochs 1 \
  --learning-rate 5e-6 \
  --beta 0.1 \
  --optim adamw_torch \
  --logging-steps 10 \
  --torch-empty-cache-steps 1 \
  --save-steps 100 \
  --dtype float16 \
  --load-in-8bit \
  --reference-free \
  2>&1 | tee logs/dpo_train.log
