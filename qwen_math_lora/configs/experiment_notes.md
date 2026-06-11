# Experiment Notes

## Smoke Test

Use this when checking code paths on a new machine.

- SFT samples: 20 train / 5 eval
- DPO pairs: 5 train / 2 eval
- Epochs: 1
- Batch size: 1
- Gradient accumulation: 4 to 8
- Max length: 512 or 1024

## Report-Scale Small Run

This is a reasonable homework-scale run if a single GPU is available.

- SFT samples: 2000 train / 200 eval
- DPO pairs: 300 train / 80 eval
- SFT learning rate: `2e-4`
- DPO learning rate: `5e-6`
- DPO beta: `0.1`
- LoRA rank: `16`
- LoRA target modules: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`

## 8GB VRAM Profile

Use this profile when Windows/WSL starts showing GPU shared-memory usage. Shared memory means the run has exceeded VRAM and will become much slower.

- First choice on consumer GPUs: `--load-in-8bit` + `--dtype float16`
- Fallback when 8-bit still spills: `--load-in-4bit` + NF4 double quant, still using `--dtype float16`
- Max length: `512`
- Batch size: `1`
- Gradient accumulation: `16`
- LoRA rank: `8`
- LoRA alpha: `16`
- LoRA target modules: `q_proj,k_proj,v_proj,o_proj`
- Mixed precision: `float16` for 8-bit profile; `bfloat16` is also supported on RTX 4070 but fp16 is often the more conventional consumer-GPU path
- Training eval: disabled; run evaluation after saving the adapter
- DPO: use `--reference-free` first on 8GB VRAM

If this still spills into shared memory, lower `--max-length` to `384`.

Quantization controls:

- No quantization: omit `--load-in-4bit` and `--load-in-8bit`; base model loads in `--dtype`
- 8-bit: add `--load-in-8bit`
- 4-bit: add `--load-in-4bit`; optionally add `--bnb-4bit-use-double-quant`
- Do not use `--load-in-4bit` and `--load-in-8bit` together

## Training Visualization

The training scripts write these files inside `--output-dir`:

- `train_log.jsonl`
- `train_log.csv`
- Hugging Face `trainer_state.json`

Generate report figures:

```bash
python -u scripts/plot_trainer_log.py outputs/qwen3_0_6b_gsm8k_zh_lora_8gb/train_log.jsonl --out-dir reports/lora_8gb_figures
```

## What To Compare

- Base `Qwen/Qwen3-0.6B`
- SFT LoRA adapter
- SFT + DPO adapter

Useful report signals:

- exact-match accuracy from `evaluate_gsm8k_zh.py`
- examples where DPO improves answer formatting
- examples where DPO makes answers prettier but not more correct
- training loss curves from Hugging Face Trainer logs
