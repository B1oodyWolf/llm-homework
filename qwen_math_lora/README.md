# Qwen3-0.6B GSM8K_zh LoRA + DPO

本目录包含中文数学推理微调实验代码：

- SFT：`Qwen/Qwen3-0.6B` + `meta-math/GSM8K_zh`，使用 LoRA 训练分步推理和 `最终答案：` 格式。
- DPO：自动构造 chosen/rejected 偏好对，使模型偏向步骤清楚、答案格式规范的回答。

## 快速开始

```bash
pip install -r requirements.txt

python -u scripts/prepare_data.py \
  --dataset-name meta-math/GSM8K_zh \
  --output-dir data/gsm8k_zh \
  --max-train 2000 \
  --max-eval 200 \
  --dpo-train-size 300 \
  --dpo-eval-size 80

bash configs/commands_ann_8bit_fp16.sh
```

模型会由 transformers 自动从 Hugging Face 下载。生成的 `data/`、`outputs/`、`logs/`、`reports/` 默认不提交。

## 主要脚本

- `scripts/prepare_data.py`：下载并整理 GSM8K_zh。
- `scripts/train_sft_lora.py`：LoRA SFT。
- `scripts/train_dpo.py`：DPO 后训练。
- `scripts/infer.py`：单题推理。
- `scripts/evaluate_gsm8k_zh.py`：简单 exact-match 评估。
- `scripts/plot_trainer_log.py`：训练日志可视化。

更多命令见仓库根目录 `README.md`。
