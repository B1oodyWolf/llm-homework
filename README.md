# LLM Homework: MiniMind Pretrain + Qwen Math LoRA

这个仓库整理了两部分课程实验代码：

1. `minimind_pretrain/`：MiniMind 从头预训练实验的日志整理与可视化辅助脚本。
2. `qwen_math_lora/`：`Qwen/Qwen3-0.6B` 在 `meta-math/GSM8K_zh` 上做 LoRA SFT，并用少量 chosen/rejected 样本做 DPO 后训练。
3. `report/`：实践报告的 LaTeX 源码。

仓库**不包含**模型权重、训练数据、LoRA adapter、训练日志和生成的图表。这些文件体积较大，且可能受各自数据/模型许可证约束；请按下面命令自行下载或生成。

## 目录结构

```text
.
├── minimind_pretrain/
│   └── report_helpers/
│       └── plot_training_log.py
├── qwen_math_lora/
│   ├── configs/
│   ├── requirements.txt
│   ├── scripts/
│   └── src/qwen_math_lora/
└── report/
    └── practice_report.tex
```

## 环境准备

建议使用已有 GPU 环境；如果新建环境，可参考：

```bash
conda create -n llm-homework python=3.11 -y
conda activate llm-homework

cd qwen_math_lora
pip install -r requirements.txt
python -u scripts/check_env.py
```

如果直连 Hugging Face 需要代理，请使用你本机已有代理设置；本仓库脚本不会修改代理变量。也可以使用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 实验一：MiniMind 从头训练

本仓库没有复制 MiniMind 第三方源码、数据或模型权重。复现实验时先获取上游项目：

```bash
git clone https://github.com/jingyaogong/minimind.git
cd minimind
pip install -r requirements.txt
```

下载 MiniMind 数据集。官方入口：

- ModelScope: https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files
- Hugging Face: https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main

快速复现实验通常至少下载：

```text
pretrain_t2t_mini.jsonl
sft_t2t_mini.jsonl
```

并放到 MiniMind 仓库的 `dataset/` 目录。例如：

```text
minimind/
└── dataset/
    ├── pretrain_t2t_mini.jsonl
    └── sft_t2t_mini.jsonl
```

运行从头预训练并保存终端日志：

```bash
cd minimind/trainer
python -u train_pretrain.py \
  --epochs 1 \
  --data_path ../dataset/pretrain_t2t_mini.jsonl \
  --save_dir ../out \
  --save_weight pretrain \
  2>&1 | tee ../pretrain_run.log
```

把本仓库的日志整理脚本复制或直接指定路径运行：

```bash
python -u /path/to/llm-homework/minimind_pretrain/report_helpers/plot_training_log.py \
  ../pretrain_run.log \
  --out-dir ../report_figures
```

脚本会生成 `metrics.csv`、`summary.json`、`summary.md` 和若干 SVG 曲线，用于实验报告。

## 实验二：Qwen3-0.6B 中文数学推理 LoRA

进入项目目录：

```bash
cd qwen_math_lora
pip install -r requirements.txt
```

准备 GSM8K_zh SFT/DPO 数据。该命令会通过 `datasets` 下载 `meta-math/GSM8K_zh`，然后在本地生成训练文件：

```bash
python -u scripts/prepare_data.py \
  --dataset-name meta-math/GSM8K_zh \
  --output-dir data/gsm8k_zh \
  --max-train 2000 \
  --max-eval 200 \
  --dpo-train-size 300 \
  --dpo-eval-size 80
```

生成的 `data/` 目录已被 `.gitignore` 排除，不应提交。

### LoRA SFT

`Qwen/Qwen3-0.6B` 会在首次训练或推理时由 transformers 自动下载到本机 Hugging Face cache。消费级 8GB 显存优先使用 int8+fp16 配置：

```bash
bash configs/commands_ann_8bit_fp16.sh
```

如果确认显存稳定，也可尝试非量化 fp16 LoRA：

```bash
bash configs/commands_ann_fp16_lora.sh
```

这些命令会把训练输出写入 `outputs/`，日志写入 `logs/`，图表写入 `reports/`；这些目录都不会被 git 跟踪。

### DPO 后训练

SFT adapter 训练完成后，可以基于同一批构造好的 chosen/rejected 数据做 DPO：

```bash
python -u scripts/train_dpo.py \
  --model-name Qwen/Qwen3-0.6B \
  --sft-adapter outputs/qwen3_0_6b_gsm8k_zh_lora_8bit_fp16 \
  --train-file data/gsm8k_zh/dpo_train.jsonl \
  --eval-file data/gsm8k_zh/dpo_eval.jsonl \
  --output-dir outputs/qwen3_0_6b_gsm8k_zh_dpo \
  --max-length 512 \
  --max-prompt-length 384 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --num-train-epochs 1 \
  --learning-rate 5e-6 \
  --beta 0.1 \
  --dtype float16 \
  --load-in-8bit \
  --reference-free \
  --logging-steps 10 \
  --torch-empty-cache-steps 1 \
  --save-steps 100
```

### 推理与评估

```bash
python -u scripts/infer.py \
  --model-name Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0_6b_gsm8k_zh_dpo \
  --question "小明有12个苹果，送给同学5个后又买了8个。现在有多少个苹果？"
```

```bash
python -u scripts/evaluate_gsm8k_zh.py \
  --model-name Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0_6b_gsm8k_zh_dpo \
  --eval-file data/gsm8k_zh/sft_eval.jsonl \
  --output-file reports/dpo_eval_predictions.jsonl \
  --limit 100
```

## 报告编译

报告源码在 `report/practice_report.tex`。编译：

```bash
cd report
xelatex practice_report.tex
```

默认 `.gitignore` 不提交生成的 PDF；如需提交 PDF，可临时使用 `git add -f report/practice_report.pdf`。

## 重要说明

- 本仓库只提交代码、配置和报告源文件。
- 不提交 Hugging Face 模型、MiniMind 权重、训练数据、adapter、日志和图表。
- 训练前请确认数据/模型的许可证和课程要求。
- 在 WSL/Windows 下如果出现 GPU 共享内存占用，优先使用 `--torch-empty-cache-steps 1` 和 `PYTORCH_CUDA_ALLOC_CONF` 配置降低 PyTorch reserved memory 膨胀。
