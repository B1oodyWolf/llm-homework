# MiniMind Pretrain Helpers

本目录只包含本次实验为 MiniMind 从头训练编写的日志整理脚本，不包含 MiniMind 第三方源码、数据集或模型权重。

## 复现实验

```bash
git clone https://github.com/jingyaogong/minimind.git
cd minimind
pip install -r requirements.txt
```

从官方数据页下载 `pretrain_t2t_mini.jsonl`，放入 MiniMind 的 `dataset/` 目录：

- ModelScope: https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files
- Hugging Face: https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main

运行预训练并保存日志：

```bash
cd minimind/trainer
python -u train_pretrain.py \
  --epochs 1 \
  --data_path ../dataset/pretrain_t2t_mini.jsonl \
  2>&1 | tee ../pretrain_run.log
```

整理训练曲线：

```bash
python -u /path/to/llm-homework/minimind_pretrain/report_helpers/plot_training_log.py \
  ../pretrain_run.log \
  --out-dir ../report_figures
```

输出包括 `metrics.csv`、`summary.json`、`summary.md`、`loss_curve.svg`、`lr.svg` 等。
