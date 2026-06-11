from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from transformers import TrainerCallback


class JsonlCsvLoggingCallback(TrainerCallback):
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.jsonl_path = self.output_dir / "train_log.jsonl"
        self.csv_path = self.output_dir / "train_log.csv"
        self.rows: list[dict[str, object]] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.write_text("", encoding="utf-8")
        self.csv_path.write_text("", encoding="utf-8")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {"step": state.global_step, "epoch": state.epoch}
        row.update({key: value for key, value in logs.items() if isinstance(value, (int, float, str, bool))})
        if torch.cuda.is_available():
            free_gb = total_gb = None
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                free_gb = round(free_bytes / 1024**3, 4)
                total_gb = round(total_bytes / 1024**3, 4)
            except RuntimeError:
                pass
            row.update(
                {
                    "gpu_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 4),
                    "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 4),
                    "gpu_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
                    "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 4),
                }
            )
            if free_gb is not None and total_gb is not None:
                row.update({"gpu_free_gb": free_gb, "gpu_total_gb": total_gb})
        self.rows.append(row)
        self._print_progress(row, state)

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        fields = sorted({key for item in self.rows for key in item})
        preferred = ["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm", "train_loss"]
        fieldnames = [key for key in preferred if key in fields] + [key for key in fields if key not in preferred]
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

    def _print_progress(self, row: dict[str, object], state) -> None:
        max_steps = getattr(state, "max_steps", None)
        step = int(row.get("step", 0) or 0)
        epoch = row.get("epoch")
        progress = ""
        if max_steps:
            progress = f" ({step}/{max_steps}, {step / max_steps:.1%})"

        parts = [f"[progress] step={step}{progress}"]
        if isinstance(epoch, (int, float)):
            parts.append(f"epoch={epoch:.4f}")
        for key in ["loss", "eval_loss", "train_loss", "learning_rate", "grad_norm"]:
            value = row.get(key)
            if isinstance(value, float):
                parts.append(f"{key}={value:.6g}")
            elif isinstance(value, int):
                parts.append(f"{key}={value}")
        for key in ["gpu_allocated_gb", "gpu_reserved_gb", "gpu_max_allocated_gb", "gpu_free_gb"]:
            value = row.get(key)
            if isinstance(value, (int, float)):
                parts.append(f"{key}={value:.3f}GB")
        print(" | ".join(parts), flush=True)
