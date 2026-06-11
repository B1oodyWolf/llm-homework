#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append({k: float(v) for k, v in raw.items() if isinstance(v, (int, float))})
    else:
        with path.open("r", encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                row = {}
                for key, value in raw.items():
                    if value == "":
                        continue
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
                rows.append(row)
    return rows


def moving_average(values: list[float], window: int) -> list[float]:
    out = []
    queue = []
    total = 0.0
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.pop(0)
        out.append(total / len(queue))
    return out


def fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    if math.isclose(low, high):
        pad = abs(low) * 0.05 or 1.0
        low -= pad
        high += pad
    span = high - low
    raw = span / max(count - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    norm = raw / mag
    step = (1 if norm < 1.5 else 2 if norm < 3 else 5 if norm < 7 else 10) * mag
    start = math.floor(low / step) * step
    vals = []
    value = start
    while value <= high + step * 0.5:
        if value >= low - step * 0.1:
            vals.append(value)
        value += step
    return vals[: count + 1]


def write_chart(rows: list[dict[str, float]], metric: str, out_path: Path, window: int) -> bool:
    usable = [row for row in rows if "step" in row and metric in row]
    if len(usable) < 2:
        return False
    xs = [row["step"] for row in usable]
    ys = [row[metric] for row in usable]
    series = [(metric, "#2f6f9f", ys)]
    if metric == "loss":
        series.append((f"loss_ma{window}", "#c44536", moving_average(ys, window)))

    width, height = 980, 560
    left, right, top, bottom = 78, 32, 58, 74
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(min(values) for _, _, values in series), max(max(values) for _, _, values in series)
    pad = (y_max - y_min) * 0.08 or abs(y_max) * 0.05 or 1
    y_min -= pad
    y_max += pad

    def sx(x: float) -> float:
        return left + (x - x_min) / ((x_max - x_min) or 1) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / ((y_max - y_min) or 1) * plot_h

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="560" viewBox="0 0 980 560">',
        '<rect width="100%" height="100%" fill="#fbfbf8" />',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#222">{metric}</text>',
    ]
    for y_tick in ticks(y_min, y_max):
        y = sy(y_tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e8e1d8" />')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt(y_tick)}</text>')
    for x_tick in ticks(x_min, x_max):
        x = sx(x_tick)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#eee9df" />')
        parts.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt(x_tick)}</text>')

    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#292724" />')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#292724" />')
    parts.append(f'<text x="{width/2:.0f}" y="{height-22}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#403b35">step</text>')

    for idx, (name, color, values) in enumerate(series):
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, values))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{points}" />')
        lx = left + 12 + idx * 150
        parts.append(f'<line x1="{lx}" y1="{top+16}" x2="{lx+28}" y2="{top+16}" stroke="{color}" stroke-width="3" />')
        parts.append(f'<text x="{lx+36}" y="{top+20}" font-family="Arial, sans-serif" font-size="13" fill="#2b2926">{name}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return True


def write_summary(rows: list[dict[str, float]], out_path: Path) -> None:
    metrics = sorted({key for row in rows for key in row if key not in {"step", "epoch"}})
    lines = ["# Trainer Log Summary", "", f"- rows: {len(rows)}"]
    if rows and "step" in rows[-1]:
        lines.append(f"- last step: {int(rows[-1]['step'])}")
    lines.extend(["", "| metric | first | last | min | max | mean |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for metric in metrics:
        vals = [row[metric] for row in rows if metric in row]
        if not vals:
            continue
        lines.append(f"| {metric} | {fmt(vals[0])} | {fmt(vals[-1])} | {fmt(min(vals))} | {fmt(max(vals))} | {fmt(sum(vals)/len(vals))} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Hugging Face Trainer JSONL/CSV logs.")
    parser.add_argument("log_file", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    rows = read_rows(args.log_file)
    if not rows:
        raise SystemExit(f"No rows found in {args.log_file}")
    out_dir = args.out_dir or args.log_file.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(rows, out_dir / "summary.md")
    made = []
    for metric in [
        "loss",
        "eval_loss",
        "learning_rate",
        "grad_norm",
        "train_loss",
        "gpu_allocated_gb",
        "gpu_reserved_gb",
        "gpu_max_allocated_gb",
        "gpu_max_reserved_gb",
    ]:
        out = out_dir / f"{metric}.svg"
        if write_chart(rows, metric, out, args.window):
            made.append(out)
    print(f"Parsed {len(rows)} rows")
    print(f"Wrote {out_dir / 'summary.md'}")
    for path in made:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
