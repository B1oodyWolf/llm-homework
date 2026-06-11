#!/usr/bin/env python3
"""
Parse MiniMind trainer console logs and create lightweight report artifacts.

The script intentionally uses only the Python standard library so it can run in
the training environment without installing matplotlib/pandas.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean


LINE_RE = re.compile(
    r"Epoch:\[(?P<epoch>\d+)/(?:\s*)?(?P<epochs>\d+)\]"
    r"\((?P<step>\d+)/(?:\s*)?(?P<steps>\d+)\),\s*(?P<body>.*)"
)
KV_RE = re.compile(r"(?P<key>[A-Za-z_]+)\s*:\s*(?P<value>[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)(?P<unit>[A-Za-z]*)?")
KEY_ALIASES = {
    "LR": "lr",
    "learning_rate": "lr",
    "Loss": "loss",
    "Reward": "reward",
    "KL": "kl",
    "AvgLen": "avg_len",
}


def normalize_key(key: str) -> str:
    key = KEY_ALIASES.get(key, key)
    out = []
    for i, ch in enumerate(key):
        if ch.isupper() and i and key[i - 1].islower():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def parse_metric_value(raw_value: str, unit: str) -> float:
    value = float(raw_value)
    if unit == "min":
        return value
    return value


def parse_log(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        match = LINE_RE.search(line)
        if not match:
            continue

        row: dict[str, float] = {
            "line": float(line_no),
            "epoch": float(match.group("epoch")),
            "epochs": float(match.group("epochs")),
            "step": float(match.group("step")),
            "steps": float(match.group("steps")),
        }
        row["progress"] = row["step"] / row["steps"] if row["steps"] else 0.0

        for kv in KV_RE.finditer(match.group("body")):
            key = normalize_key(kv.group("key"))
            row[key] = parse_metric_value(kv.group("value"), kv.group("unit") or "")

        rows.append(row)
    return rows


def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return values[:]
    out: list[float] = []
    running = 0.0
    queue: list[float] = []
    for value in values:
        queue.append(value)
        running += value
        if len(queue) > window:
            running -= queue.pop(0)
        out.append(running / len(queue))
    return out


def clean_number(value: float | None) -> str:
    if value is None:
        return ""
    if math.isclose(value, round(value)):
        return str(int(round(value)))
    return f"{value:.8g}"


def write_csv(rows: list[dict[str, float]], path: Path) -> None:
    keys = sorted({key for row in rows for key in row})
    preferred = ["line", "epoch", "epochs", "step", "steps", "progress", "loss", "logits_loss", "aux_loss", "lr", "epoch_time"]
    fields = [key for key in preferred if key in keys] + [key for key in keys if key not in preferred]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: clean_number(row.get(key)) for key in fields})


def summarize(rows: list[dict[str, float]]) -> dict[str, object]:
    steps = [int(row["step"]) for row in rows]
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    step_interval = min(gaps, key=lambda x: (-gaps.count(x), x)) if gaps else 0
    missing_points = 0
    if step_interval > 0:
        expected_points = (steps[-1] - steps[0]) // step_interval + 1
        missing_points = max(0, expected_points - len(steps))

    summary: dict[str, object] = {
        "points": len(rows),
        "first_step": int(rows[0]["step"]),
        "last_step": int(rows[-1]["step"]),
        "total_steps": int(rows[-1]["steps"]),
        "progress": rows[-1]["progress"],
        "first_progress": rows[0]["progress"],
        "step_interval": step_interval,
        "missing_points_in_observed_span": missing_points,
        "metrics": {},
    }
    metrics: dict[str, dict[str, float]] = {}
    for key in sorted({key for row in rows for key in row}):
        if key in {"line", "epoch", "epochs", "step", "steps", "progress"}:
            continue
        values = [row[key] for row in rows if key in row]
        if not values:
            continue
        tail = values[-min(20, len(values)) :]
        metrics[key] = {
            "first": values[0],
            "last": values[-1],
            "min": min(values),
            "max": max(values),
            "mean": mean(values),
            "tail_mean": mean(tail),
        }
    summary["metrics"] = metrics
    return summary


def metric_cell(metrics: dict[str, dict[str, float]], metric: str, field: str) -> str:
    value = metrics.get(metric, {}).get(field)
    if value is None:
        return "-"
    if metric == "lr":
        return f"{value:.8f}"
    return f"{value:.4f}"


def write_markdown_summary(summary: dict[str, object], path: Path) -> None:
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    progress = float(summary["progress"]) * 100
    first_progress = float(summary["first_progress"]) * 100
    lines = [
        "# MiniMind Training Log Summary",
        "",
        "## Coverage",
        "",
        f"- Parsed points: {summary['points']}",
        f"- Observed steps: {summary['first_step']} to {summary['last_step']} / {summary['total_steps']}",
        f"- Observed progress: {first_progress:.2f}% to {progress:.2f}%",
        f"- Step interval: {summary['step_interval']}",
        f"- Missing points inside observed span: {summary['missing_points_in_observed_span']}",
        "",
        "## Metrics",
        "",
        "| metric | first | last | min | max | mean | tail_mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric in ["loss", "logits_loss", "aux_loss", "lr", "epoch_time"]:
        if metric not in metrics:
            continue
        lines.append(
            f"| {metric} | {metric_cell(metrics, metric, 'first')} | {metric_cell(metrics, metric, 'last')} | "
            f"{metric_cell(metrics, metric, 'min')} | {metric_cell(metrics, metric, 'max')} | "
            f"{metric_cell(metrics, metric, 'mean')} | {metric_cell(metrics, metric, 'tail_mean')} |"
        )

    if "loss" in metrics:
        loss = metrics["loss"]
        assert isinstance(loss, dict)
        lines.extend(
            [
                "",
                "## Report Notes",
                "",
                f"- In the observed tail segment, loss changed from {loss['first']:.4f} to {loss['last']:.4f}.",
                f"- The mean loss in this segment is {loss['mean']:.4f}, with the final 20 logged points averaging {loss['tail_mean']:.4f}.",
                f"- The observed loss range is {loss['min']:.4f} to {loss['max']:.4f}, so the curve should be described as fluctuating around its late-stage level rather than strictly monotonic.",
            ]
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if math.isclose(low, high):
        pad = abs(low) * 0.05 or 1.0
        low -= pad
        high += pad
    span = high - low
    raw = span / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    norm = raw / magnitude
    if norm < 1.5:
        step = 1 * magnitude
    elif norm < 3:
        step = 2 * magnitude
    elif norm < 7:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value <= high + step * 0.5:
        if value >= low - step * 0.1:
            ticks.append(value)
        value += step
    return ticks[: count + 1]


def fmt_tick(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.5f}".rstrip("0").rstrip(".")


def polyline(points: list[tuple[float, float]], color: str, width: float = 2.0) -> str:
    joined = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{joined}" />'


def make_line_chart(
    rows: list[dict[str, float]],
    out_path: Path,
    title: str,
    series: list[tuple[str, str, list[float]]],
    y_label: str,
) -> None:
    width, height = 980, 560
    left, right, top, bottom = 82, 32, 58, 76
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [row["step"] for row in rows]
    x_min, x_max = min(xs), max(xs)
    all_y = [value for _, _, values in series for value in values]
    y_min, y_max = min(all_y), max(all_y)
    y_pad = (y_max - y_min) * 0.08 or abs(y_max) * 0.05 or 1.0
    y_min -= y_pad
    y_max += y_pad

    def sx(x: float) -> float:
        return left + (x - x_min) / ((x_max - x_min) or 1.0) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / ((y_max - y_min) or 1.0) * plot_h

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="560" viewBox="0 0 980 560">',
        '<rect width="100%" height="100%" fill="#fbfbf8" />',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#222">{title}</text>',
    ]

    for tick in nice_ticks(y_min, y_max):
        y = sy(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e6e1d8" />')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt_tick(tick)}</text>')

    for tick in nice_ticks(x_min, x_max):
        x = sx(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#eee9df" />')
        parts.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt_tick(tick)}</text>')

    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#292724" />')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#292724" />')
    parts.append(f'<text x="{width/2:.0f}" y="{height-22}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#403b35">step</text>')
    parts.append(f'<text x="20" y="{top+plot_h/2:.0f}" transform="rotate(-90 20 {top+plot_h/2:.0f})" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#403b35">{y_label}</text>')

    legend_x = left + 10
    for i, (name, color, values) in enumerate(series):
        points = [(sx(x), sy(y)) for x, y in zip(xs, values)]
        parts.append(polyline(points, color, 2.2 if i == 0 else 2.8))
        lx = legend_x + i * 170
        parts.append(f'<line x1="{lx}" y1="{top+14}" x2="{lx+28}" y2="{top+14}" stroke="{color}" stroke-width="3" />')
        parts.append(f'<text x="{lx+36}" y="{top+18}" font-family="Arial, sans-serif" font-size="13" fill="#2b2926">{name}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def make_histogram(rows: list[dict[str, float]], out_path: Path, metric: str) -> None:
    values = [row[metric] for row in rows if metric in row]
    if len(values) < 2:
        return
    width, height = 760, 440
    left, right, top, bottom = 72, 28, 54, 64
    plot_w = width - left - right
    plot_h = height - top - bottom
    bins = min(12, max(4, round(math.sqrt(len(values)))))
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - low) / span * bins))
        counts[idx] += 1
    max_count = max(counts) or 1
    bar_gap = 5
    bar_w = plot_w / bins - bar_gap
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="440" viewBox="0 0 760 440">',
        '<rect width="100%" height="100%" fill="#fbfbf8" />',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="21" font-weight="700" fill="#222">{metric} distribution</text>',
    ]
    for i, count in enumerate(counts):
        x = left + i * (bar_w + bar_gap)
        h = count / max_count * plot_h
        y = top + plot_h - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#4f7cac" />')
    parts.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#292724" />')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#292724" />')
    parts.append(f'<text x="{left}" y="{height-28}" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt_tick(low)}</text>')
    parts.append(f'<text x="{width-right}" y="{height-28}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#615b51">{fmt_tick(high)}</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def make_plots(rows: list[dict[str, float]], out_dir: Path, window: int) -> list[Path]:
    outputs: list[Path] = []
    colors = {
        "loss": "#2f6f9f",
        "loss_ma": "#c44536",
        "logits_loss": "#3a8f68",
        "lr": "#6d597a",
        "epoch_time": "#d17a22",
        "aux_loss": "#766153",
    }

    if "loss" in rows[0]:
        loss = [row["loss"] for row in rows if "loss" in row]
        loss_rows = [row for row in rows if "loss" in row]
        series = [("loss", colors["loss"], loss), (f"loss MA{window}", colors["loss_ma"], moving_average(loss, window))]
        if all("logits_loss" in row for row in loss_rows) and any(abs(row["logits_loss"] - row["loss"]) > 1e-9 for row in loss_rows):
            series.append(("logits_loss", colors["logits_loss"], [row["logits_loss"] for row in loss_rows]))
        out = out_dir / "loss_curve.svg"
        make_line_chart(loss_rows, out, "Training Loss", series, "loss")
        outputs.append(out)

        hist = out_dir / "loss_distribution.svg"
        make_histogram(loss_rows, hist, "loss")
        outputs.append(hist)

    for metric, title, ylabel in [
        ("lr", "Learning Rate", "lr"),
        ("epoch_time", "Remaining Epoch Time", "minutes"),
        ("aux_loss", "Auxiliary Loss", "aux_loss"),
    ]:
        metric_rows = [row for row in rows if metric in row]
        if len(metric_rows) >= 2 and any(not math.isclose(row[metric], metric_rows[0][metric]) for row in metric_rows):
            out = out_dir / f"{metric}.svg"
            make_line_chart(metric_rows, out, title, [(metric, colors[metric], [row[metric] for row in metric_rows])], ylabel)
            outputs.append(out)

    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Create MiniMind training report artifacts from console logs.")
    parser.add_argument("logfile", type=Path, help="Path to a text file containing MiniMind training output.")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"), help="Directory for CSV/JSON/SVG outputs.")
    parser.add_argument("--window", type=int, default=20, help="Moving-average window for the loss curve.")
    args = parser.parse_args()

    rows = parse_log(args.logfile)
    if not rows:
        raise SystemExit(f"No MiniMind training lines found in {args.logfile}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "metrics.csv"
    summary_path = args.out_dir / "summary.json"
    markdown_path = args.out_dir / "summary.md"
    write_csv(rows, csv_path)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_summary(summary, markdown_path)
    plots = make_plots(rows, args.out_dir, args.window)

    print(f"Parsed {len(rows)} training points from {args.logfile}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {markdown_path}")
    for plot in plots:
        print(f"Wrote {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
