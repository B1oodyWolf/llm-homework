#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


PACKAGES = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "safetensors",
    "tqdm",
]


def import_checks() -> dict[str, object]:
    checks: dict[str, object] = {}

    try:
        from qwen_math_lora.runtime import disable_transformers_sklearn_optional

        disable_transformers_sklearn_optional()
        checks["runtime_patch"] = {"ok": True}
    except Exception as exc:
        checks["runtime_patch"] = {"ok": False, "error": repr(exc)}

    for name in ["torch", "transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes"]:
        try:
            __import__(name)
            checks[name] = {"ok": True}
        except Exception as exc:
            checks[name] = {"ok": False, "error": repr(exc)}
    return checks


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def torch_info() -> dict[str, object]:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info: dict[str, object] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "bf16_supported": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    }
    if torch.cuda.is_available():
        info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def proxy_info() -> dict[str, bool]:
    keys = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "HF_ENDPOINT", "NO_PROXY"]
    return {key: bool(os.environ.get(key)) for key in keys}


def write_markdown(report: dict[str, object], path: Path) -> None:
    packages = report["packages"]
    torch_data = report["torch"]
    proxies = report["proxy_env_present"]
    assert isinstance(packages, dict)
    assert isinstance(torch_data, dict)
    assert isinstance(proxies, dict)

    lines = [
        "# Qwen Experiment Environment",
        "",
        "## Python",
        "",
        f"- Python: `{report['python']}`",
        f"- Platform: `{report['platform']}`",
        "",
        "## Packages",
        "",
        "| package | version |",
        "| --- | ---: |",
    ]
    for name, version in packages.items():
        lines.append(f"| {name} | `{version}` |")

    lines.extend(
        [
            "",
            "## Torch",
            "",
            f"- Installed: `{torch_data.get('installed')}`",
            f"- Version: `{torch_data.get('version', '-')}`",
            f"- CUDA available: `{torch_data.get('cuda_available', False)}`",
            f"- CUDA device count: `{torch_data.get('cuda_device_count', 0)}`",
            f"- BF16 supported: `{torch_data.get('bf16_supported', False)}`",
            "",
            "## Network Environment",
            "",
            "Proxy variables are reported as present/absent only; this script does not modify them.",
            "",
            "| variable | present |",
            "| --- | ---: |",
        ]
    )
    for key, present in proxies.items():
        lines.append(f"| {key} | `{present}` |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Write an environment report for the Qwen LoRA/DPO project.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "packages": package_versions(),
        "import_checks": import_checks(),
        "torch": torch_info(),
        "proxy_env_present": proxy_info(),
    }
    json_path = args.output_dir / "environment.json"
    md_path = args.output_dir / "environment.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
