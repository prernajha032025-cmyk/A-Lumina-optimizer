"""Merge GPU summary artifacts with local CPU logs without overwriting CPU provenance."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu-stats",
        default=str(ROOT / "results" / "gpu_summary" / "stats_summary.json"),
        help="Path to GPU stats_summary.json copied from Colab or Kaggle.",
    )
    parser.add_argument(
        "--cpu-stats",
        default=str(ROOT / "results" / "stats_summary.json"),
    )
    parser.add_argument(
        "--cpu-env",
        default=str(ROOT / "results" / "env_manifest.json"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "merged_summary.json"),
    )
    args = parser.parse_args()

    cpu_stats = load(Path(args.cpu_stats))
    gpu_stats = load(Path(args.gpu_stats))
    cpu_env = load(Path(args.cpu_env))
    if cpu_stats is None:
        raise SystemExit(f"CPU stats not found: {args.cpu_stats}")

    merged = {
        "merged_at_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_provenance": {
            "env_manifest": cpu_env,
            "stats_summary_path": str(Path(args.cpu_stats)),
            "honesty_label": (cpu_env or {}).get("honesty_label", "CPU-Verified Local Benchmarks"),
            "note": "CPU records are preserved unchanged. GPU metrics are stored alongside, not overwritten.",
        },
        "cpu_stats": cpu_stats,
        "gpu_stats": gpu_stats,
        "gpu_available": gpu_stats is not None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {out}")
    if gpu_stats is None:
        print("GPU stats were not found; merged file contains CPU provenance only.")
        print(
            "Copy the Colab/Kaggle file to results/gpu_summary/stats_summary.json, "
            "then rerun: python scripts/merge_gpu_results.py"
        )


if __name__ == "__main__":
    main()
