"""Write results/env_manifest.json with hardware and software provenance."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from .runtime import configure_runtime, repo_root, save_json

try:
    import psutil
except Exception:
    psutil = None


def _cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _git_hash(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def collect_manifest(profile: str = "cpu-laptop") -> dict:
    info = configure_runtime()
    root = repo_root()
    ram_total = int(psutil.virtual_memory().total) if psutil is not None else 0
    cpu_logical = os.cpu_count() or 0
    cpu_physical = psutil.cpu_count(logical=False) if psutil is not None else None
    return {
        "cpu_logical_count": cpu_logical,
        "cpu_model": _cpu_model(),
        "cpu_physical_count": cpu_physical,
        "cuda_peak_vram_claimed": False,
        "device": info["device"],
        "git_hash": _git_hash(root),
        "gpu_tokens_per_sec_claimed": False,
        "honesty_label": "CPU-Verified Local Benchmarks"
        if info["device"] == "cpu"
        else "GPU Benchmarks",
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "os": platform.platform(),
        "os_release": platform.release(),
        "os_system": platform.system(),
        "profile": profile,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "ram_total_bytes": ram_total,
        "ram_total_gb": round(ram_total / (1024**3), 3) if ram_total else None,
        "thread_count": info["threads"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop")
    parser.add_argument(
        "--out",
        default=str(repo_root() / "results" / "env_manifest.json"),
    )
    args = parser.parse_args()
    payload = collect_manifest(args.profile)
    save_json(args.out, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
