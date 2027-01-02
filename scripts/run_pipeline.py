"""Run the A-Lumina pipeline from the repository root, regardless of cwd.

Examples:
  python scripts/run_pipeline.py --install --gpu-full
  python path/to/A-Lumina-optimizer/scripts/run_pipeline.py --cpu-full
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
RUN_ALL = ROOT / "scripts" / "run_all.sh"


def find_bash() -> str:
    candidates = [
        shutil.which("bash"),
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit(
        "bash was not found. On Windows, install Git Bash and rerun, or call "
        r'"C:\Program Files\Git\bin\bash.exe" scripts/run_all.sh from the repository root.'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A-Lumina from the repository root.")
    parser.add_argument("--install", action="store_true", help="Install requirements.txt first.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-full", action="store_true")
    parser.add_argument("--gpu-full", action="store_true")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--resume", action="store_true", help="Skip finished records whose profile matches this run.")
    args = parser.parse_args()

    if not REQUIREMENTS.exists() or not RUN_ALL.exists():
        raise SystemExit(
            f"Repository files were not found under {ROOT}. "
            "Upload or clone the full A-Lumina repository, not only the paper/ folder."
        )

    os.chdir(ROOT)
    print(f"Repository root: {ROOT}")

    if args.install:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)])

    mode_flags = [flag for flag, enabled in (("--smoke", args.smoke), ("--cpu-full", args.cpu_full), ("--gpu-full", args.gpu_full)) if enabled]
    if not mode_flags:
        mode_flags = ["--cpu-full"]
    if len(mode_flags) > 1:
        raise SystemExit("Choose only one of --smoke, --cpu-full, or --gpu-full.")

    cmd = [find_bash(), str(RUN_ALL), mode_flags[0]]
    if args.seeds:
        cmd.append(f"--seeds={args.seeds}")
    if args.resume:
        cmd.append("--resume")
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
