"""Runtime helpers: device, seeds, thread pinning, JSON I/O, RSS."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


THREAD_DEFAULT = 4


def pin_threads(n: int | None = None) -> int:
    n = int(n or os.environ.get("ALUMINA_THREADS", THREAD_DEFAULT))
    n = max(1, n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return n


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_runtime(seed: int | None = None, threads: int | None = None) -> dict[str, Any]:
    n = pin_threads(threads)
    if seed is not None:
        set_seed(seed)
    device = get_device()
    return {"device": str(device), "threads": n}


def rss_bytes() -> int:
    if psutil is None:
        return 0
    return int(psutil.Process(os.getpid()).memory_info().rss)


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def resume_existing(path: str | Path, profile: str, enabled: bool) -> dict[str, Any] | None:
    """Return a finished record only when resume is on and its profile matches."""
    if not enabled:
        return None
    path = Path(path)
    if not path.exists():
        return None
    try:
        rec = load_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(rec, dict):
        return None
    if rec.get("profile") != profile:
        return None
    return rec


def parse_seeds(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def safe_name(name: str) -> str:
    return name.replace("+", "_").replace("/", "_").replace(" ", "_")
