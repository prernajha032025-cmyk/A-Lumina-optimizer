"""Write SHA-256 checksums for source, results, and paper artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "checksums.sha256"

INCLUDE_DIRS = [
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "results",
    ROOT / "paper",
    ROOT / "data" / "nlp",
]
INCLUDE_FILES = [ROOT / "requirements.txt", ROOT / "README.md"]
SKIP_SUFFIXES = {".pyc", ".aux", ".log", ".out", ".toc", ".synctex.gz", ".fls", ".fdb_latexmk"}
SKIP_NAMES = {"checksums.sha256"}


def iter_files():
    for path in INCLUDE_FILES:
        if path.exists():
            yield path
    for folder in INCLUDE_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.name in SKIP_NAMES:
                continue
            if path.suffix in SKIP_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            yield path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for path in iter_files():
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{sha256(path)}  {rel}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(lines)} files)")


if __name__ == "__main__":
    main()
