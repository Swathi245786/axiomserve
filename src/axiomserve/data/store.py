"""Save/load problems as JSONL files plus a manifest with checksums.

data/processed/<dataset>/<split>.jsonl   one JSON object per line
data/processed/manifest.json             counts + SHA-256 of every file

The SHA-256 checksums let anyone confirm they have byte-identical data,
which is what "reproducible" means in the final report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..types import Problem


def write_jsonl(path: Path, problems: list[Problem]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    problems = sorted(problems, key=lambda p: p.uid)  # stable order -> stable checksum
    with open(path, "w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(path)


def read_jsonl(path: Path) -> list[Problem]:
    with open(path, encoding="utf-8") as f:
        return [Problem.from_dict(json.loads(line)) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(data_dir: Path, dataset: str, split: str) -> list[Problem]:
    return read_jsonl(Path(data_dir) / dataset / f"{split}.jsonl")
