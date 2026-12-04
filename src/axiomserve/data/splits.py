"""Deterministic train/val splits and contamination checks.

Why hash-based splitting? `random.shuffle` depends on the order rows arrive in.
Here each problem's split depends only on (seed, uid), so the same problem
always lands in the same split on every machine, forever.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from ..types import Problem


def _bucket(uid: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def split_train_val(problems: list[Problem], val_fraction: float, seed: int, group=None):
    """`group(uid)` keeps related problems together (e.g. LeetCode `foo-i` and `foo-ii`)."""
    train, val = [], []
    for p in problems:
        if _bucket(group(p.uid) if group else p.uid, seed) < val_fraction:
            val.append(replace(p, split="val"))
        else:
            train.append(replace(p, split="train"))
    return train, val


def dedupe(problems: list[Problem]) -> tuple[list[Problem], int]:
    seen, out = set(), []
    for p in problems:
        if p.uid in seen:
            continue
        seen.add(p.uid)
        out.append(p)
    return out, len(problems) - len(out)


def _norm_text(p: Problem) -> str:
    text = p.metadata.get("question") or p.prompt
    return re.sub(r"\s+", " ", text.lower()).strip()


def overlap(a: list[Problem], b: list[Problem]) -> list[str]:
    """uids in `b` whose normalized question text also appears in `a`."""
    seen = {_norm_text(p) for p in a}
    return [p.uid for p in b if _norm_text(p) in seen]
