"""Download the five benchmark datasets and convert them into `Problem` objects.

| name      | source on Hugging Face            | used for                 |
|-----------|----------------------------------|--------------------------|
| gsm8k     | openai/gsm8k (main)              | grade-school math        |
| math      | EleutherAI/hendrycks_math (train)| competition math (train) |
|           | HuggingFaceH4/MATH-500 (test)    | competition math (test)  |
| mbpp      | google-research-datasets/mbpp    | basic Python coding      |
| humaneval | openai/openai_humaneval          | Python coding (test)     |
| leetcode  | newfacade/LeetCodeDataset        | harder Python coding     |

Each converter is a pure function of one raw row, so it can be unit-tested
without the internet (see tests/test_loaders.py).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

from ..types import Problem
from ..verify.math_extract import extract_boxed, gsm8k_reference
from .prompts import HUMANEVAL_TEMPLATE, LEETCODE_TEMPLATE, MATH_TEMPLATE, MBPP_TEMPLATE

MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ----------------------------- row converters ------------------------------ #

def gsm8k_row(row: dict[str, Any], split: str) -> Problem:
    q = row["question"]
    return Problem(
        uid=f"gsm8k/{_short_hash(q)}",
        dataset="gsm8k", split=split, task="math",
        prompt=MATH_TEMPLATE.format(question=q),
        reference_answer=gsm8k_reference(row["answer"]),
        reference_solution=row["answer"],
        metadata={"question": q},
    )


def math_train_row(row: dict[str, Any], split: str) -> Problem | None:
    q, sol = row["problem"], row["solution"]
    ans = extract_boxed(sol)
    if not ans:
        return None  # a handful of MATH solutions have no (or an empty) \boxed answer
    return Problem(
        uid=f"math/{_short_hash(q)}",
        dataset="math", split=split, task="math",
        prompt=MATH_TEMPLATE.format(question=q),
        reference_answer=ans,
        reference_solution=sol,
        metadata={"question": q, "level": row.get("level"), "subject": row.get("type")},
    )


def math500_row(row: dict[str, Any], split: str) -> Problem | None:
    q = row["problem"]
    if not str(row.get("answer") or "").strip():
        return None
    return Problem(
        uid=f"math/{_short_hash(q)}",
        dataset="math", split=split, task="math",
        prompt=MATH_TEMPLATE.format(question=q),
        reference_answer=row["answer"],
        reference_solution=row["solution"],
        metadata={"question": q, "level": row.get("level"), "subject": row.get("subject"),
                  "source_id": row.get("unique_id")},
    )


def mbpp_row(row: dict[str, Any], split: str) -> Problem:
    tests = list(row["test_list"])
    return Problem(
        uid=f"mbpp/{row['task_id']}",
        dataset="mbpp", split=split, task="code",
        prompt=MBPP_TEMPLATE.format(first_test=tests[0], question=row["text"]),
        reference_solution=row["code"],
        tests=tests,
        setup_code=row.get("test_setup_code") or "",
        metadata={"question": row["text"], "task_id": row["task_id"]},
    )


def humaneval_row(row: dict[str, Any], split: str = "test") -> Problem:
    return Problem(
        uid=f"humaneval/{row['task_id']}",
        dataset="humaneval", split=split, task="code",
        prompt=HUMANEVAL_TEMPLATE.format(signature=row["prompt"]),
        reference_solution=row["prompt"] + row["canonical_solution"],
        tests=[row["test"]],
        entry_point=row["entry_point"],
        metadata={"signature_prompt": row["prompt"], "task_id": row["task_id"]},
    )


def leetcode_family(uid: str) -> str:
    """`leetcode/count-pairs-ii` -> `count-pairs`: versions i/ii/iii of one problem share a family."""
    slug = uid.split("/", 1)[-1]
    return re.sub(r"-(i|ii|iii|iv|v)$", "", slug)


def leetcode_row(row: dict[str, Any], split: str) -> Problem | None:
    """LeetCodeDataset row. `prompt` is a Python preamble (stdlib imports + ListNode/TreeNode
    helpers) that both solutions and tests rely on, so it becomes `setup_code`. The entry point
    looks like `Solution().twoSum`; the tests call `check(candidate)` with it."""
    desc, starter, ep = row.get("problem_description"), row.get("starter_code"), row.get("entry_point")
    if not desc or not starter or not ep or not row.get("test") or not row.get("completion"):
        return None
    return Problem(
        uid=f"leetcode/{row['task_id']}",
        dataset="leetcode", split=split, task="code",
        prompt=LEETCODE_TEMPLATE.format(question=desc.strip(), starter=starter.rstrip()),
        reference_solution=row["completion"],
        tests=[row["test"]],
        entry_point=ep,
        setup_code=row.get("prompt") or "",
        metadata={"question": desc.strip(), "task_id": row["task_id"],
                  "question_id": row.get("question_id"), "difficulty": row.get("difficulty"),
                  "tags": list(row.get("tags") or []), "estimated_date": str(row.get("estimated_date") or "")},
    )


# ----------------------------- download helpers ---------------------------- #

def _load(name: str, config: str | None = None, split: str | None = None):
    from datasets import load_dataset  # imported lazily: tests don't need it

    return load_dataset(name, config, split=split)


def load_gsm8k() -> dict[str, list[dict]]:
    ds = _load("openai/gsm8k", "main")
    return {"train": list(ds["train"]), "test": list(ds["test"])}


def load_math() -> dict[str, list[dict]]:
    train: list[dict] = []
    for subject in MATH_SUBJECTS:
        train.extend(_load("EleutherAI/hendrycks_math", subject, split="train"))
    test = list(_load("HuggingFaceH4/MATH-500", split="test"))
    return {"train": train, "test": test}


def load_mbpp() -> dict[str, list[dict]]:
    ds = _load("google-research-datasets/mbpp", "full")
    return {k: list(ds[k]) for k in ("train", "validation", "test", "prompt")}


def load_humaneval() -> dict[str, list[dict]]:
    return {"test": list(_load("openai/openai_humaneval", split="test"))}


def load_leetcode() -> dict[str, list[dict]]:
    ds = _load("newfacade/LeetCodeDataset")
    return {"train": list(ds["train"]), "test": list(ds["test"])}


def convert(rows: Iterable[dict], fn, split: str) -> list[Problem]:
    out = []
    for r in rows:
        p = fn(r, split)
        if p is not None:
            out.append(p)
    return out
