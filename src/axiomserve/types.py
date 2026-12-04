"""Core data types shared by every part of AxiomServe.

A `Problem` is one task we can send to the LLM (a math question or a coding task).
A `VerifyResult` is what a verifier returns after checking one model answer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TaskType = Literal["math", "code"]


@dataclass
class Problem:
    uid: str                      # globally unique id, e.g. "gsm8k/3f2a..." or "humaneval/HumanEval/0"
    dataset: str                  # "gsm8k" | "math" | "mbpp" | "humaneval" | "leetcode"
    split: str                    # "train" | "val" | "test" | "fewshot"
    task: TaskType                # "math" or "code"
    prompt: str                   # the text we will show the LLM
    reference_answer: str | None = None    # math only: the gold final answer
    reference_solution: str | None = None  # full gold solution (worked steps or code)
    tests: list[str] = field(default_factory=list)  # code only: test code snippets
    entry_point: str | None = None         # code only: function name (HumanEval)
    setup_code: str = ""                   # code only: code to run before the solution
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Problem:
        return cls(**d)


Status = Literal["correct", "incorrect", "no_answer", "timeout", "error", "syntax_error"]


@dataclass
class VerifyResult:
    correct: bool
    status: Status
    extracted: str | None = None   # the answer/code we pulled out of the model's text
    method: str | None = None      # how we extracted it (e.g. "boxed", "####", "last_number")
    detail: str = ""               # short human-readable explanation or error tail
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
