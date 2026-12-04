"""Verifiers: decide automatically whether a model's answer is correct.

    from axiomserve.verify import Verifier
    v = Verifier(sandbox_backend="docker")
    result = v.verify(problem, model_text)
    result.correct  # True / False

These are used for TRAINING LABELS and FINAL EVALUATION only. At serving time
the system does not know the right answer - predicting correctness is exactly
the job of the learned controller (Phase 3).
"""

from __future__ import annotations

import time

from ..types import Problem, VerifyResult
from .code_sandbox import make_sandbox
from .code_verifier import verify_code
from .math_equiv import is_equiv
from .math_extract import extract_answer


def verify_math(problem: Problem, completion: str) -> VerifyResult:
    start = time.perf_counter()
    ans, method = extract_answer(completion)
    if ans is None:
        return VerifyResult(False, "no_answer", None, method, "no answer found",
                            time.perf_counter() - start)
    ok = is_equiv(ans, problem.reference_answer)
    return VerifyResult(ok, "correct" if ok else "incorrect", ans, method,
                        f"ref={problem.reference_answer!r}", time.perf_counter() - start)


class Verifier:
    def __init__(self, sandbox_backend: str = "subprocess", timeout_s: float = 10.0):
        self.sandbox = make_sandbox(sandbox_backend, timeout_s=timeout_s)

    def verify(self, problem: Problem, completion: str) -> VerifyResult:
        if problem.task == "math":
            return verify_math(problem, completion)
        if problem.task == "code":
            return verify_code(problem, completion, self.sandbox)
        raise ValueError(f"unknown task type {problem.task}")


__all__ = ["Verifier", "verify_math", "verify_code", "extract_answer", "is_equiv"]
