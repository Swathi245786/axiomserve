"""Check a model's code answer by running the dataset's unit tests on it.

Steps:
  1. Pull the code out of the model's reply (it is usually inside ```python fences).
  2. Build one test program:  setup code + model code + the dataset's tests.
  3. Run that program in a sandbox. Exit code 0 means every assert passed.
"""

from __future__ import annotations

import re

from ..types import Problem, VerifyResult
from .code_sandbox import SandboxResult

_FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


def def_name(entry_point: str | None) -> str | None:
    """`Solution().twoSum` -> `twoSum`; `has_close_elements` -> unchanged."""
    if not entry_point:
        return None
    return entry_point.rsplit(".", 1)[-1]


def extract_code(text: str, entry_point: str | None = None) -> tuple[str, str]:
    """Return (code, method)."""
    entry_point = def_name(entry_point)
    blocks = _FENCE.findall(text or "")
    if blocks:
        if entry_point:
            with_def = [b for b in blocks if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", b)]
            if with_def:
                return with_def[-1], "fenced_entry_point"
        with_any_def = [b for b in blocks if "def " in b]
        return (with_any_def[-1] if with_any_def else blocks[-1]), "fenced"
    # an unclosed fence (model ran out of tokens): take everything after it
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", text or "", re.DOTALL)
    if m:
        return m.group(1), "unclosed_fence"
    return text or "", "raw"


def _prompt_imports(prompt: str) -> str:
    """HumanEval prompts start with imports (e.g. `from typing import List`). Keep them."""
    lines = [ln for ln in prompt.splitlines() if re.match(r"\s*(from\s+\S+\s+)?import\s", ln)]
    return "\n".join(lines)


def _compiles(source: str) -> bool:
    """Syntax check only. `compile` never runs the code, so this is safe on untrusted text."""
    try:
        compile(source, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def build_program(problem: Problem, code: str) -> str:
    if problem.dataset == "humaneval":
        ep = problem.entry_point or ""
        signature = problem.metadata.get("signature_prompt", "")
        if re.search(rf"def\s+{re.escape(ep)}\s*\(", code):
            # The model wrote the whole function. We still put the ORIGINAL prompt first,
            # because some HumanEval prompts define imports and helper functions
            # (e.g. HumanEval/10 defines is_palindrome) that the solution relies on.
            # The prompt's own function holds only a docstring, which is valid Python,
            # and the model's definition below replaces it.
            body = signature + "\n\n" + code
            if not _compiles(body):
                # e.g. the prompt's function has no docstring; keep just its imports
                body = _prompt_imports(signature) + "\n\n" + code
        else:
            # the model only wrote the function body: append it to the original signature
            body = signature + code
        test = "\n".join(problem.tests)
        return f"{body}\n\n{test}\n\ncheck({ep})\n"
    if problem.dataset == "leetcode":
        # preamble (imports, ListNode/TreeNode helpers) + the model's class + check(Solution().method)
        test = "\n".join(problem.tests)
        return f"{problem.setup_code}\n\n{code}\n\n{test}\n\ncheck({problem.entry_point})\n"
    # MBPP and generic: setup + code + asserts
    tests = "\n".join(problem.tests)
    return f"{problem.setup_code}\n{code}\n\n{tests}\n"


def verify_code(problem: Problem, completion: str, sandbox) -> VerifyResult:
    code, method = extract_code(completion, problem.entry_point)
    if not code.strip():
        return VerifyResult(False, "no_answer", extracted="", method=method, detail="empty code")
    program = build_program(problem, code)
    res: SandboxResult = sandbox.run(program)
    status = {
        "passed": "correct",
        "failed": "incorrect",
        "timeout": "timeout",
        "syntax_error": "syntax_error",
    }[res.status]
    tail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else ""
    return VerifyResult(res.passed, status, extracted=code, method=method, detail=tail,
                        duration_s=res.duration_s)
