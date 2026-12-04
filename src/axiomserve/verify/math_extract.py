"""Pull the *final answer* out of a model's free-form math solution.

LLMs write answers in many styles. We try the most reliable signals first:

  1. \\boxed{...}           (MATH-style; we take the LAST box)
  2. "#### 42"             (GSM8K-style)
  3. "The answer is 42"    / "Final answer: 42" / "Answer: 42"
  4. the last number in the text (weakest fallback)

We return both the answer and *which rule* found it, because later we want to
know how often the model actually followed the requested format.
"""

from __future__ import annotations

import re

_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?|-?\$?\.\d+"


def _find_last_braced(text: str, command: str) -> str | None:
    """Return the content of the last `\\command{...}`, respecting nested braces."""
    start = text.rfind(command)
    while start != -1:
        i = start + len(command)
        # allow "\boxed {x}" and "\boxed x" (no braces, single token)
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1 : j]
            # unbalanced: look at an earlier occurrence
        elif i < len(text):
            m = re.match(r"[^\s$]+", text[i:])
            if m:
                return m.group(0)
        start = text.rfind(command, 0, start)
    return None


def extract_boxed(text: str) -> str | None:
    for cmd in ("\\boxed", "\\fbox"):
        ans = _find_last_braced(text, cmd)
        if ans is not None:
            return ans.strip()
    return None


_ANSWER_PHRASES = re.compile(
    r"(?:final answer|the answer|answer)\s*(?:is|:)?\s*[:=]?\s*(.+)",
    re.IGNORECASE,
)


def _clean_phrase_answer(s: str) -> str:
    s = s.strip()
    s = s.split("\n")[0].strip()
    # drop trailing sentence punctuation and markdown emphasis
    s = s.strip("*_ ")
    s = re.sub(r"[.\s]+$", "", s)
    s = s.strip("$ ")
    return s


def extract_answer(text: str) -> tuple[str | None, str]:
    """Return (answer, method). answer is None if nothing usable was found."""
    if not text:
        return None, "none"

    boxed = extract_boxed(text)
    if boxed is not None and boxed != "":
        return boxed, "boxed"

    m = list(re.finditer(r"####\s*(.+)", text))
    if m:
        ans = _clean_phrase_answer(m[-1].group(1))
        if ans:
            return ans, "####"

    m = list(_ANSWER_PHRASES.finditer(text))
    if m:
        ans = _clean_phrase_answer(m[-1].group(1))
        if ans:
            return ans, "answer_phrase"

    nums = re.findall(_NUMBER, text)
    if nums:
        return nums[-1].replace("$", ""), "last_number"

    return None, "none"


def gsm8k_reference(answer_field: str) -> str:
    """GSM8K gold answers end with '#### <number>'. Return the cleaned number."""
    tail = answer_field.split("####")[-1].strip()
    return tail.replace(",", "").replace("$", "").strip()
