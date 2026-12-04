"""Decide whether two math answers mean the same thing.

"1/2", "0.5", "\\frac{1}{2}" and "\\dfrac12" should all match. We do this in
three layers, cheapest first:

  1. String normalization  (remove LaTeX decoration, units, spaces, ...)
  2. Structure             (tuples, intervals, lists, matrices -> compare piece by piece)
  3. Symbolic / numeric    (convert to a SymPy expression and compare values)

SECURITY NOTE: SymPy's parser runs Python `eval` internally. Model output is
untrusted text, so before we ever hand a string to SymPy we check that it only
contains digits, operators, brackets and a small whitelist of names
(sqrt, pi, sin, ...) or single-letter variables. Anything else is compared as a
plain string only. This stops an answer like `__import__('os').system(...)`
from ever being executed.
"""

from __future__ import annotations

import math
import random
import re
import signal
import threading
from contextlib import contextmanager

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# --------------------------------------------------------------------------- #
# 1. String normalization
# --------------------------------------------------------------------------- #

_TEXT_CMDS = ("\\text", "\\textbf", "\\textit", "\\mathrm", "\\mathbf", "\\mbox", "\\operatorname")

_UNIT_WORDS = (
    "units", "unit", "square", "sq", "feet", "foot", "ft", "inches", "inch", "meters", "meter",
    "cm", "centimeters", "km", "miles", "mile", "mph", "hours", "hour", "minutes", "minute",
    "seconds", "second", "days", "day", "weeks", "years", "dollars", "dollar", "cents", "cent",
    "degrees", "degree", "pounds", "lbs", "ounces", "kg", "grams", "liters", "gallons",
)


def _strip_text_commands(s: str) -> str:
    """\\text{cm} -> cm   (keeps the content, drops the command)."""
    for cmd in _TEXT_CMDS:
        while True:
            i = s.find(cmd + "{")
            if i == -1:
                break
            j, depth = i + len(cmd), 0
            for k in range(j, len(s)):
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                    if depth == 0:
                        s = s[:i] + s[j + 1 : k] + s[k + 1 :]
                        break
            else:
                break  # unbalanced; give up on this command
    return s


def _fix_fracs(s: str) -> str:
    """\\frac12 -> \\frac{1}{2},  \\frac1{b} -> \\frac{1}{b}."""
    out = []
    parts = s.split("\\frac")
    out.append(parts[0])
    for p in parts[1:]:
        out.append("\\frac")
        if p.startswith("{"):
            out.append(p)
            continue
        if len(p) < 2:
            out.append(p)
            continue
        a, rest = p[0], p[1:]
        if rest.startswith("{"):
            out.append("{" + a + "}" + rest)
        else:
            out.append("{" + a + "}{" + rest[0] + "}" + rest[1:])
    return "".join(out)


def _fix_sqrt(s: str) -> str:
    """\\sqrt2 -> \\sqrt{2}."""
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def normalize(ans: str | None) -> str:
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("\n", " ")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = re.sub(r"(?<!\\)\\ ", " ", s).replace("~", " ")  # "\ " (LaTeX space), not "\\ "
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\displaystyle", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\(", "").replace("\\)", "")
    s = _strip_text_commands(s)
    # degrees and percent
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    # leading "x =" / "y=" for single-variable answers like "x = 5"
    s = re.sub(r"^\s*[a-zA-Z]\s*=\s*(?=[^=]+$)", "", s)
    # trailing unit words: "12 cm", "5 square units"
    words = s.split()
    while len(words) > 1 and words[-1].lower().strip(".") in _UNIT_WORDS:
        words.pop()
    s = " ".join(words)
    s = s.rstrip(".").strip()
    s = s.replace(" ", "")
    # thousands separators: only when the whole thing is a single number
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    # .5 -> 0.5
    s = re.sub(r"(?<![\d])\.(\d)", r"0.\1", s)
    # trailing zeros in decimals: 18.00 -> 18, 2.50 -> 2.5
    if re.fullmatch(r"-?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")
    s = _fix_fracs(s)
    # mixed numbers: in math answers "1\frac{3}{4}" means 1 3/4 = 7/4, NOT 1 * 3/4
    m = re.fullmatch(r"(-?)(\d+)\\frac\{(\d+)\}\{(\d+)\}", s)
    if m and int(m.group(4)) != 0:
        sign, whole, num, den = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        s = f"{sign}\\frac{{{whole * den + num}}}{{{den}}}"
    s = _fix_sqrt(s)
    # multiple choice: "(A)" -> "A"
    m = re.fullmatch(r"\(([A-Ea-e])\)", s)
    if m:
        s = m.group(1).upper()
    # outer braces: "{5}" -> "5"
    while s.startswith("{") and s.endswith("}") and _balanced(s[1:-1]):
        s = s[1:-1]
    return s


def _balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


# --------------------------------------------------------------------------- #
# 2. Structure: split "(1,2)" / "[0,1)" / "1, 2" / pmatrix into parts
# --------------------------------------------------------------------------- #


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _as_matrix(s: str) -> list[list[str]] | None:
    m = re.fullmatch(r"\\begin\{[pbv]?matrix\}(.*)\\end\{[pbv]?matrix\}", s)
    if not m:
        return None
    rows = [r for r in m.group(1).split("\\\\") if r != ""]
    return [r.split("&") for r in rows]


# --------------------------------------------------------------------------- #
# 3. Safe LaTeX -> SymPy
# --------------------------------------------------------------------------- #

_ALLOWED_NAMES = {"sqrt", "pi", "sin", "cos", "tan", "log", "ln", "exp", "oo", "E", "I"}
_SAFE_CHARS = re.compile(r"^[0-9a-zA-Z+\-*/^().\s_]*$")
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _replace_braced_command(s: str, cmd: str, nargs: int, fmt) -> str:
    """Replace \\cmd{a}{b} with fmt(a, b) handling nested braces."""
    while True:
        i = s.find(cmd + "{")
        if i == -1:
            return s
        j = i + len(cmd)
        args = []
        for _ in range(nargs):
            if j >= len(s) or s[j] != "{":
                return s
            depth = 0
            for k in range(j, len(s)):
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                    if depth == 0:
                        args.append(s[j + 1 : k])
                        j = k + 1
                        break
            else:
                return s
        s = s[:i] + fmt(*args) + s[j:]


def latex_to_plain(s: str) -> str:
    """Convert the small LaTeX subset that appears in answers into SymPy syntax."""
    s = _replace_braced_command(s, "\\frac", 2, lambda a, b: f"(({a})/({b}))")
    s = _replace_braced_command(s, "\\binom", 2, lambda a, b: f"binomial({a},{b})")
    s = re.sub(r"\\sqrt\[(\w+)\]\{", r"root{\1}{", s)
    s = _replace_braced_command(s, "root", 2, lambda n, a: f"(({a})**(1/({n})))")
    s = _replace_braced_command(s, "\\sqrt", 1, lambda a: f"sqrt({a})")
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\sin", "sin").replace("\\cos", "cos").replace("\\tan", "tan")
    s = s.replace("\\ln", "log").replace("\\log", "log").replace("\\exp", "exp")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    return s


def _is_safe(plain: str) -> bool:
    if len(plain) > 200 or "__" in plain or not _SAFE_CHARS.match(plain):
        return False
    for name in re.findall(r"[A-Za-z_]+", plain):
        if name not in _ALLOWED_NAMES and name != "binomial" and len(name) != 1:
            return False
    return True


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float):
    """SIGALRM-based timeout (Unix main thread only; otherwise no limit)."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def to_sympy(s: str):
    """Return a SymPy expression, or None if the string is not safely parseable."""
    plain = latex_to_plain(s)
    if "\\" in plain or not _is_safe(plain):
        return None
    local = {"binomial": sympy.binomial, "sqrt": sympy.sqrt, "pi": sympy.pi, "oo": sympy.oo,
             "log": sympy.log, "exp": sympy.exp, "E": sympy.E, "I": sympy.I}
    try:
        with _time_limit(2.0):
            return parse_expr(plain, local_dict=local, transformations=_TRANSFORMS, evaluate=True)
    except _Timeout:
        return None
    except Exception:
        return None


def _numeric_close(a: complex, b: complex, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(b))


def sympy_equal(a, b) -> bool:
    """Compare two SymPy expressions: exactly, numerically, then at random points."""
    try:
        with _time_limit(3.0):
            if a == b:
                return True
            free = a.free_symbols | b.free_symbols
            if not free:
                va, vb = complex(sympy.N(a)), complex(sympy.N(b))
                if any(map(math.isnan, (va.real, vb.real))):
                    return False
                return _numeric_close(va, vb)
            # with variables: test at several random points (fast and robust)
            rng = random.Random(0)
            syms = sorted(free, key=str)
            for _ in range(5):
                point = {x: rng.uniform(0.5, 2.5) for x in syms}
                va = complex(sympy.N(a.subs(point)))
                vb = complex(sympy.N(b.subs(point)))
                if not _numeric_close(va, vb, 1e-6):
                    return False
            return True
    except (_Timeout, Exception):
        return False


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def is_equiv(pred: str | None, ref: str | None) -> bool:
    if pred is None or ref is None:
        return False
    p, r = normalize(pred), normalize(ref)
    if p == "" or r == "":
        return False
    if p == r:
        return True
    if p.lower() == r.lower() and not re.search(r"[0-9]", p):
        return True

    # matrices
    mp, mr = _as_matrix(p), _as_matrix(r)
    if mp is not None or mr is not None:
        if mp is None or mr is None or len(mp) != len(mr):
            return False
        return all(
            len(rp) == len(rr) and all(is_equiv(x, y) for x, y in zip(rp, rr))
            for rp, rr in zip(mp, mr)
        )

    # tuples / intervals: "(1,2)" vs "(1, 2)"; bracket types must match
    if len(p) > 1 and len(r) > 1 and p[0] in "([" and r[0] in "([" and p[-1] in ")]" and r[-1] in ")]":
        pp, rp = _split_top_level(p[1:-1]), _split_top_level(r[1:-1])
        if len(pp) > 1 or len(rp) > 1:
            if (p[0], p[-1]) != (r[0], r[-1]) or len(pp) != len(rp):
                return False
            return all(is_equiv(x, y) for x, y in zip(pp, rp))

    # sets of solutions: "1,2" vs "2,1" (order does not matter)
    pp, rp = _split_top_level(p), _split_top_level(r)
    if len(pp) > 1 or len(rp) > 1:
        if len(pp) != len(rp):
            return False
        remaining = list(rp)
        for x in pp:
            for i, y in enumerate(remaining):
                if is_equiv(x, y):
                    remaining.pop(i)
                    break
            else:
                return False
        return True

    ep, er = to_sympy(p), to_sympy(r)
    if ep is None or er is None:
        return False
    return sympy_equal(ep, er)
