import pytest

from axiomserve.types import Problem
from axiomserve.verify import verify_math
from axiomserve.verify.math_equiv import is_equiv, normalize, to_sympy
from axiomserve.verify.math_extract import extract_answer, extract_boxed, gsm8k_reference

# ----------------------------------------------------------------- extraction


@pytest.mark.parametrize(
    "text, answer, method",
    [
        ("so x = 3. \\boxed{3}", "3", "boxed"),
        ("first \\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}", "boxed"),
        ("nested \\boxed{\\sqrt{\\frac{a}{b}}} done", "\\sqrt{\\frac{a}{b}}", "boxed"),
        ("Natalia sold 48+24 = 72 clips.\n#### 72", "72", "####"),
        ("#### 1,000", "1,000", "####"),
        ("The answer is 42.", "42", "answer_phrase"),
        ("**Final Answer:** $\\frac{3}{4}$", "\\frac{3}{4}", "answer_phrase"),
        ("I think it's 7 apples and then 9 pears", "9", "last_number"),
        ("no numbers here", None, "none"),
        ("", None, "none"),
    ],
)
def test_extract_answer(text, answer, method):
    assert extract_answer(text) == (answer, method)


def test_boxed_without_braces():
    assert extract_boxed("\\boxed 5") == "5"


def test_gsm8k_reference():
    assert gsm8k_reference("blah <<2*3=6>>6\n#### 1,234") == "1234"


# ---------------------------------------------------------------- equivalence


@pytest.mark.parametrize(
    "a, b",
    [
        ("0.5", "\\frac{1}{2}"),
        ("\\dfrac12", "\\frac{1}{2}"),
        (".5", "1/2"),
        ("18.00", "18"),
        ("$18", "18"),
        ("1,000", "1000"),
        ("x = 5", "5"),
        ("10\\%", "10"),
        ("90^\\circ", "90"),
        ("5 \\text{ cm}", "5"),
        ("12 square units", "12"),
        ("2\\sqrt{3}", "\\sqrt{12}"),
        ("\\sqrt2/2", "\\frac{\\sqrt{2}}{2}"),
        ("\\frac{\\pi}{2}", "\\pi/2"),
        ("(1, 2)", "(1,2)"),
        ("[0, \\frac{1}{2})", "[0,0.5)"),
        ("1, 2", "2, 1"),
        ("x^2 + 2x + 1", "(x+1)^2"),
        ("2^{10}", "1024"),
        ("\\text{(B)}", "B"),
        ("\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}", "\\begin{pmatrix}1\\\\2\\end{pmatrix}"),
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
        ("\\infty", "\\infty"),
        ("\\sqrt[3]{8}", "2"),
        ("1\\frac{3}{4}", "\\frac{7}{4}"),   # mixed number = 1 3/4
        ("2\\frac12", "2.5"),
        ("-1\\frac{1}{2}", "-1.5"),
    ],
)
def test_equivalent(a, b):
    assert is_equiv(a, b), (normalize(a), normalize(b))


@pytest.mark.parametrize(
    "a, b",
    [
        ("0.51", "\\frac{1}{2}"),
        ("3", "4"),
        ("(1, 2)", "[1, 2]"),     # open vs closed interval
        ("(1, 2)", "(2, 1)"),     # ordered pair: order matters
        ("1\\frac{3}{4}", "\\frac{3}{4}"),    # mixed number is NOT 1 * 3/4
        ("1, 2", "1, 2, 3"),
        ("x^2", "2x"),
        ("A", "B"),
        ("", "5"),
        (None, "5"),
    ],
)
def test_not_equivalent(a, b):
    assert not is_equiv(a, b)


@pytest.mark.parametrize(
    "evil",
    [
        "__import__('os').system('echo hacked')",
        "exec('print(1)')",
        "open('/etc/passwd').read()",
        "eval(input())",
        "().__class__.__bases__",
    ],
)
def test_untrusted_strings_never_reach_eval(evil):
    assert to_sympy(evil) is None
    assert not is_equiv(evil, "5")


def test_huge_power_does_not_hang():
    # 9^9^9 would take forever to evaluate; the time limit must stop it
    assert not is_equiv("9^{9^{9}}", "1")


# ------------------------------------------------------------------ end to end


def _p(ref):
    return Problem(uid="t", dataset="math", split="test", task="math", prompt="", reference_answer=ref)


def test_verify_math_result_fields():
    r = verify_math(_p("\\frac{1}{2}"), "Step 1 ... so the answer is \\boxed{0.5}")
    assert r.correct and r.status == "correct" and r.method == "boxed" and r.extracted == "0.5"
    r = verify_math(_p("3"), "nothing useful")
    assert not r.correct and r.status == "no_answer"
