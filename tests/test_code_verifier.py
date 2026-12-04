import pytest

from axiomserve.data.loaders import humaneval_row, mbpp_row
from axiomserve.verify import Verifier
from axiomserve.verify.code_sandbox import DockerSandbox, SubprocessSandbox
from axiomserve.verify.code_verifier import extract_code

MBPP_RAW = {
    "task_id": 2,
    "text": "Write a function to add two numbers.",
    "code": "def add(a, b):\n    return a + b",
    "test_list": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(0, 0) == 0"],
    "test_setup_code": "",
    "challenge_test_list": [],
}

HE_RAW = {
    "task_id": "HumanEval/0",
    "prompt": 'from typing import List\n\n\ndef total(xs: List[int]) -> int:\n    """Sum a list."""\n',
    "canonical_solution": "    return sum(xs)\n",
    "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n",
    "entry_point": "total",
}


@pytest.fixture(scope="module")
def v():
    return Verifier("subprocess", timeout_s=5)


def test_extract_code_prefers_entry_point_block():
    text = "```python\nimport math\n```\nthen\n```python\ndef total(x):\n    return 1\n```"
    code, method = extract_code(text, "total")
    assert "def total" in code and method == "fenced_entry_point"


def test_extract_code_unclosed_fence():
    code, method = extract_code("```python\ndef f():\n    return 1\n", None)
    assert "def f" in code and method == "unclosed_fence"


def test_mbpp_gold_passes(v):
    p = mbpp_row(MBPP_RAW, "train")
    r = v.verify(p, f"```python\n{p.reference_solution}\n```")
    assert r.correct, r.detail


def test_mbpp_wrong_fails(v):
    p = mbpp_row(MBPP_RAW, "train")
    r = v.verify(p, "```python\ndef add(a, b):\n    return a - b\n```")
    assert not r.correct and r.status == "incorrect" and "AssertionError" in r.detail


def test_humaneval_full_function(v):
    p = humaneval_row(HE_RAW)
    r = v.verify(p, "```python\ndef total(xs):\n    return sum(xs)\n```")
    assert r.correct, r.detail


def test_humaneval_body_only(v):
    p = humaneval_row(HE_RAW)
    r = v.verify(p, "    return sum(xs)\n")
    assert r.correct, r.detail


def test_humaneval_gold(v):
    p = humaneval_row(HE_RAW)
    r = v.verify(p, f"```python\n{p.reference_solution}\n```")
    assert r.correct, r.detail


def test_syntax_error(v):
    p = mbpp_row(MBPP_RAW, "train")
    r = v.verify(p, "```python\ndef add(a, b)\n    return a + b\n```")
    assert r.status == "syntax_error"


def test_timeout_and_children_killed():
    sb = SubprocessSandbox(timeout_s=1)
    r = sb.run("import time\nwhile True:\n    time.sleep(0.01)")
    assert r.status == "timeout" and r.duration_s < 4


def test_sandbox_has_clean_environment():
    sb = SubprocessSandbox(timeout_s=5)
    r = sb.run("import os\nassert 'AWS_SECRET_ACCESS_KEY' not in os.environ\n"
               "assert os.getcwd().split('/')[-1].startswith('axiom_sbx_')")
    assert r.passed, r.stderr


docker = pytest.mark.skipif(not DockerSandbox.available(), reason="Docker not running")


@docker
@pytest.mark.docker
def test_docker_gold_and_network_blocked():
    sb = DockerSandbox(timeout_s=5)
    sb.prepare()
    assert sb.run("assert 1 + 1 == 2").passed
    r = sb.run("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=3)")
    assert r.status == "failed"
    r = sb.run("while True:\n    pass")
    assert r.status == "timeout"


HE_HELPER_RAW = {
    "task_id": "HumanEval/x",
    "prompt": ('def is_even(n: int) -> bool:\n    """helper defined by the prompt"""\n    return n % 2 == 0\n\n\n'
               'def count_even(xs):\n    """Count even numbers using is_even."""\n'),
    "canonical_solution": "    return sum(1 for x in xs if is_even(x))\n",
    "test": "def check(candidate):\n    assert candidate([1, 2, 4]) == 2\n",
    "entry_point": "count_even",
}


def test_humaneval_full_function_can_use_prompt_helpers(v):
    # regression test: helpers defined in the prompt must still exist
    p = humaneval_row(HE_HELPER_RAW)
    r = v.verify(p, "```python\ndef count_even(xs):\n    return sum(1 for x in xs if is_even(x))\n```")
    assert r.correct, r.detail


# ---------------------------------------------------------------- LeetCode

def _leetcode():
    import test_data_pipeline as tdp  # reuse the realistic fake row

    from axiomserve.data.loaders import leetcode_row
    return leetcode_row(tdp._lc_row(4), "train")


def test_leetcode_row_shape():
    p = _leetcode()
    assert p.uid == "leetcode/add-4" and p.task == "code" and p.entry_point == "Solution().addUp"
    assert "class Solution" in p.prompt and "```python" in p.prompt
    assert "ListNode" in p.setup_code      # helpers live in setup, not in the prompt text


def test_def_name_and_extract_code_for_method_entry_points():
    from axiomserve.verify.code_verifier import def_name
    assert def_name("Solution().twoSum") == "twoSum" and def_name("f") == "f"
    text = ("```python\nprint(1)\n```\nthen\n"
            "```python\nclass Solution:\n    def addUp(self, head):\n        return 0\n```")
    code, method = extract_code(text, "Solution().addUp")
    assert "class Solution" in code and method == "fenced_entry_point"


def test_leetcode_gold_wrong_and_helpers(v):
    p = _leetcode()
    assert v.verify(p, f"```python\n{p.reference_solution}\n```").correct      # uses list_node from setup
    wrong = "```python\nclass Solution:\n    def addUp(self, head):\n        return 4\n```"
    assert not v.verify(p, wrong).correct
    missing = "```python\nclass Solution:\n    def other(self, head):\n        return 0\n```"
    assert v.verify(p, missing).status in ("incorrect", "error")


def test_leetcode_bad_rows_are_skipped():
    import test_data_pipeline as tdp

    from axiomserve.data.loaders import leetcode_row
    row = tdp._lc_row(1)
    row["test"] = ""
    assert leetcode_row(row, "train") is None


def test_leetcode_family_groups_versions():
    from axiomserve.data.loaders import leetcode_family
    assert leetcode_family("leetcode/count-pairs-ii") == leetcode_family("leetcode/count-pairs-i") == "count-pairs"
    assert leetcode_family("leetcode/two-sum") == "two-sum"
    assert leetcode_family("leetcode/vowels-of-all-substrings") == "vowels-of-all-substrings"


def test_negative_partner_skips_sibling_and_renames_method(v):
    import test_data_pipeline as tdp

    from axiomserve.cli import _as_wrong_code, _wrong_partner
    from axiomserve.data.loaders import leetcode_row
    a = leetcode_row({**tdp._lc_row(1), "task_id": "add-up-i"}, "train")
    b = leetcode_row({**tdp._lc_row(2), "task_id": "add-up-ii"}, "train")
    c = leetcode_row({**tdp._lc_row(3), "task_id": "other",
                      "entry_point": "Solution().otherName",
                      "completion": tdp._lc_row(3)["completion"].replace("addUp", "otherName")}, "train")
    assert _wrong_partner([a, b, c], 0).uid == c.uid             # never the -ii sibling
    wrong = _as_wrong_code(a, c)
    assert "def addUp(" in wrong and "otherName" not in wrong     # renamed, so the tests really run
    r = v.verify(a, f"```python\n{wrong}\n```")
    assert not r.correct and "AttributeError" not in (r.detail or "")


def test_sortedcontainers_available_in_sandbox(v):
    import test_data_pipeline as tdp

    from axiomserve.data.loaders import leetcode_row
    row = tdp._lc_row(5)
    row["prompt"] = "from sortedcontainers import SortedList\n" + row["prompt"]
    p = leetcode_row(row, "train")
    assert v.verify(p, f"```python\n{p.reference_solution}\n```").correct


def test_docker_outage_is_retried_not_labeled_wrong(monkeypatch):
    import axiomserve.verify.code_sandbox as cs
    sb = cs.DockerSandbox()
    down = cs.SandboxResult("failed", 125, "", "failed to connect to the docker API at unix:///x.sock", 0.0)
    ok = cs.SandboxResult("passed", 0, "", "", 0.1)
    calls = iter([down, down, ok])
    monkeypatch.setattr(sb, "_run_once", lambda prog: next(calls))
    monkeypatch.setattr(cs, "DOCKER_RETRY_WAIT_S", 0.0)
    assert sb.run("print(1)").status == "passed"                  # recovered after Docker came back

    monkeypatch.setattr(sb, "_run_once", lambda prog: down)
    with pytest.raises(cs.DockerUnavailable):                      # stays down -> stop loudly
        sb.run("print(1)")
    # an ordinary failing program is NOT retried
    bad = cs.SandboxResult("failed", 1, "", "AssertionError", 0.1)
    monkeypatch.setattr(sb, "_run_once", lambda prog: bad)
    assert sb.run("assert False").status == "failed"
