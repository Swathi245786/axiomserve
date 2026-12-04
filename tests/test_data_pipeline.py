"""Tests for the data pipeline that run WITHOUT internet, using tiny fake datasets."""

import json

from axiomserve import cli
from axiomserve.data import loaders, splits, store
from axiomserve.data.loaders import gsm8k_row, math500_row, math_train_row


def _fake_sources(monkeypatch):
    gsm_train = [{"question": f"Q{i}: what is {i}+{i}?", "answer": f"{i}+{i}={2*i}\n#### {2*i}"}
                 for i in range(60)]
    gsm_test = [{"question": f"T{i}: what is {i}*3?", "answer": f"#### {3*i}"} for i in range(10)]
    math_train = [{"problem": f"MP{i}", "solution": f"so \\boxed{{\\frac{{{i}}}{{{i+1}}}}}",
                   "level": "Level 1", "type": "Algebra"} for i in range(40)]
    math_train.append({"problem": "no box", "solution": "the answer is 3", "level": "", "type": ""})
    math_train.append({"problem": "MT0", "solution": "\\boxed{1}", "level": "", "type": ""})  # leak
    math_test = [{"problem": f"MT{i}", "solution": f"\\boxed{{{i}}}", "answer": str(i),
                  "subject": "Algebra", "level": 1, "unique_id": f"t/{i}"} for i in range(8)]
    mbpp = {
        k: [{"task_id": 1000 * j + i, "text": f"{k}: return {i}",
             "code": f"def f{j}_{i}():\n    return {i}", "test_list": [f"assert f{j}_{i}() == {i}"],
             "test_setup_code": "", "challenge_test_list": []} for i in range(n)]
        for j, (k, n) in enumerate([("train", 6), ("validation", 2), ("test", 4), ("prompt", 1)])
    }
    # plant a leak like the real MBPP one: a train problem with the same text as a test problem
    leak = dict(mbpp["test"][0], task_id=99999)
    mbpp["train"].append(leak)
    he = [{"task_id": f"HumanEval/{i}", "prompt": f"def g{i}():\n",
           "canonical_solution": f"    return {i}\n",
           "test": f"def check(c):\n    assert c() == {i}\n", "entry_point": f"g{i}"}
          for i in range(3)]
    monkeypatch.setattr(loaders, "load_gsm8k", lambda: {"train": gsm_train, "test": gsm_test})
    monkeypatch.setattr(loaders, "load_math", lambda: {"train": math_train, "test": math_test})
    monkeypatch.setattr(loaders, "load_mbpp", lambda: mbpp)
    monkeypatch.setattr(loaders, "load_humaneval", lambda: {"test": he})
    monkeypatch.setattr(loaders, "load_leetcode", lambda: {
        "train": [_lc_row(i) for i in range(40)] + [{**_lc_row(200), "task_id": "add-100-ii"}],
        "test": [{**_lc_row(100), "task_id": "add-100-i"}] + [_lc_row(101 + i) for i in range(4)]})


LC_PREAMBLE = (
    "import collections\nfrom typing import *\n\n"
    "class ListNode:\n    def __init__(self, val=0, next=None):\n        self.val = val\n        self.next = next\n\n"
    "def list_node(values):\n    head = ListNode()\n    cur = head\n    for v in values:\n"
    "        cur.next = ListNode(v)\n        cur = cur.next\n    return head.next\n"
)


def _lc_row(i: int) -> dict:
    """Shaped like a real newfacade/LeetCodeDataset row (preamble prompt, class Solution, check())."""
    return {
        "task_id": f"add-{i}", "question_id": i, "difficulty": "Easy", "tags": ["Math"],
        "problem_description": f"Return the sum of the linked list values plus {i}.",
        "starter_code": "class Solution:\n    def addUp(self, head: Optional[ListNode]) -> int:\n        ",
        "prompt": LC_PREAMBLE,
        "completion": (f"class Solution:\n    def addUp(self, head: Optional[ListNode]) -> int:\n"
                       f"        s = {i}\n        while head:\n            s += head.val\n"
                       f"            head = head.next\n        return s\n"),
        "entry_point": "Solution().addUp",
        "test": (f"def check(candidate):\n    assert candidate(head = list_node([1, 2])) == {i + 3}\n"
                 f"    assert candidate(head = list_node([])) == {i}\n"),
        "estimated_date": "2020-01-01T00:00:00",
    }


def test_row_converters():
    p = gsm8k_row({"question": "Q", "answer": "x\n#### 1,200"}, "train")
    assert p.reference_answer == "1200" and p.task == "math" and "\\boxed{}" in p.prompt
    assert math_train_row({"problem": "P", "solution": "no box"}, "train") is None
    p = math500_row({"problem": "P", "solution": "s", "answer": "\\frac12"}, "test")
    assert p.reference_answer == "\\frac12"


def test_split_is_deterministic_and_order_independent():
    probs = [gsm8k_row({"question": f"q{i}", "answer": "#### 1"}, "train") for i in range(500)]
    a_tr, a_va = splits.split_train_val(probs, 0.1, seed=7)
    b_tr, b_va = splits.split_train_val(list(reversed(probs)), 0.1, seed=7)
    assert {p.uid for p in a_va} == {p.uid for p in b_va}
    assert 25 < len(a_va) < 80  # roughly 10%
    c_tr, c_va = splits.split_train_val(probs, 0.1, seed=8)
    assert {p.uid for p in a_va} != {p.uid for p in c_va}


def test_prepare_and_verify_end_to_end(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    out = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())

    assert manifest["notes"]["math_train_without_boxed_answer"] == 1
    assert manifest["notes"]["math_train_removed_for_test_overlap"] == 1   # MT0 leak removed
    assert all(v == 0 for v in manifest["contamination_test_vs_trainval"].values())
    assert manifest["datasets"]["mbpp"]["fewshot"]["count"] == 1
    assert manifest["notes"]["removed_for_test_overlap"]["mbpp"]["train"] == ["mbpp/99999"]
    assert manifest["datasets"]["mbpp"]["train"]["count"] == 6   # leak removed, 6 originals kept
    g = manifest["datasets"]["gsm8k"]
    assert g["train"]["count"] + g["val"]["count"] == 60

    # checksums are reproducible: running again gives identical files
    first = {(d, s): m["sha256"] for d, v in manifest["datasets"].items() for s, m in v.items()}
    cli.main(["prepare-data", "--out", str(out)])
    again = json.loads((out / "manifest.json").read_text())
    second = {(d, s): m["sha256"] for d, v in again["datasets"].items() for s, m in v.items()}
    assert first == second

    reports = tmp_path / "reports"
    rc = cli.main(["verify-gold", "--data", str(out), "--reports", str(reports)])
    rep = json.loads((reports / "phase1_gold_report_subprocess.json").read_text())
    assert rc == 0, rep["acceptance"]
    assert rep["acceptance"]["overall"] == "PASS"
    assert rep["datasets"]["humaneval"]["gold_accuracy"] == 1.0
    assert rep["datasets"]["mbpp"]["false_positive_rate"] == 0.0

    lc = manifest["datasets"]["leetcode"]
    assert lc["test"]["count"] == 5 and lc["train"]["count"] + lc["val"]["count"] == 40   # sibling dropped
    assert manifest["notes"]["leetcode_removed_sibling_of_test"] == ["leetcode/add-100-ii"]
    from axiomserve.data import splits
    from axiomserve.data.loaders import leetcode_family
    from axiomserve.types import Problem
    sib = [Problem(uid=f"leetcode/q{i}-{v}", dataset="leetcode", split="train", task="code", prompt="x")
           for i in range(30) for v in ("i", "ii")]
    tr_, va_ = splits.split_train_val(sib, 0.3, 0, group=leetcode_family)
    assert not {leetcode_family(p.uid) for p in tr_} & {leetcode_family(p.uid) for p in va_}
    assert lc["val"]["count"] >= 5                      # the larger LeetCode validation share
    assert rep["datasets"]["leetcode"]["gold_accuracy"] == 1.0
    assert rep["datasets"]["leetcode"]["false_positive_rate"] == 0.0

    loaded = store.load_split(out, "humaneval", "test")
    assert loaded[0].entry_point.startswith("g")
