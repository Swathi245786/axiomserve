"""Phase 3 tests: features (no leakage!), dataset splits, model save/load, replay policies, end to end."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from axiomserve import cli  # noqa: E402
from axiomserve.controller import replay as R  # noqa: E402
from axiomserve.controller.features import FEATURE_NAMES, answer_key, candidate_examples  # noqa: E402
from axiomserve.controller.metrics import ece, fit_platt, fit_temperature  # noqa: E402
from axiomserve.traces.backends import FakeBackend  # noqa: E402
from axiomserve.traces.collect import CollectConfig, collect  # noqa: E402
from tests.test_data_pipeline import _fake_sources  # noqa: E402


def _row(n=100, task="math", seed=0, correct=True):
    rng = np.random.default_rng(seed)
    lp = (-np.abs(rng.normal(0, 0.5, n))).tolist()
    topk = [sorted([x] + [x - 1 - i for i in range(4)], reverse=True) for x in lp]
    pos = [c for c in (32, 64) if c < n] + [n]
    return {
        "uid": f"{task}/p{seed}", "dataset": "math" if task == "math" else "mbpp", "split": "train",
        "task": task, "sample_idx": 0, "prompt_n_tokens": 50, "n_tokens": n,
        "chosen_logprobs": lp, "chosen_ranks": [1] * n, "topk_logprobs": topk,
        "probe_positions": pos if task == "math" else [], "probe_texts": ["3}"] * len(pos) if task == "math" else [],
        "probe_mean_logprobs": [-0.1] * len(pos) if task == "math" else [],
        "probe_answers": ["3", "3", "4"][: len(pos)] if task == "math" else [],
        "probe_correct": [False, False, True][: len(pos)] if task == "math" else [],
        "correct": correct, "extracted": "4",
    }


# --------------------------------------------------------------------- features


def test_features_never_look_at_the_future():
    """Changing tokens AFTER checkpoint c must not change the features AT c."""
    a = _row(seed=1)
    b = json.loads(json.dumps(a))
    for t in range(40, 100):          # rewrite everything after token 40
        b["chosen_logprobs"][t] = -9.0
        b["topk_logprobs"][t] = [-9.0] * 5
    b["correct"] = not a["correct"]   # and flip the final label
    fa, fb = candidate_examples(a), candidate_examples(b)
    assert fa[0]["c"] == 32
    assert fa[0]["x"] == fb[0]["x"]           # checkpoint 32 sees nothing of the change
    assert fa[1]["x"] != fb[1]["x"]           # checkpoint 64 does (tokens 40..63 changed)


def test_feature_values_and_labels():
    ex = candidate_examples(_row(n=100))
    assert [e["c"] for e in ex] == [32, 64, 100]
    assert len(ex[0]["x"]) == len(FEATURE_NAMES)
    assert [e["y_stop"] for e in ex] == [False, False, True]   # end uses the natural answer
    assert all(e["y_final"] for e in ex)
    f = dict(zip(FEATURE_NAMES, ex[1]["x"]))
    assert f["probe_same_prev"] == 1.0 and math.isclose(f["probe_run_len"], math.log1p(2))
    assert ex[-1]["remain"] == 0.0 and ex[0]["remain"] == pytest.approx(math.log1p(68))
    code = candidate_examples(_row(n=50, task="code"))
    assert len(code) == 1 and code[0]["c"] == 50 and dict(zip(FEATURE_NAMES, code[0]["x"]))["has_probe"] == 0


def test_answer_keys():
    assert answer_key("\\frac{1}{2}", "u", 0, "math") == answer_key("\\dfrac12", "u", 1, "math")
    assert answer_key("x", "u", 0, "code") != answer_key("x", "u", 1, "code")
    assert answer_key(None, "u", 0, "math").startswith("none:")


# --------------------------------------------------------------------- metrics


def test_calibration_helpers():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.3).astype(float)
    assert ece(np.full(4000, 0.3), y) < 0.02
    logits = (y * 2 - 1) * 6.0                       # wildly over-confident
    assert fit_temperature(logits, (rng.random(4000) < 0.5).astype(float)) > 4
    x = rng.normal(size=4000)
    yy = (rng.random(4000) < 1 / (1 + np.exp(-2 * x))).astype(float)
    a, b = fit_platt(x, yy)
    assert 1.5 < a < 2.5 and abs(b) < 0.3


# --------------------------------------------------------------------- replay


def _ck(c, n, y, p, ans="a", probe=True):
    return R.Ck(c, n, c >= n, probe, ans, y, p, p, -0.1, -0.2)


def test_replay_policies_on_a_toy_problem():
    # candidate 0: wrong answer "b" ; candidates 1,2: right answer "a" (cheap early correct probe)
    cands = [
        [_ck(32, 100, False, 0.2, "b"), _ck(100, 100, False, 0.3, "b")],
        [_ck(32, 80, True, 0.9, "a"), _ck(80, 80, True, 0.95, "a")],
        [_ck(32, 90, False, 0.4, "c"), _ck(90, 90, True, 0.6, "a")],
    ]
    fns = R.policy_fns(3)
    assert fns["fixed@1"](cands) == (False, 100)
    ok, cost = fns["majority@3"](cands)
    assert ok and cost == 270                      # "a" wins 2 votes to 1
    assert fns["oracle"](cands) == (True, 32)
    # learned adaptive, accept 0.9: candidate 0 (p=.3) is not enough, candidate 1 (p=.95) is
    ok, cost = R._sequential(cands, None, lambda k: k.p, 0.9, 3)
    assert ok and cost == (100 + 8) + (80 + 8)
    # with early stopping at p>=0.85, candidate 1 stops at token 32 after one probe
    ok, cost = R._sequential(cands, lambda k: k.p >= 0.85, lambda k: k.p, 0.9, 3)
    assert ok and cost == (100 + 2 * 8) + (32 + 8)


def test_pareto_front():
    pts = [{"accuracy": a, "tokens_per_problem": t} for a, t in [(0.5, 100), (0.6, 200), (0.55, 300), (0.7, 400)]]
    assert [p["tokens_per_problem"] for p in R.pareto(pts)] == [100, 200, 400]


# --------------------------------------------------------------------- end to end


def test_train_controller_end_to_end(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    data = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(data)]) == 0
    run = tmp_path / "run"
    sel = [(d, s, 0) for d in ("gsm8k", "math", "mbpp") for s in ("train", "val")]
    collect(FakeBackend(), data, run, CollectConfig(selections=sel, samples_per_problem=4, shard_size=20,
                                                    probe_positions=[16, 32, 64, 128]), log=lambda *_: None)
    assert cli.main(["label", "--run", str(run), "--data", str(data), "--backend", "subprocess"]) == 0
    out = tmp_path / "ctrl"
    rc = cli.main(["train-controller", "--run", str(run), "--out", str(out)])
    rep = json.loads((out / "phase3_report.json").read_text())
    assert rc == 0, rep["acceptance"]
    assert rep["acceptance"]["splits_disjoint_by_problem"] == "PASS"
    assert set(rep["predictors"]) == {"mlp", "linear"}

    # saved model reloads and predicts identically
    from axiomserve.controller.model import Controller
    from axiomserve.controller.pipeline import load_or_build
    es, _ = load_or_build([run], out, log=lambda *_: None)
    a = Controller.load(out / "mlp").predict(es.X[:50])["p_stop"]
    b = Controller.load(out / "mlp").predict(es.X[:50])["p_stop"]
    assert np.allclose(a, b) and ((a >= 0) & (a <= 1)).all()
    # the fake model's confidence is informative, so the controller must learn it
    assert rep["predictors"]["mlp"]["all"]["stop"]["auroc"] > 0.8


def test_paired_bootstrap():
    probs = {f"u{i}": {"dataset": "math", "cands": [[_ck(50, 50, i % 2 == 0, 0.6, "a")],
                                                    [_ck(80, 80, True, 0.9, "a")]]} for i in range(40)}
    fns = R.policy_fns(2)
    same = R.paired_bootstrap(probs, fns["fixed@1"], fns["fixed@1"], 2)
    assert same["accuracy_diff"] == 0 and same["accuracy_diff_95ci"] == [0.0, 0.0]
    vs = R.paired_bootstrap(probs, fns["fixed@1"], fns["majority@2"], 2)
    lo, hi = vs["token_savings_95ci"]
    assert vs["token_savings"] > 0.4 and lo <= vs["token_savings"] <= hi
    assert R.make_fn("learned-adaptive(stop=None,accept=0.9)", {"stop": None, "accept": 0.9}, 2)(
        probs["u0"]["cands"])[0] is True
