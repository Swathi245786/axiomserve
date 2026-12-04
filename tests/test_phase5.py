"""Phase 5 tests: budget-matched curve math, value-of-compute policy rules, end to end."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from axiomserve import cli  # noqa: E402
from axiomserve.controller import replay as R  # noqa: E402
from axiomserve.controller.budget import acc_at, area, bootstrap_compare, tokens_at, upper_hull  # noqa: E402
from axiomserve.controller.policy import STATE_FEATURES, GainModel, configs, run_policy, stop_rule  # noqa: E402
from axiomserve.traces.backends import FakeBackend  # noqa: E402
from axiomserve.traces.collect import CollectConfig, collect  # noqa: E402
from tests.test_data_pipeline import _fake_sources  # noqa: E402
from tests.test_phase4 import _fake_reencode  # noqa: E402

# ------------------------------------------------------------------ curve math


def test_upper_hull_drops_dominated_and_concave_violations():
    # (cost, acc): (200, .50) lies under the chord (100,.6)-(300,.8) -> dropped; (400,.7) is dominated
    h = upper_hull(np.array([100, 200, 300, 400]), np.array([0.6, 0.5, 0.8, 0.7]))
    assert h.tolist() == [[0.0, 0.0], [100.0, 0.6], [300.0, 0.8]]
    assert acc_at(h, 200) == pytest.approx(0.7)       # mixing the two neighbours
    assert acc_at(h, 1000) == pytest.approx(0.8)      # spending more never hurts
    assert tokens_at(h, 0.7) == pytest.approx(200)
    assert math.isnan(tokens_at(h, 0.9))              # never reached
    assert area(h, 300) == pytest.approx((0.5 * 100 * 0.6 + 200 * 0.7) / 300, rel=2e-2)


def test_bootstrap_compare_identical_families_have_zero_difference():
    rng = np.random.default_rng(0)
    A = (rng.random((3, 50)) < 0.6).astype(float)
    C = rng.integers(100, 500, (3, 50)).astype(float)
    out = bootstrap_compare({"a": (A, C), "b": (A.copy(), C.copy())}, {"b1": 300.0}, {"t": 0.5}, 400.0,
                            ref="a", n_boot=100)
    assert out["b"]["acc_at_diff_vs_ref_ci"]["b1"] == [0.0, 0.0]
    assert out["b"]["area_diff_vs_ref_ci"] == [0.0, 0.0]


# ------------------------------------------------------------------ policy rules


def _ck(c, n, y, p, pf, rem, ans="a"):
    return R.Ck(c, n, c >= n, True, ans, y, p, p, -0.1, -0.2, pf, rem)


def test_stop_rule():
    k = _ck(32, 100, False, 0.5, 0.6, 68)
    assert stop_rule(0.0, None) is None                       # margin None = never stop early
    assert stop_rule(0.0, 0.0)(k) is False                    # gain 0.1 > 0 * 68
    assert stop_rule(0.01, 0.0)(k) is True                    # gain 0.1 <= 0.01 * 68
    assert stop_rule(0.01, 0.6)(k) is False                   # 0.1 + 0.6 > 0.68


def test_run_policy_lambda_zero_draws_everything_and_large_lambda_draws_one():
    cands = [[_ck(50, 50, i == 2, 0.3 + 0.2 * (i == 2), 0.4, 0, ans=f"a{i}")] for i in range(4)]
    gain = GainModel().fit(np.random.default_rng(0).random((64, len(STATE_FEATURES))).astype(np.float32),
                           np.full(64, -1.0, np.float32), epochs=3)   # always predicts a loss
    ok, cost = run_policy(cands, 0.0, None, 4, "every", "math", gain)
    assert cost == 4 * (50 + 8)                                # lambda=0: compute is free -> all 4
    ok, cost = run_policy(cands, 1.0, None, 4, "every", "math", gain)
    assert cost == 50 + 8                                      # expensive + no predicted gain -> 1
    rec = []
    run_policy(cands, 1.0, None, 4, "every", "math", None, record=rec)
    assert len(rec) == 3 and {d for _, d in rec} <= {-1.0, 0.0, 1.0}   # 3 draw decisions, labelled


def test_policy_grid():
    assert len(configs(True)) == 3 * len(configs(False))


# ------------------------------------------------------------------ end to end


def test_train_policy_end_to_end(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    data = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(data)]) == 0
    run = tmp_path / "run"
    sel = [(d, s, 0) for d in ("gsm8k", "math", "mbpp") for s in ("train", "val")]
    collect(FakeBackend(), data, run, CollectConfig(selections=sel, samples_per_problem=4, shard_size=20,
                                                    probe_positions=[16, 32, 64, 128]), log=lambda *_: None)
    assert cli.main(["label", "--run", str(run), "--data", str(data), "--backend", "subprocess"]) == 0
    _fake_reencode(run, run / "reencode")
    out = tmp_path / "pol"
    rc = cli.main(["train-policy", "--run", str(run), "--out", str(out), "--families", "v1,free", "--n-boot", "50"])
    rep = json.loads((out / "phase5_report.json").read_text())
    assert rc == 0, rep["acceptance"]
    for d in rep["datasets"].values():
        assert set(d["families"]) >= {"baseline", "threshold:v1", "voc:v1", "voc:free", "routed"}
        assert d["operating_point"]["chosen_on_train"]["setting"]
        for f in d["families"].values():
            h = np.asarray(f["hull"])
            assert (np.diff(h[:, 0]) > 0).all() and (np.diff(h[:, 1]) > 0).all()   # a proper frontier
    pol = json.loads((out / "policy.json").read_text())
    assert set(pol["datasets"]) == set(rep["datasets"])
    assert (out / "v1" / "model.pt").exists() and (out / "free" / "model.pt").exists()


def test_two_runs_math_plus_leetcode_with_two_reencode_folders(tmp_path, monkeypatch):
    """The Phase-5b setup: the original run + a separate LeetCode run, each with its own re-encode."""
    _fake_sources(monkeypatch)
    data = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(data)]) == 0
    cfg = dict(samples_per_problem=4, shard_size=20, probe_positions=[16, 32, 64, 128])
    main, code = tmp_path / "main", tmp_path / "code"
    collect(FakeBackend(), data, main, CollectConfig(selections=[("gsm8k", "train", 0), ("gsm8k", "val", 0)], **cfg),
            log=lambda *_: None)
    collect(FakeBackend(), data, code,
            CollectConfig(selections=[("leetcode", "train", 0), ("leetcode", "val", 0)], **cfg), log=lambda *_: None)
    for r in (main, code):
        assert cli.main(["label", "--run", str(r), "--data", str(data), "--backend", "subprocess"]) == 0
        _fake_reencode(r, r / "reencode")
    out = tmp_path / "pol"
    rc = cli.main(["train-policy", "--run", str(main), str(code), "--out", str(out),
                   "--families", "v1,free", "--n-boot", "30"])
    rep = json.loads((out / "phase5_report.json").read_text())
    assert set(rep["datasets"]) == {"gsm8k", "leetcode"}
    assert rep["alignment"]["examples_aligned"] == rep["alignment"]["examples_total"]   # both folders used
    lc = rep["datasets"]["leetcode"]
    assert lc["eval_problems"] > 0 and any("rerank" in b for b in lc["budgets"])   # code -> rerank baseline
    assert rc == 0, rep["acceptance"]
