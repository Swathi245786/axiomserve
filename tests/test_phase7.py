"""Phase 7 tests: the held-out evaluation driver on the fake pipeline (recorded runs stand in for test runs)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from axiomserve import cli  # noqa: E402
from axiomserve.engine.backends import ReplayBackend  # noqa: E402
from axiomserve.engine.bundle import load_bundle  # noqa: E402
from axiomserve.engine.phase7 import (  # noqa: E402
    budget_arm,
    engine_arms,
    held_out_problems,
    oracle_arm,
    run_engine_arm,
    summarize,
)
from tests.test_phase6 import trained  # noqa: E402,F401  (module fixture)


@pytest.fixture(scope="module")
def be(trained):  # noqa: F811
    return ReplayBackend(trained["runs"], None, trained["reenc"], log=lambda *_: None)


def test_reference_arms_and_bounds(trained, be):  # noqa: F811
    probs = held_out_problems(be)
    assert probs and {p["serve_as"] for p in probs} <= set(load_bundle(trained["pol"]).policies)
    one = run_engine_arm(be, engine_arms(load_bundle(trained["pol"]), trained["pol"])["fixed@1"][0], probs, 4)
    # fixed@1 over all rotations = the plain accuracy of the recorded answers
    for p in probs[:20]:
        rows = [be.rows[(p["uid"], j)] for j in be.samples[p["uid"]]]
        assert one[p["uid"]][0] == pytest.approx(np.mean([bool(r["correct"]) for r in rows]))
        assert one[p["uid"]][1] == pytest.approx(np.mean([r["n_tokens"] for r in rows]))
    # a budget larger than every answer changes nothing; a tiny one costs at most B (+ probe)
    big = budget_arm(be, probs, 10_000, 4)
    assert all(big[u] == pytest.approx(one[u]) for u in one)
    small = budget_arm(be, probs, 16, 4)
    assert all(v[1] <= 16 + 8 for v in small.values())
    # the oracle bounds every method's accuracy
    orc = oracle_arm(be, probs)
    assert all(orc[u][0] >= one[u][0] for u in one)


def test_summary_statistics():
    probs = [{"uid": f"u{i}", "dataset": "gsm8k"} for i in range(50)]
    rng = np.random.default_rng(0)
    a = {f"u{i}": [float(rng.random() < 0.6), 300.0] for i in range(50)}
    res = {"fixed@1": a, "best@4": {u: [v[0], 1200.0] for u, v in a.items()},
           "axiom": {u: [v[0], 600.0] for u, v in a.items()}}
    s = summarize(res, probs, n_boot=200)["gsm8k"]["arms"]
    assert s["axiom"]["acc_diff_vs_best"] == 0 and s["axiom"]["acc_diff_vs_best_ci"] == [0, 0]
    assert s["axiom"]["token_saving_vs_best"] == pytest.approx(0.5)
    lo, hi = s["fixed@1"]["accuracy_ci"]
    assert lo < s["fixed@1"]["accuracy"] < hi


def test_eval_test_cli(trained, tmp_path):  # noqa: F811
    rc = cli.main(["eval-test", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--rotations", "2", "--sweep-rotations", "1", "--n-boot", "50", "--out", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "eval_test.json").read_text())
    for ds, d in rep["datasets"].items():
        arms = d["arms"]
        for name in ("fixed@1", "best@4", "axiom", "oracle", "-calibration", "-early-stop", "-branching",
                     "budget@128", "features v1 accept=0.9", "-gain-model accept=0.9"):
            assert name in arms, (ds, name)
        assert arms["oracle"]["accuracy"] >= max(a["accuracy"] for a in arms.values()) - 1e-9
        assert arms["best@4"]["acc_diff_vs_best"] == 0
        assert ds in rep["matched_budget"]
    assert (tmp_path / "eval_test.md").read_text().startswith("### ")
    # cached arms make a re-run instant and identical
    rc = cli.main(["eval-test", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--rotations", "2", "--sweep-rotations", "1", "--n-boot", "50", "--out", str(tmp_path),
                   "--no-plots"])
    assert json.loads((tmp_path / "eval_test.json").read_text())["datasets"] == rep["datasets"]


def test_serve_study_cli(trained, tmp_path):  # noqa: F811
    rc = cli.main(["serve-study", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--timing", str(tmp_path / "missing.json"), "--seeds", "2", "--loads", "1",
                   "--slo-scales", "1,4", "--duration", "60", "--study-kv-tokens", "600", "--out", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "serve_study.json").read_text())
    studies = {a["study"] for a in rep["summary"]}
    assert studies == {"slo x1", "slo x4", "kv 600"}
    for a in rep["summary"]:
        assert a["seeds"] == 2 and a["goodput_mean"] >= 0
        if a["mode"] != "fixed1-edf":
            assert a["vs_edf_pct_mean"] is not None and len(a["vs_edf_pct_ci"]) == 2
            lo, hi = a["vs_edf_pct_ci"]                       # a percent interval around the percent mean
            assert lo - 1e-6 <= a["vs_edf_pct_mean"] <= hi + 1e-6
    kv = [a for a in rep["summary"] if a["study"] == "kv 600"]
    assert {a["mode"] for a in kv} == {"fixed1-edf", "axiom", "axiom-lifo"}
    assert any(a["preemptions_mean"] > 0 for a in kv)   # the tiny cache forces preemptions
    assert (tmp_path / "serve_study.md").read_text().startswith("Capacity")


def test_lifo_mode_uses_vllm_victims():
    from axiomserve.engine.core import SchedulerConfig
    from axiomserve.engine.loadgen import mode_config

    tuned = {"axiom": {"best": {"price_mult": 3.0}}}
    a, b = mode_config("axiom", SchedulerConfig(), tuned), mode_config("axiom-lifo", SchedulerConfig(), tuned)
    assert a.deadline_aware and b.deadline_aware and a.price_mult == b.price_mult == 3.0
    assert a.victim_rule == "auto" and b.victim_rule == "lifo"


def test_matched_budget_never_extrapolates_below_the_cheapest_point():
    from axiomserve.engine.phase7 import matched_budget

    arms = {"axiom": {"tokens": 300.0, "accuracy": 0.6}, "best@4": {"tokens": 800.0, "accuracy": 0.62},
            "t1": {"tokens": 400.0, "accuracy": 0.55}, "t2": {"tokens": 600.0, "accuracy": 0.63}}
    m = matched_budget({"gsm8k": {"arms": arms}}, {"thr": ["t1", "t2"], "dial": ["axiom", "best@4"]})["gsm8k"]
    assert m["curves"]["thr"]["acc_at_axiom_tokens"] is None          # cheapest measured point is 400 > 300
    assert m["curves"]["thr"]["cheapest_tokens"] == 400.0
    assert m["curves"]["dial"]["acc_at_axiom_tokens"] == 0.6
    assert m["curves"]["thr"]["tokens_to_reach_best4"] is not None   # reaching a target never needs extrapolation


def test_serve_retune_cli(trained, tmp_path):  # noqa: F811
    """Knobs are tuned per deadline on calib problems (train runs) and evaluated on the 'test' runs."""
    import axiomserve.engine.phase7 as p7

    small = {"axiom": [{"price_mult": 0.3, "elasticity": 0.0}, {"price_mult": 3.0, "elasticity": 1.0}],
             "fixed1-edf": [{"shed_factor": 1.0}]}
    old, p7.RETUNE_STAGE1 = p7.RETUNE_STAGE1, small
    try:
        rc = cli.main(["serve-retune", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                       "--train-run", *map(str, trained["runs"]), "--problems", "20", "--seeds", "2", "--loads", "1",
                       "--slo-scales", "1,4", "--duration", "60", "--timing", str(tmp_path / "none.json"),
                       "--out", str(tmp_path)])
    finally:
        p7.RETUNE_STAGE1 = old
    assert rc == 0
    rep = json.loads((tmp_path / "retune.json").read_text())
    assert set(rep["knobs"]) == {"slo x1", "slo x4"}
    assert all(set(k) == {"axiom", "fixed1-edf"} for k in rep["knobs"].values())
    assert {(a["study"], a["mode"]) for a in rep["summary"]} == {(s, m) for s in ("slo x1", "slo x4")
                                                                 for m in ("fixed1-edf", "axiom")}
    assert (tmp_path / "retune.md").read_text().startswith("Scheduler knobs re-tuned")
