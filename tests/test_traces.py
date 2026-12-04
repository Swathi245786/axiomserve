"""Phase 2 tests: collection -> labeling -> report, using the FakeBackend (no GPU, no internet)."""

import json
import math

import pyarrow.parquet as pq
import pytest

from axiomserve import cli
from axiomserve.traces.backends import FakeBackend, VLLMBackend, stable_seed
from axiomserve.traces.collect import CollectConfig, collect, probe_positions_for, select_problems
from axiomserve.traces.schema import validate_rows
from axiomserve.traces.stats import auroc, majority_correct, pass_at_k, topk_entropy
from tests.test_data_pipeline import _fake_sources

# ------------------------------------------------------------------ statistics


def test_pass_at_k():
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 1) == 1.0
    assert math.isclose(pass_at_k(4, 1, 1), 0.25)
    assert math.isclose(pass_at_k(4, 1, 4), 1.0)
    assert math.isclose(pass_at_k(4, 2, 2), 1 - (2 / 4) * (1 / 3))


def test_auroc():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5          # tie = coin flip
    assert auroc([0.3, 0.4], [True, True]) is None           # only one class
    assert auroc([float("nan"), 0.9, 0.1], [False, True, False]) == 1.0


def test_majority_and_entropy():
    assert majority_correct(["5", "5", "7"], [True, True, False]) is True
    assert majority_correct(["7", "5", "7"], [False, True, False]) is False
    assert majority_correct([None, None], [False, False]) is False
    assert math.isclose(topk_entropy([math.log(0.5), math.log(0.5)]), math.log(2))
    assert topk_entropy([0.0, -50.0]) < 1e-6


def test_probe_positions():
    assert probe_positions_for(100, [32, 64, 128]) == [32, 64, 100]
    assert probe_positions_for(64, [32, 64, 128]) == [32, 64]   # end coincides: listed once


def test_stable_seed_is_stable():
    assert stable_seed(1234, "gsm8k/abc") == stable_seed(1234, "gsm8k/abc")
    assert stable_seed(1234, "gsm8k/abc") != stable_seed(1235, "gsm8k/abc")


# ------------------------------------------------------------- vLLM adapter


class _LP:
    def __init__(self, logprob, rank):
        self.logprob, self.rank = logprob, rank


def test_vllm_signal_extraction_handles_chosen_outside_topk():
    # token 7 was sampled but was only the 9th most likely: vLLM returns top-2 + the chosen one
    lp = [{3: _LP(-0.1, 1), 4: _LP(-2.5, 2)},
          {5: _LP(-0.3, 1), 6: _LP(-1.6, 2), 7: _LP(-4.0, 9)}]
    chosen, ranks, topk = VLLMBackend._signals([3, 7], lp, 2)
    assert chosen == [-0.1, -4.0] and ranks == [1, 9]
    assert topk == [[-0.1, -2.5], [-0.3, -1.6]]


# ----------------------------------------------------------------- end to end


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    data = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(data)]) == 0
    return data


def _cfg(**kw):
    base = dict(selections=[("gsm8k", "train", 12), ("math", "train", 10), ("mbpp", "train", 4)],
                samples_per_problem=4, shard_size=5, probe_positions=[16, 32, 64, 128])
    base.update(kw)
    return CollectConfig(**base)


def test_select_problems_is_a_growing_prefix(prepared):
    from axiomserve.data import store
    probs = store.load_split(prepared, "gsm8k", "train")
    a = [p.uid for p in select_problems(probs, 5, 1)]
    b = [p.uid for p in select_problems(list(reversed(probs)), 10, 1)]
    assert b[:5] == a                      # asking for more only adds problems


def test_collect_label_report(prepared, tmp_path):
    run_dir = tmp_path / "run"
    run = collect(FakeBackend(), prepared, run_dir, _cfg(), log=lambda *_: None)
    t = run["totals"]
    assert t["shards_total"] == 3 + 2 + 1 and t["candidates"] == (12 + 10 + 4) * 4

    rows = []
    for f in sorted((run_dir / "shards").glob("*.parquet")):
        rows += pq.read_table(f).to_pylist()
    assert validate_rows(rows, k=5) == []
    math_row = next(r for r in rows if r["task"] == "math")
    assert math_row["probe_positions"][-1] == math_row["n_tokens"]
    assert all(r["probe_positions"] == [] for r in rows if r["task"] == "code")

    # resume: running again writes nothing new
    again = collect(FakeBackend(), prepared, run_dir, _cfg(), log=lambda *_: None)
    assert again["totals"]["shards_written_now"] == 0

    # asking for more problems adds shards; changing settings is refused
    more = collect(FakeBackend(), prepared, run_dir,
                   _cfg(selections=[("gsm8k", "train", 20), ("math", "train", 10), ("mbpp", "train", 4)]),
                   log=lambda *_: None)
    # gsm8k shard 2 held 2 problems and must now hold 5 (redone) + shard 3 is new
    assert more["totals"]["shards_written_now"] == 2
    gsm_rows = [r for f in (run_dir / "shards").glob("gsm8k_*.parquet") for r in pq.read_table(f).to_pylist()]
    assert len({r["uid"] for r in gsm_rows}) == 20
    with pytest.raises(SystemExit):
        collect(FakeBackend(), prepared, run_dir, _cfg(temperature=1.0), log=lambda *_: None)

    rc = cli.main(["label", "--run", str(run_dir), "--data", str(prepared), "--backend", "subprocess"])
    rep = json.loads((run_dir / "phase2_report.json").read_text())
    assert rc == 0, rep["acceptance"]
    g = rep["datasets"]["gsm8k"]
    assert g["problems"] == 20 and g["samples_per_problem"] == 4
    assert 0.3 < g["pass@1"] < 0.9 and g["pass@4"] >= g["pass@1"]
    assert g["untrained_signal_auroc"]["mean_logprob"] > 0.9   # fake model: correct = confident
    assert g["probe_curve"] and g["forced_end_answer_matches_natural"] > 0.8
    m = rep["datasets"]["mbpp"]
    assert m["status_counts"].get("correct", 0) > 0 and m["status_counts"].get("incorrect", 0) > 0

    labeled = pq.read_table(next((run_dir / "labeled").glob("math_*.parquet"))).to_pylist()
    assert all(len(r["probe_correct"]) == len(r["probe_positions"]) for r in labeled)


def test_compare_manifests(prepared, tmp_path, monkeypatch):
    other = tmp_path / "again"
    assert cli.main(["prepare-data", "--out", str(other)]) == 0
    assert cli.main(["compare-manifests", str(prepared / "manifest.json"), str(other / "manifest.json")]) == 0
