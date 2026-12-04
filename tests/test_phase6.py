"""Phase 6 tests: online features, replay parity (live engine == offline replay), scheduler rules,
the serving benchmark and the HTTP API. Everything runs on CPU with the fake model."""

import json
import math
import random
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from axiomserve import cli  # noqa: E402
from axiomserve.controller.features import candidate_examples  # noqa: E402
from axiomserve.engine.backends import Decoding, ReplayBackend  # noqa: E402
from axiomserve.engine.bundle import DatasetPolicy, load_bundle  # noqa: E402
from axiomserve.engine.core import Engine, SchedulerConfig, run_until_idle  # noqa: E402
from axiomserve.engine.featurizer import BranchFeaturizer  # noqa: E402
from axiomserve.engine.parity import run_parity  # noqa: E402
from axiomserve.engine.policy import Point, RequestPolicy  # noqa: E402
from axiomserve.traces.backends import FakeBackend  # noqa: E402
from axiomserve.traces.collect import CollectConfig, collect  # noqa: E402
from tests.test_data_pipeline import _fake_sources  # noqa: E402
from tests.test_phase4 import _fake_reencode  # noqa: E402

# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Fake math + LeetCode runs with re-encode data, and a Phase 5 policy with every family."""
    tmp = tmp_path_factory.mktemp("p6")
    with pytest.MonkeyPatch.context() as mp:
        _fake_sources(mp)
        data = tmp / "data"
        assert cli.main(["prepare-data", "--out", str(data)]) == 0
        cfg = dict(samples_per_problem=4, shard_size=20, probe_positions=[16, 32, 64, 128])
        main, code = tmp / "main", tmp / "code"
        collect(FakeBackend(), data, main, CollectConfig(
            selections=[(d, s, 0) for d in ("gsm8k", "math") for s in ("train", "val")], **cfg), log=lambda *_: None)
        collect(FakeBackend(), data, code, CollectConfig(
            selections=[("leetcode", "train", 0), ("leetcode", "val", 0)], **cfg), log=lambda *_: None)
        for r in (main, code):
            assert cli.main(["label", "--run", str(r), "--data", str(data), "--backend", "subprocess"]) == 0
            _fake_reencode(r, r / "reencode")
        pol = tmp / "pol"
        cli.main(["train-policy", "--run", str(main), str(code), "--out", str(pol), "--families", "v1,free,seq",
                  "--n-boot", "20"])
    assert (pol / "hidden_probes.npz").exists()   # Phase 5 now saves the probes the engine needs
    return {"tmp": tmp, "runs": [main, code], "reenc": [main / "reencode", code / "reencode"], "pol": pol}


def _variant(trained, route: str, setting: str):
    """Copy of the trained policy with every dataset routed to `route` at `setting`."""
    pol = json.loads((trained["pol"] / "policy.json").read_text())
    for c in pol["datasets"].values():
        c["route"], c["operating_point"]["setting"] = route, setting
        for k in ("lambda", "margin", "stop", "accept"):
            c.pop(k, None)
        c["gain_model"] = c.get("gain_model")
    d = trained["tmp"] / f"var_{route.replace(':', '_')}_{abs(hash(setting))}"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(trained["pol"], d)
    (d / "policy.json").write_text(json.dumps(pol))
    return load_bundle(d), d


# ------------------------------------------------------------------ online features


def _random_row(rng, code):
    n = rng.randint(0, 300)
    pos = [c for c in [16, 32, 64, 128] if c < n] + [n]
    return dict(n_tokens=n, chosen_logprobs=[min(0, rng.gauss(-0.5, 1)) for _ in range(n)],
                topk_logprobs=[sorted([rng.uniform(-6, 0) for _ in range(5)], reverse=True) for _ in range(n)],
                chosen_ranks=[rng.choice([1, 2, 7]) for _ in range(n)], task="code" if code else "math",
                dataset="leetcode" if code else "gsm8k", prompt_n_tokens=rng.randint(10, 400), uid="u", sample_idx=1,
                probe_positions=[] if code else pos, probe_answers=[rng.choice(["1", "2", None]) for _ in pos],
                probe_mean_logprobs=[rng.choice([-0.3, float("nan")]) for _ in pos],
                probe_correct=[False] * len(pos), correct=True, extracted="1")


def test_online_features_equal_offline_features_token_by_token():
    """Features built while the answer is written (chunk by chunk) == the training table."""
    rng = random.Random(0)
    for t in range(60):
        row = _random_row(rng, code=t % 3 == 0)
        off = candidate_examples(row)
        bf = BranchFeaturizer("u", 1, row["task"], row["dataset"], row["prompt_n_tokens"])
        live = []
        for i, c in enumerate(row["probe_positions"] if row["task"] == "math" else [row["n_tokens"]]):
            probe = None
            if row["task"] == "math":
                probe = bf.add_probe(row["probe_answers"][i], row["probe_mean_logprobs"][i])
            # only the first c tokens exist at checkpoint c
            f = bf.checkpoint(c, c >= row["n_tokens"], row["chosen_logprobs"][:c], row["topk_logprobs"][:c],
                              row["chosen_ranks"][:c], probe)
            live.append(list(f.values()))
        assert len(live) == len(off)
        for a, b in zip(live, off):
            assert np.allclose(a, b["x"], equal_nan=True)


def test_decoding_checkpoints():
    d = Decoding([32, 64, 128], {"math": 200, "code": 100})
    assert [d.next_checkpoint(c, "math") for c in (0, 31, 32, 127, 128, 199)] == [32, 32, 64, 128, 200, 200]
    assert d.next_checkpoint(0, "code") == 100                     # code: no early checkpoints
    d.per_dataset["leetcode"] = 1024                               # budgets can differ per dataset
    assert d.next_checkpoint(0, "code", "leetcode") == 1024 and d.budget("mbpp", "code") == 100


def test_decoding_from_runs_reads_each_runs_budget(trained):
    d = Decoding.from_runs(trained["runs"])
    assert d.per_dataset_checkpoints["gsm8k"] == [16, 32, 64, 128]
    assert set(d.per_dataset) == {"gsm8k", "math", "leetcode"}


def test_decoding_differs_per_run(tmp_path):
    """Like the real data: runs/main (math to 2048, 19 checkpoints) + runs/code (LeetCode, 1024)."""
    for name, cfg in (("main", {"probe_positions": [32, 64, 96], "max_tokens_math": 2048, "max_tokens_code": 768,
                                "selections": [["gsm8k", "train", 0], ["mbpp", "train", 0]]}),
                      ("code", {"probe_positions": [32, 64, 128], "max_tokens_math": 1024, "max_tokens_code": 1024,
                                "selections": [["leetcode", "train", 0]]})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps({"config": cfg}))
    d = Decoding.from_runs([tmp_path / "main", tmp_path / "code"])
    assert d.budget("gsm8k", "math") == 2048 and d.budget("mbpp", "code") == 768
    assert d.budget("leetcode", "code") == 1024
    assert d.next_checkpoint(64, "math", "gsm8k") == 96 and d.next_checkpoint(96, "math", "gsm8k") == 2048


# ------------------------------------------------------------------ policy state machine


def test_request_policy_baselines_and_tie_breaking():
    maj = RequestPolicy(DatasetPolicy("gsm8k", "majority", n=3), k_max=4)
    for a in ("x", "y", "x"):
        assert maj.wants_more(0.0)
        maj.add(Point(10, True, a), 10, False, a, a == "y")
    assert not maj.wants_more(0.0) and maj.best_index() == 0 and maj.correct() is False and maj.tokens == 30
    rr = RequestPolicy(DatasetPolicy("leetcode", "rerank", n=2), k_max=4)
    rr.add(Point(5, True, "c1", lp_mean=-0.5), 5, False, "code1", False)
    rr.add(Point(5, True, "c2", lp_mean=-0.1), 5, False, "code2", True)
    assert rr.best_index() == 1 and rr.correct() is True


def test_voc_rules_match_offline_policy():
    spec = DatasetPolicy("math", "voc", "v1", "every", lam=0.01, margin=0.0)
    pol = RequestPolicy(spec, k_max=4)
    assert pol.should_stop(Point(32, False, "a", p=0.5, pf=0.6, rem=68), 0.01)       # 0.1 <= 0.68
    assert not pol.should_stop(Point(32, False, "a", p=0.5, pf=0.6, rem=68), 0.0)
    # cost convention (replay._run): every-mode with a stop rule charges every probe
    assert pol.branch_cost(Point(64, False, "a", probe=True), probes_counted=2, stopped_early=True) == 64 + 16
    free = RequestPolicy(DatasetPolicy("math", "voc", "free", "on_stop", margin=0.0), 4)
    assert free.branch_cost(Point(64, False, "a"), 0, True) == 72
    assert free.branch_cost(Point(90, True, "a"), 0, False) == 90


# ------------------------------------------------------------------ replay parity


@pytest.mark.parametrize("route,setting", [
    ("voc:v1", "lambda=1.00e-04,margin=0.0"),
    ("voc:free", "lambda=1.00e-04,margin=0.05"),
    ("voc:seq", "lambda=1.00e-04,margin=None"),
    ("threshold:v1", "stop=0.7,accept=0.9"),
    ("baseline:majority", "majority@3"),
])
def test_replay_parity(trained, route, setting):
    """Live engine decisions == offline replay decisions; controller outputs equal at every checkpoint."""
    bundle, d = _variant(trained, route, setting)
    rep = run_parity(trained["runs"], trained["reenc"], bundle, d, max_problems=20, rotations=4,
                     parts=("train", "calib", "eval"), log=lambda *_: None)
    assert rep["cases"] > 50
    assert rep["acceptance"] == {"decisions_equal": "PASS", "controller_outputs_equal": "PASS"}, rep["mismatches"][:3]


def test_parity_detects_a_feature_bug(trained, monkeypatch):
    from axiomserve.engine import featurizer

    bundle, d = _variant(trained, "voc:free", "lambda=1.00e-04,margin=0.0")
    orig = featurizer.exact_features
    monkeypatch.setattr(featurizer, "exact_features", lambda e, m, c: [x * 1.05 for x in orig(e, m, c)])
    rep = run_parity(trained["runs"], trained["reenc"], bundle, d, max_problems=20, rotations=1,
                     parts=("train", "calib", "eval"), log=lambda *_: None)
    assert rep["acceptance"]["controller_outputs_equal"] == "FAIL"


# ------------------------------------------------------------------ scheduler


def _engine(trained, bundle, **kw):
    be = ReplayBackend(trained["runs"], None, trained["reenc"], log=lambda *_: None)
    return Engine(be, bundle, SchedulerConfig(**kw)), be


def test_deadlines_shedding_and_price(trained):
    bundle, _ = _variant(trained, "voc:v1", "lambda=1.00e-04,margin=0.0")
    eng, be = _engine(trained, bundle, max_batch=2, deadline_aware=True)
    uids = sorted(u for u in be.samples if u.startswith("gsm8k"))[:6]
    # a request whose deadline has already passed is shed without using the GPU
    eng.avg_answer_tokens["gsm8k"] = 100.0
    dead = eng.submit(uids[0], "gsm8k", "math", [], arrival=0.0, deadline_s=0.0)
    run_until_idle(eng)
    assert dead.status == "shed" and dead.gen_tokens == 0
    # with many queued requests the price of a token goes up
    reqs = [eng.submit(u, "gsm8k", "math", [], deadline_s=1e6) for u in uids for _ in range(3)]
    lam = eng._lam(reqs[-1])
    assert lam > bundle.policy_for("gsm8k").lam * 5
    run_until_idle(eng)
    assert all(r.status == "done" and r.answer is not None for r in reqs)
    # a tight deadline forces early answers instead of missing it
    eng2, _ = _engine(trained, bundle, max_batch=8, deadline_aware=True)
    eng2.sec_per_step = 1.0
    tight = [eng2.submit(u, "gsm8k", "math", [], deadline_s=40.0) for u in uids]
    run_until_idle(eng2)
    assert sum(r.forced_stops for r in tight) > 0


def test_busy_gpu_switches_requests_to_fixed1(trained):
    bundle, _ = _variant(trained, "voc:v1", "lambda=1.00e-04,margin=0.0")
    eng, be = _engine(trained, bundle, max_batch=2, deadline_aware=True, switch_pressure=0.5)
    uids = sorted(u for u in be.samples if u.startswith("gsm8k"))
    reqs = [eng.submit(u, "gsm8k", "math", [], deadline_s=1e6) for u in uids for _ in range(3)]
    run_until_idle(eng)
    sw = [r for r in reqs if r.switched]
    assert sw and all(len(r.policy.picks) == 1 and r.probes == 0 for r in sw)
    assert any(not r.switched for r in reqs)   # the last requests found the queue short again


def test_no_deadline_scheduler_is_the_static_policy(trained):
    """With infinite deadlines and no queue, the deadline-aware engine makes the same choices."""
    bundle, _ = _variant(trained, "voc:v1", "lambda=1.00e-04,margin=0.0")
    out = []
    for aware in (False, True):
        eng, be = _engine(trained, bundle, max_batch=64, deadline_aware=aware)
        rs = [eng.submit(u, "gsm8k", "math", []) for u in sorted(be.samples) if u.startswith("gsm8k")]
        run_until_idle(eng)
        out.append([(r.correct, r.tokens) for r in rs])
    assert out[0] == out[1]


def test_kv_preemption_keeps_answers_and_respects_the_cache(trained):
    """A tight KV cache forces preemptions; answers and costs stay identical (only time is lost),
    the cache limit holds after every step, and resumed answers pay a recompute prefill."""
    bundle, _ = _variant(trained, "voc:v1", "lambda=1.00e-04,margin=0.0")
    runs = []
    for kv in (float("inf"), None):
        eng, be = _engine(trained, bundle, max_batch=8, deadline_aware=False)
        uids = sorted(u for u in be.samples if u.startswith(("gsm8k", "math")))
        if kv is None:
            kv = 2 * (max(be.prompt_len(u) for u in uids) + 160)
        eng.cfg.kv_tokens = kv
        rs = [eng.submit(u, u.split("/")[0], "math", []) for u in uids]
        worst = [-1e9]
        fit = eng._fit_kv

        def checked_fit(eng=eng, fit=fit, kv=kv, worst=worst):   # the limit must hold when the GPU decodes
            fit()
            if len(eng.active) > 1:
                worst[0] = max(worst[0], eng.kv_used() - kv)
        eng._fit_kv = checked_fit
        run_until_idle(eng)
        worst = worst[0]
        runs.append(([(r.status, r.correct, r.tokens, r.answer) for r in rs], eng, rs, worst))
    (free, e0, _, _), (tight, e1, rs1, worst) = runs
    assert e0.preemptions == 0 and e1.preemptions > 0 and e1.recompute_tokens > 0
    assert free == tight                       # same answers, same token costs
    assert worst <= 0                          # never over the cache when a decode call is made
    assert e1.clock.now() > e0.clock.now()     # recompute prefill + smaller batches cost time
    assert sum(r.preempted for r in rs1) == e1.preemptions


def test_kv_victim_rules(trained):
    """FIFO preempts the most recently admitted answer (vLLM); AxiomServe preempts the latest deadline."""
    bundle, _ = _variant(trained, "voc:v1", "lambda=1.00e-04,margin=0.0")
    for aware, expect in ((False, "late_admit"), (True, "late_deadline")):
        eng, be = _engine(trained, bundle, max_batch=8, deadline_aware=aware)
        uids = sorted(u for u in be.samples if u.startswith("gsm8k"))[:2]
        a = eng.submit(uids[0], "gsm8k", "math", [], deadline_s=1e6)   # admitted first, latest deadline
        b = eng.submit(uids[1], "gsm8k", "math", [], deadline_s=1e5)   # admitted second
        eng._admit()
        eng.cfg.kv_tokens = eng.kv_used() - 1                          # room for exactly one answer
        eng._fit_kv()
        assert [x.req for x in eng.paused] == ([b] if expect == "late_admit" else [a])
        eng.cfg.kv_tokens = float("inf")
        run_until_idle(eng)
        assert a.status == b.status == "done"


# ------------------------------------------------------------------ benchmark + HTTP


def test_serve_bench_cli(trained, tmp_path):
    rc = cli.main(["serve-bench", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--loads", "0.5,1.5", "--duration", "120", "--max-batch", "4", "--slo-math", "20",
                   "--slo-code", "15", "--no-tune", "--out", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "serve_bench.json").read_text())
    assert set(rep["loads"]["0.5"]) == {"fixed1", "fixed1-edf", "bestk", "axiom-static", "axiom"}
    for res in rep["loads"].values():
        for r in res.values():
            assert r["requests"] > 0 and r["on_time_correct"] <= r["answered"] <= r["requests"]
            assert not math.isnan(r["goodput_per_gpu_hour"])
    assert (tmp_path / "serve_bench.md").read_text().startswith("| load |")


def test_scheduler_tuning_uses_calib_problems_only(trained, monkeypatch):
    from axiomserve.engine import loadgen
    from axiomserve.engine.commands import eval_problems_from_traces

    monkeypatch.setattr(loadgen, "TUNE_STAGE1", {"axiom": [{"price_mult": 1.0}, {"price_mult": 10.0}],
                                                 "fixed1-edf": [{"shed_factor": 1.0}]})
    monkeypatch.setattr(loadgen, "TUNE_STAGE2", {"axiom": [{"shed_factor": 2.0}]})
    calib = eval_problems_from_traces(trained["runs"], trained["pol"], 50, 0, part="calib")
    ev = eval_problems_from_traces(trained["runs"], trained["pol"], 50, 0)
    assert calib and not ({p["uid"] for p in calib} & {p["uid"] for p in ev})
    be = ReplayBackend(trained["runs"], {p["uid"] for p in calib}, trained["reenc"], log=lambda *_: None)
    out = loadgen.tune_scheduler(be, load_bundle(trained["pol"]), calib, 2.0, {"math": 20, "code": 15},
                                 SchedulerConfig(max_batch=4), loads=(1.0,), duration=60, log=lambda *_: None)
    assert out["axiom"]["best"]["price_mult"] in (1.0, 10.0) and len(out["axiom"]["grid"]) == 3


def test_serve_parity_cli(trained, tmp_path):
    rc = cli.main(["serve-parity", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--problems", "10", "--out", str(tmp_path)])
    rep = json.loads((tmp_path / "serve_parity.json").read_text())
    assert rc == 0, rep["acceptance"]


def test_http_api(trained):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from axiomserve.engine.commands import eval_problems_from_traces
    from axiomserve.engine.server import EngineThread, build_app

    bundle = load_bundle(trained["pol"])
    probs = {p["uid"]: p for p in eval_problems_from_traces(trained["runs"], trained["pol"], 5, 0)}
    be = ReplayBackend(trained["runs"], set(probs), trained["reenc"], log=lambda *_: None)
    et = EngineThread(be, bundle, SchedulerConfig(max_batch=4), probs).start()
    try:
        with TestClient(build_app(et)) as client:
            assert client.get("/health").json()["ok"]
            uid = next(iter(probs))
            r = client.post("/v1/solve", json={"uid": uid, "dataset": probs[uid]["dataset"], "deadline_s": 1e4}).json()
            assert r["status"] == "done" and r["answers_used"] >= 1 and r["decisions"]
            assert client.post("/v1/solve", json={"question": "1+1?", "dataset": "gsm8k"}).status_code == 400
            m = client.get("/metrics").text
            assert "axiom_requests_total 1" in m and "axiom_answered_total 1" in m
            assert "axiom_kv_tokens_used" in m and "axiom_preemptions_total 0" in m
            assert 'axiom_request_latency_seconds_bucket{le="+Inf"} 1' in m
            assert "axiom_request_latency_seconds_count 1" in m
            assert "axiom_answers_drawn_total" in m and "axiom_graded_total 1" in m
            assert client.get("/ready").status_code == 200
            ex = client.get("/v1/examples").json()
            assert ex["total"] == len(probs) and {e["uid"] for e in ex["examples"]} == set(probs)
            assert all(e["dataset"] == "gsm8k" for e in client.get("/v1/examples?dataset=gsm8k").json()["examples"])
    finally:
        et.stop()


def test_grpc_api_matches_http(trained):
    """gRPC Solve gives the same answer as HTTP; SolveMany streams many requests; errors map to codes."""
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from axiomserve.engine.commands import eval_problems_from_traces
    from axiomserve.engine.grpc_server import GrpcServerThread, client, pb
    from axiomserve.engine.server import EngineThread, build_app

    bundle = load_bundle(trained["pol"])
    probs = {p["uid"]: p for p in eval_problems_from_traces(trained["runs"], trained["pol"], 5, 0)}
    be = ReplayBackend(trained["runs"], set(probs), trained["reenc"], log=lambda *_: None)
    et = EngineThread(be, bundle, SchedulerConfig(max_batch=4), probs).start()
    gs = GrpcServerThread(et, port=0).start()           # port 0: any free port
    try:
        stub = client(f"127.0.0.1:{gs.port}")
        h = stub.Health(pb.HealthRequest())
        assert h.ok and h.backend == "replay" and set(h.policies) == set(bundle.policies)
        uids = list(probs)
        g = stub.Solve(pb.SolveRequest(uid=uids[0], dataset=probs[uids[0]]["dataset"], deadline_s=1e4, tag="a"))
        with TestClient(build_app(et)) as http:
            r = http.post("/v1/solve", json={"uid": uids[0], "dataset": probs[uids[0]]["dataset"],
                                             "deadline_s": 1e4}).json()
        assert g.tag == "a" and g.status == r["status"] == "done"
        assert (g.answer if g.HasField("answer") else None) == (None if r["answer"] is None else str(r["answer"]))
        assert g.answers_used == r["answers_used"] and list(g.decisions) == r["decisions"]
        assert g.HasField("correct_if_known") and g.correct_if_known == r["correct_if_known"]
        # streaming: every request comes back exactly once, matched by tag
        reqs = [pb.SolveRequest(uid=u, dataset=probs[u]["dataset"], tag=f"t{i}") for i, u in enumerate(uids)]
        tags = sorted(x.tag for x in stub.SolveMany(iter(reqs)))
        assert tags == sorted(f"t{i}" for i in range(len(uids)))
        # bad requests map to gRPC status codes
        with pytest.raises(grpc.RpcError) as e:
            stub.Solve(pb.SolveRequest(uid="nope", dataset="gsm8k"))
        assert e.value.code() == grpc.StatusCode.NOT_FOUND
        with pytest.raises(grpc.RpcError) as e:
            stub.Solve(pb.SolveRequest(question="1+1?", dataset="gsm8k"))   # replay backend: no encoder
        assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        gs.stop()
        et.stop()


def test_bundle_modes(trained):
    b = load_bundle(trained["pol"])
    assert {p.kind for p in b.with_mode("fixed1").policies.values()} == {"fixed"}
    best = b.with_mode("bestk").policies
    assert best["leetcode"].kind == "rerank" and best["gsm8k"].kind == "majority" and best["gsm8k"].n == b.k_max
    assert b.with_mode("axiom") is b and b.with_mode("axiom-static") is b


# ------------------------------------------------------------------ vLLM code path (mocked, no GPU)


def test_vllm_backend_fused_call_with_mock(monkeypatch):
    """The real-GPU backend's request building and output parsing, against a fake `vllm` module."""
    import sys
    import types
    from dataclasses import dataclass as dc

    from axiomserve.engine import backends as B
    from axiomserve.engine.backends import Step

    @dc
    class LP:
        logprob: float
        rank: int

    class SP:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class LLM:
        def __init__(self):
            self.seen = []

        def generate(self, prompts, params, use_tqdm=False):
            self.seen.append((prompts, params))
            outs = []
            for _p, sp in zip(prompts, params):
                n = sp.max_tokens if sp.temperature > 0 else 3
                ids = [7] * n
                lps = [{7: LP(-0.1, 1), 8: LP(-2.5, 2)} for _ in ids]
                text = "42}." if sp.temperature == 0 else "x" * n
                outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(
                    token_ids=ids, logprobs=lps, text=text, finish_reason="length")]))
            return outs

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SP
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)

    from axiomserve.traces.backends import VLLMBackend as TV

    be = B.VLLMBackend.__new__(B.VLLMBackend)
    be.v = TV.__new__(TV)
    be.v.llm = LLM()
    be.suffix, be.decoding, be.calls, be.enc = [99], Decoding(), [], None
    s1, s2 = Step("u", 0, "math", [1, 2], [5] * 32, seed=3), Step("u", 1, "math", [1, 2], [], seed=3)
    dec, pro, dt = be.run([s1, s2], [32, 16], [s1], [32])
    prompts, params = be.v.llm.seen[0]
    assert prompts[0]["prompt_token_ids"] == [1, 2] + [5] * 32           # continue from the written tokens
    assert prompts[2]["prompt_token_ids"] == [1, 2] + [5] * 32 + [99]    # probe = prefix + forced-answer suffix
    assert params[0].seed != params[1].seed and params[2].temperature == 0.0
    assert [len(d.token_ids) for d in dec] == [32, 16] and not dec[0].eos
    assert dec[0].topk[0] == [-0.1, -2.5] and dec[0].ranks[0] == 1
    assert pro[0][0] == "\\boxed{42}." and pro[0][1] == pytest.approx(-0.1)
    assert be.calls[-1]["batch"] == 3


def test_live_serve_bench_path_with_stand_in_gpu(trained, tmp_path, monkeypatch):
    """`serve-bench --backend vllm` end to end (wall clock, verifier, resume), with the fake model in place of vLLM."""
    from axiomserve.data.store import load_split
    from axiomserve.engine import backends as B
    from axiomserve.traces.backends import stable_seed

    data = trained["tmp"] / "data"

    class StandIn:
        name = "vllm"

        def __init__(self, model, observer_layers=None, decoding=None, **kw):
            self.fake = FakeBackend()
            for ds in ("gsm8k", "math", "leetcode"):
                for sp in ("train", "val"):
                    self.fake.register_problems(load_split(data, ds, sp))
            self.decoding, self.calls, self.cache = decoding or Decoding(), [], {}
            self.layers = observer_layers

        def encode_chat(self, prompt):
            return self.fake.encode_chat(prompt)

        def _full(self, s):
            k = (tuple(s.prompt_ids), s.sample, s.seed)
            if k not in self.cache:
                self.cache[k] = self.fake.sample([s.prompt_ids], 1, 1024, 0.7, 0.95, 5,
                                                 [stable_seed(s.seed, s.uid, s.sample)])[0][0]
            return self.cache[k]

        def run(self, steps, max_new, probe_steps, probe_cs):
            outs = []
            for s, m in zip(steps, max_new):
                f, a = self._full(s), len(s.gen_ids)
                b = min(a + m, len(f.token_ids))
                outs.append(B.StepOut(f.token_ids[a:b], f.chosen_logprobs[a:b], f.chosen_ranks[a:b],
                                      f.topk_logprobs[a:b], eos=b >= len(f.token_ids)))
            pro = [("\\boxed{" + o.text, -0.1) for o in self.fake.greedy(
                [s.prompt_ids + s.gen_ids[:c] for s, c in zip(probe_steps, probe_cs)], 24)]
            self.calls.append({"kind": "decode", "batch": len(steps) + len(probe_steps), "steps": 32, "seconds": 0.01})
            return outs, pro, 0.01

        def observe(self, steps, cs):
            rng = np.random.default_rng(0)
            return [(rng.random(c), -rng.random(c), rng.normal(size=(len(self.layers), 16)).astype(np.float16))
                    for c in cs], 0.0

        def text(self, s):
            return self.fake.decode(s.gen_ids)

        def label(self, s, c, finished):
            return None

    monkeypatch.setattr(B, "VLLMBackend", StandIn)
    args = ["serve-bench", "--backend", "vllm", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
            "--data", str(data), "--datasets", "gsm8k,leetcode", "--problems", "5", "--loads", "1",
            "--duration", "1.5", "--capacity", "6", "--modes", "fixed1,axiom", "--out", str(tmp_path)]
    assert cli.main(args) == 0
    rep = json.loads((tmp_path / "serve_bench.json").read_text())
    r = rep["loads"]["1.0"]["axiom"]
    assert r["requests"] > 0 and r["answered"] > 0
    rows = [json.loads(x) for x in (tmp_path / "serve_bench_requests.jsonl").read_text().splitlines()]
    assert all(x["correct"] is not None for x in rows if x["status"] == "done")   # every answer was verified
    assert (tmp_path / "timing.json").exists() and (tmp_path / "runs" / "load1_axiom.json").exists()
    assert cli.main(args) == 0   # resume: finished runs are loaded, not re-run
