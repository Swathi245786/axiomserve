"""Phase 4 tests: Triton kernel, re-encode helpers, hidden-state pipeline end to end."""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from axiomserve import cli  # noqa: E402
from axiomserve.traces.backends import FakeBackend  # noqa: E402
from axiomserve.traces.collect import CollectConfig, collect  # noqa: E402
from axiomserve.traces.reencode import checkpoints_for, make_batches, resolve_layers  # noqa: E402
from tests.test_data_pipeline import _fake_sources  # noqa: E402

# ------------------------------------------------------------------ the GPU kernel


def test_torch_reference_entropy():
    from axiomserve.gpu.entropy_kernel import vocab_stats_torch

    x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [10.0, -1e4, -1e4, float("-inf")]])
    out = vocab_stats_torch(x)
    assert torch.allclose(out["entropy"][0], torch.log(torch.tensor(4.0)))
    assert abs(float(out["entropy"][1])) < 1e-4 and abs(float(out["max_logprob"][1])) < 1e-4
    assert float(out["margin"][0]) == 0.0 and abs(float(out["topk_mass"][0]) - 1.0) < 1e-6   # 4 tokens: all mass
    assert float(out["margin"][1]) > 1e3


def test_triton_kernel_matches_reference_in_interpreter_mode():
    """Runs the real Triton kernel on the CPU through Triton's interpreter."""
    pytest.importorskip("triton")
    code = textwrap.dedent("""
        import torch
        from axiomserve.gpu.entropy_kernel import vocab_stats_torch, vocab_stats_triton
        torch.manual_seed(0)
        worst = 0.0
        for rows, V, block, dt in [(4, 1000, 256, torch.float32), (3, 777, 128, torch.float16),
                                   (2, 151936, 1024, torch.float16)]:
            x = (torch.randn(rows, V) * 4).to(dt)
            x[0, :] = -1e4; x[0, 3] = 10.0          # near-certain row
            x[1, : V // 2] = float("-inf")           # masked tokens inside the vocabulary
            ref, tri = vocab_stats_torch(x), vocab_stats_triton(x, block=block)
            worst = max(worst, max(float((ref[k] - tri[k]).abs().max()) for k in ref))
        # ties for margin / top-5 mass: equal logits inside one lane, across lanes, only 2 finite tokens
        x = torch.randint(-3, 3, (4, 300)).float()
        x[0, :] = 0.0
        x[1, :] = -5.0; x[1, 7] = 2.0; x[1, 7 + 64] = 2.0
        x[2, :] = float("-inf"); x[2, 10] = 1.0; x[2, 11] = 0.0
        ref, tri = vocab_stats_torch(x), vocab_stats_triton(x, block=64)
        assert set(ref) == {"lse", "entropy", "max_logprob", "margin", "topk_mass"}
        worst = max(worst, max(float((ref[k] - tri[k]).abs().max()) for k in ref))
        print(worst)
    """)
    env = dict(os.environ, TRITON_INTERPRET="1")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(out.stdout.strip().splitlines()[-1]) < 1e-4


# ------------------------------------------------------------------ re-encode helpers


def test_reencode_helpers():
    assert resolve_layers("mid,last", 28) == [14, 28]
    assert resolve_layers("3, 7", 28) == [3, 7]
    with pytest.raises(SystemExit):
        resolve_layers("40", 28)
    batches = make_batches([5, 100, 6, 90, 7], max_tokens=200)
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4]
    for b in batches:
        assert len(b) * max([5, 100, 6, 90, 7][i] for i in b) <= 200 or len(b) == 1
    assert checkpoints_for({"task": "math", "probe_positions": [32, 64, 80], "n_tokens": 80}) == [32, 64, 80]
    assert checkpoints_for({"task": "code", "probe_positions": [], "n_tokens": 55}) == [55]


# ------------------------------------------------------------------ end to end


def _fake_reencode(run_dir, out_dir, d=16, seed=0):
    """Write re-encode files whose hidden states contain a planted correctness signal."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True)
    for f in sorted((run_dir / "labeled").glob("*.parquet")):
        rows = pq.read_table(f).to_pylist()
        hid, pos, cko, tko, ent, mlp = [], [], [0], [0], [], []
        for r in rows:
            cks = checkpoints_for(r)
            for i, c in enumerate(cks):
                y = r["correct"] if c >= r["n_tokens"] else r["probe_correct"][i]
                h = rng.normal(size=(2, d))
                h[1, :4] += 3.0 * y      # the last layer "knows" the answer is right
                hid.append(h)
                pos.append(c)
            cko.append(cko[-1] + len(cks))
            n = r["n_tokens"]
            ent += list(rng.random(n))
            mlp += list(-rng.random(n))
            tko.append(tko[-1] + n)
        np.savez(out_dir / f"{f.stem}.npz", uid=np.asarray([r["uid"] for r in rows]),
                 sample_idx=np.asarray([r["sample_idx"] for r in rows], np.int32),
                 ck_offsets=np.asarray(cko), positions=np.asarray(pos, np.int32),
                 hidden=np.asarray(hid, np.float16), tok_offsets=np.asarray(tko),
                 ent=np.asarray(ent, np.float32), maxlp=np.asarray(mlp, np.float32),
                 lp_tf=np.zeros(tko[-1], np.float32), lp_vllm=np.zeros(tko[-1], np.float32))
    (out_dir / "reencode.json").write_text(json.dumps({"encoder": {"layers": [1, 2]},
                                                       "acceptance": {"all_shards_done": True}}))


def test_phase4_end_to_end(tmp_path, monkeypatch):
    _fake_sources(monkeypatch)
    data = tmp_path / "data"
    assert cli.main(["prepare-data", "--out", str(data)]) == 0
    run = tmp_path / "run"
    sel = [(d, s, 0) for d in ("gsm8k", "math", "mbpp") for s in ("train", "val")]
    collect(FakeBackend(), data, run, CollectConfig(selections=sel, samples_per_problem=4, shard_size=20,
                                                    probe_positions=[16, 32, 64, 128]), log=lambda *_: None)
    assert cli.main(["label", "--run", str(run), "--data", str(data), "--backend", "subprocess"]) == 0
    _fake_reencode(run, run / "reencode")
    out = tmp_path / "v2"
    rc = cli.main(["train-controller-v2", "--run", str(run), "--out", str(out)])
    rep = json.loads((out / "phase4_report.json").read_text())
    assert rc == 0, rep["acceptance"]
    assert rep["alignment"]["examples_aligned"] == rep["alignment"]["examples_total"]
    assert rep["acceptance"]["all_examples_aligned_with_reencode"] == "PASS"
    # the planted signal lives in the last layer: its probe must find it, the middle one must not
    q = rep["prediction_quality_eval"]["gsm8k"]
    last, mid = q["probe_L2"]["stop_all_checkpoints"]["auroc"], q["probe_L1"]["stop_all_checkpoints"]["auroc"]
    assert last > 0.8 and last - mid > 0.15
    assert set(rep["training"]) == {"v1", "v2", "free", "seq"}
    assert "hprobe_L2_stop" in rep["features"]["free"] and "probe_lp" not in rep["features"]["free"]
    assert (out / "seq_controller.pt").exists() and (out / "free" / "model.pt").exists()
