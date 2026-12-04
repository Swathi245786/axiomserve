"""Exact next-token uncertainty over the FULL vocabulary, as a fused Triton GPU kernel.

For every row of logits z (one row per generated token, V = 151,936 columns for Qwen2.5) we
want:
    lse     = log(sum_j exp(z_j))                 (log normaliser)
    entropy = -sum_j p_j log p_j = lse - sum_j p_j z_j
    max_lp  = max_j z_j - lse                     (log-probability of the top token)
    margin  = z_(1) - z_(2)                       (top-1 minus top-2 log-probability: how decisive)
    topk    = sum of the K=5 largest p_j          (probability mass of the 5 best tokens)

The plain PyTorch way materialises a full float32 copy of the probabilities
(rows x 151,936 x 4 bytes = 600 MB per 1,000 rows) and reads the data several times.

The kernel below reads each logit ONCE and keeps only running totals, using the "online
softmax" trick: keep a running maximum m, and rescale the running sums whenever m grows,
    s = sum exp(z - m)        t = sum exp(z - m) * z
so at the end   lse = m + log(s)   and   sum_j p_j z_j = t / s.
Each Triton "program" handles one row; inside, BLOCK lanes walk across the vocabulary in
chunks and keep per-lane totals that are merged at the end.

For margin and top-K mass each lane also keeps its own 5 largest logits (a tiny sorted
insertion: 5 max/min pairs per chunk). Every global top-5 logit is in its lane's top-5, so at the
end the global top-5 is extracted from BLOCK x 5 candidates, counting ties correctly. Still ONE
read of the logits; no sort, no float32 copy of the vocabulary.

Phase 2 could only approximate entropy from the top-5 log-probabilities that vLLM returns;
this computes it exactly.
"""

from __future__ import annotations

import time

import torch

try:  # Triton exists on Linux + NVIDIA (Colab); not on macOS
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on platform
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _vocab_stats_kernel(x_ptr, stride_row, lse_ptr, ent_ptr, maxlp_ptr, margin_ptr, topk_ptr, V,
                            BLOCK: tl.constexpr):
        row = tl.program_id(0)
        base = x_ptr + row.to(tl.int64) * stride_row
        lanes = tl.arange(0, BLOCK)
        NEG = float("-inf")
        m_i = tl.full([BLOCK], NEG, tl.float32)  # running max per lane
        s_i = tl.zeros([BLOCK], tl.float32)      # sum exp(z - m_i)
        t_i = tl.zeros([BLOCK], tl.float32)      # sum exp(z - m_i) * z
        k1 = tl.full([BLOCK], NEG, tl.float32)   # per-lane top-5 logits, k1 >= k2 >= ... >= k5
        k2 = tl.full([BLOCK], NEG, tl.float32)
        k3 = tl.full([BLOCK], NEG, tl.float32)
        k4 = tl.full([BLOCK], NEG, tl.float32)
        k5 = tl.full([BLOCK], NEG, tl.float32)
        for off in range(0, V, BLOCK):
            cols = off + lanes
            valid = cols < V
            x = tl.load(base + cols, mask=valid, other=NEG).to(tl.float32)
            m_new = tl.maximum(m_i, x)
            m_safe = tl.where(m_new == NEG, 0.0, m_new)   # avoid (-inf) - (-inf) = nan
            alpha = tl.exp(m_i - m_safe)
            e = tl.exp(x - m_safe)
            s_i = s_i * alpha + e
            t_i = t_i * alpha + tl.where(e > 0, e * x, 0.0)  # 0 * (-inf) must count as 0
            m_i = m_new
            # sorted insertion of x into (k1..k5): the larger value stays, the smaller moves down
            v = x
            hi = tl.maximum(k1, v)
            v = tl.minimum(k1, v)
            k1 = hi
            hi = tl.maximum(k2, v)
            v = tl.minimum(k2, v)
            k2 = hi
            hi = tl.maximum(k3, v)
            v = tl.minimum(k3, v)
            k3 = hi
            hi = tl.maximum(k4, v)
            v = tl.minimum(k4, v)
            k4 = hi
            k5 = tl.maximum(k5, v)
        m = tl.max(m_i, axis=0)
        w = tl.exp(m_i - m)                      # lanes that never saw data: exp(-inf) = 0
        s = tl.sum(s_i * w, axis=0)
        t = tl.sum(t_i * w, axis=0)
        lse = m + tl.log(s)
        # global top-5 from the BLOCK x 5 candidates: take distinct values from the top down,
        # each value counted as often as it occurs (ties), until 5 tokens are taken
        prev = float("inf")
        taken = 0.0
        mass = 0.0
        second = NEG
        for _j in tl.static_range(5):
            g = tl.maximum(tl.maximum(tl.max(tl.where(k1 < prev, k1, NEG), axis=0),
                                      tl.max(tl.where(k2 < prev, k2, NEG), axis=0)),
                           tl.maximum(tl.maximum(tl.max(tl.where(k3 < prev, k3, NEG), axis=0),
                                                 tl.max(tl.where(k4 < prev, k4, NEG), axis=0)),
                                      tl.max(tl.where(k5 < prev, k5, NEG), axis=0)))
            cnt = (tl.sum((k1 == g).to(tl.float32), axis=0) + tl.sum((k2 == g).to(tl.float32), axis=0)
                   + tl.sum((k3 == g).to(tl.float32), axis=0) + tl.sum((k4 == g).to(tl.float32), axis=0)
                   + tl.sum((k5 == g).to(tl.float32), axis=0))
            take = tl.minimum(cnt, 5.0 - taken)
            mass += tl.where(take > 0, take * tl.exp(g - lse), 0.0)
            second = tl.where((taken < 2.0) & (taken + take >= 2.0), g, second)
            taken += take
            prev = tl.where(g == NEG, prev, g)
        tl.store(lse_ptr + row, lse)
        tl.store(ent_ptr + row, lse - t / s)
        tl.store(maxlp_ptr + row, m - lse)
        tl.store(margin_ptr + row, m - second)
        tl.store(topk_ptr + row, mass)


TOPK = 5
STATS = ("lse", "entropy", "max_logprob", "margin", "topk_mass")


def vocab_stats_torch(logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reference implementation (and the fallback without Triton)."""
    z = logits.float()
    lse = torch.logsumexp(z, dim=-1)
    lp = z - lse[:, None]
    p = lp.exp()
    ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)   # 0 * log 0 counts as 0
    top = z.topk(min(TOPK, z.shape[-1]), dim=-1).values
    return {"lse": lse, "entropy": ent, "max_logprob": top[:, 0] - lse,
            "margin": top[:, 0] - top[:, 1], "topk_mass": (top - lse[:, None]).exp().sum(-1)}


def vocab_stats_triton(logits: torch.Tensor, block: int = 1024) -> dict[str, torch.Tensor]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    assert logits.ndim == 2 and logits.stride(-1) == 1, "expects a 2-D row-major tensor"
    rows, V = logits.shape
    assert V >= 2, "margin needs at least 2 vocabulary entries"
    out = {k: torch.empty(rows, dtype=torch.float32, device=logits.device) for k in STATS}
    if rows:
        _vocab_stats_kernel[(rows,)](logits, logits.stride(0), out["lse"], out["entropy"], out["max_logprob"],
                                     out["margin"], out["topk_mass"], V, BLOCK=block)
    return out


def vocab_stats(logits: torch.Tensor, backend: str = "auto") -> dict[str, torch.Tensor]:
    use_triton = backend == "triton" or (backend == "auto" and HAS_TRITON and logits.is_cuda)
    return vocab_stats_triton(logits) if use_triton else vocab_stats_torch(logits)


def benchmark(rows: int = 2048, vocab: int = 151936, dtype=torch.float16, repeats: int = 20) -> dict:
    """Time + peak memory of Triton vs PyTorch on random logits (GPU only)."""
    if not torch.cuda.is_available() or not HAS_TRITON:
        return {"skipped": "needs a CUDA GPU with Triton"}
    torch.cuda.empty_cache()
    x = (torch.randn(rows, vocab, device="cuda") * 3).to(dtype)
    res = {"rows": rows, "vocab": vocab, "dtype": str(dtype)}
    for name, fn in (("torch", vocab_stats_torch), ("triton", vocab_stats_triton)):
        fn(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(repeats):
            out = fn(x)
        torch.cuda.synchronize()
        res[f"{name}_ms"] = round((time.perf_counter() - t0) / repeats * 1000, 3)
        res[f"{name}_extra_peak_mb"] = round((torch.cuda.max_memory_allocated() - base) / 2**20, 1)
        res[f"{name}_out"] = out
    ref, tri = res.pop("torch_out"), res.pop("triton_out")
    res["max_abs_err_entropy"] = float((ref["entropy"] - tri["entropy"]).abs().max())
    res["max_abs_err_lse"] = float((ref["lse"] - tri["lse"]).abs().max())
    res["max_abs_err_margin"] = float((ref["margin"] - tri["margin"]).abs().max())
    res["max_abs_err_topk_mass"] = float((ref["topk_mass"] - tri["topk_mass"]).abs().max())
    res["speedup"] = round(res["torch_ms"] / max(res["triton_ms"], 1e-9), 2)
    res["gb_per_s_triton"] = round(x.numel() * x.element_size() / (res["triton_ms"] / 1000) / 1e9, 1)
    return res
