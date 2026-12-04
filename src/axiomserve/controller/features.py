"""Turn a trace into the numbers the controller reads ("features").

THE KEY RULE: a feature at checkpoint c may only use what the serving system would know
after c generated tokens. Nothing from the future, nothing from the verifier. Breaking this
rule ("label leakage") would make offline results look great and real serving fail.

For every candidate we create one example per checkpoint:
  math: every probe position (32, 64, ...) and the natural end of the answer
  code: only the end (a half-written program cannot be "forced" to an answer)

Each example carries three LABELS (what the model learns to predict):
  y_stop   - if we stop HERE and return the current answer, is it correct?
  y_final  - if we let this candidate run to its natural end, will it be correct?
  remain   - how many more tokens until it finishes (log scale)  -> the cost of continuing
"""

from __future__ import annotations

import math

import numpy as np

from ..verify.math_equiv import normalize

FEATURE_VERSION = 2  # v2: added ds_leetcode
CODE_DATASETS = ("mbpp", "leetcode", "humaneval")
LOW_LOGPROB = -2.0  # a token the model gave < 13.5% probability counts as "surprising"

FEATURE_NAMES = [
    # where are we / what is the request
    "log_pos", "finished", "log_prompt_len", "is_code", "ds_gsm8k", "ds_math", "ds_mbpp",
    "ds_leetcode",
    # token confidence so far
    "lp_mean", "lp_min", "lp_last32", "lp_last128", "low_frac", "low_frac_last64",
    # uncertainty of the next-token distribution so far
    "ent_mean", "ent_last32", "ent_max", "margin_mean", "margin_last32",
    "top1_frac", "top1_last32", "miss_mass_mean",
    # trends: is the model getting more or less sure?
    "lp_trend", "ent_trend",
    # forced-answer probe at this checkpoint (math only)
    "has_probe", "probe_lp", "probe_same_prev", "probe_run_len", "probe_no_answer",
]
N_FEATURES = len(FEATURE_NAMES)


def _token_arrays(row: dict):
    lp = np.asarray(row["chosen_logprobs"], dtype=np.float64)
    topk = row["topk_logprobs"]
    k = max((len(t) for t in topk), default=0)
    if len(lp) == 0 or k == 0:
        z = np.zeros(len(lp))
        return lp, z, z, (np.asarray(row["chosen_ranks"]) == 1).astype(float), z
    tk = np.full((len(topk), k), -50.0)
    for i, t in enumerate(topk):
        tk[i, : len(t)] = t
    p = np.exp(tk)
    mass = p.sum(1)
    q = p / np.maximum(mass[:, None], 1e-12)
    ent = -(q * np.log(np.maximum(q, 1e-12))).sum(1)
    margin = tk[:, 0] - tk[:, 1] if k > 1 else np.zeros(len(lp))
    top1 = (np.asarray(row["chosen_ranks"]) == 1).astype(float)
    miss = np.clip(1.0 - mass, 0.0, 1.0)
    return lp, ent, margin, top1, miss


def _prefix_mean(cs: np.ndarray, a: int, c: int) -> float:
    """mean of x[a:c] using cumulative sums cs = [0, x0, x0+x1, ...]"""
    return float((cs[c] - cs[a]) / (c - a)) if c > a else 0.0


def answer_key(ans: str | None, uid: str, sample_idx: int, task: str) -> str:
    """Key used to group equal answers when voting. Code answers never merge."""
    if task == "code":
        return f"code:{uid}#{sample_idx}"
    k = normalize(ans) if ans else ""
    return k if k else f"none:{uid}#{sample_idx}"


class TokenStats:
    """Per-token signals of one answer (or of the part written so far) with running sums, so
    the features at any checkpoint c are O(1). Used OFFLINE (candidate_examples) and LIVE
    (the Phase 6 engine) - one code path, so the controller sees identical numbers."""

    def __init__(self, chosen_logprobs, topk_logprobs, chosen_ranks):
        lp, ent, margin, top1, miss = _token_arrays({"chosen_logprobs": chosen_logprobs,
                                                     "topk_logprobs": topk_logprobs,
                                                     "chosen_ranks": chosen_ranks})
        low = (lp < LOW_LOGPROB).astype(float)
        self.n = len(lp)
        self.cs = {name: np.concatenate([[0.0], np.cumsum(x)]) for name, x in
                   (("lp", lp), ("ent", ent), ("margin", margin), ("top1", top1), ("miss", miss), ("low", low))}
        self.run_min = np.minimum.accumulate(lp) if self.n else lp
        self.run_max_ent = np.maximum.accumulate(ent) if self.n else ent


class ProbeTracker:
    """Remembers the previous forced answer of ONE candidate (for probe_same_prev / run_len)."""

    def __init__(self, uid: str, sample_idx: int, task: str):
        self.uid, self.sample_idx, self.task = uid, sample_idx, task
        self.prev_key, self.run = None, 0

    def update(self, probe_answer: str | None, probe_mean_logprob: float) -> dict[str, float]:
        key = answer_key(probe_answer, self.uid, self.sample_idx, self.task)
        self.run = self.run + 1 if key == self.prev_key else 1
        out = {"has_probe": 1.0, "probe_lp": float(probe_mean_logprob) if probe_mean_logprob == probe_mean_logprob
               else -5.0, "probe_same_prev": float(key == self.prev_key), "probe_run_len": math.log1p(self.run),
               "probe_no_answer": float(not probe_answer)}
        self.prev_key = key
        return out


def point_features(ts: TokenStats, c: int, finished: bool, prompt_n_tokens: int, task: str, dataset: str,
                   probe: dict[str, float] | None = None) -> list[float]:
    """The FEATURE_NAMES vector at checkpoint c (c <= tokens in `ts`)."""
    cs = ts.cs
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    f["log_pos"] = math.log1p(c)
    f["finished"] = float(finished)
    f["log_prompt_len"] = math.log1p(prompt_n_tokens)
    f["is_code"] = float(task == "code")
    f[f"ds_{dataset}"] = 1.0 if f"ds_{dataset}" in f else 0.0
    if c > 0:
        f["lp_mean"] = _prefix_mean(cs["lp"], 0, c)
        f["lp_min"] = float(ts.run_min[c - 1])
        f["lp_last32"] = _prefix_mean(cs["lp"], max(0, c - 32), c)
        f["lp_last128"] = _prefix_mean(cs["lp"], max(0, c - 128), c)
        f["low_frac"] = _prefix_mean(cs["low"], 0, c)
        f["low_frac_last64"] = _prefix_mean(cs["low"], max(0, c - 64), c)
        f["ent_mean"] = _prefix_mean(cs["ent"], 0, c)
        f["ent_last32"] = _prefix_mean(cs["ent"], max(0, c - 32), c)
        f["ent_max"] = float(ts.run_max_ent[c - 1])
        f["margin_mean"] = _prefix_mean(cs["margin"], 0, c)
        f["margin_last32"] = _prefix_mean(cs["margin"], max(0, c - 32), c)
        f["top1_frac"] = _prefix_mean(cs["top1"], 0, c)
        f["top1_last32"] = _prefix_mean(cs["top1"], max(0, c - 32), c)
        f["miss_mass_mean"] = _prefix_mean(cs["miss"], 0, c)
        f["lp_trend"] = f["lp_last32"] - f["lp_mean"]
        f["ent_trend"] = f["ent_last32"] - f["ent_mean"]
    if probe is not None:
        f.update(probe)
    return [f[k] for k in FEATURE_NAMES]


def candidate_examples(row: dict) -> list[dict]:
    """All checkpoint examples for one labeled candidate (see module docstring)."""
    n = int(row["n_tokens"])
    ts = TokenStats(row["chosen_logprobs"], row["topk_logprobs"], row["chosen_ranks"])
    is_code = row["task"] == "code"
    points = [(n, None)] if is_code else [(int(c), i) for i, c in enumerate(row["probe_positions"])]
    tracker = ProbeTracker(row["uid"], row["sample_idx"], row["task"])
    out = []
    for c, pi in points:
        c = int(c)
        finished = c >= n
        probe = None
        if pi is not None:
            probe = tracker.update(row["probe_answers"][pi], row["probe_mean_logprobs"][pi])
        x = point_features(ts, c, finished, row["prompt_n_tokens"], row["task"], row["dataset"], probe)
        # label + the answer that would be returned if we stop here
        if finished:
            y_stop = bool(row["correct"])
            ans = row["extracted"]
        else:
            y_stop = bool(row["probe_correct"][pi])
            ans = row["probe_answers"][pi]
        out.append({
            "x": x,
            "c": c, "n": n, "finished": finished,
            "y_stop": y_stop, "y_final": bool(row["correct"]),
            "remain": math.log1p(max(0, n - c)),
            "answer": answer_key(ans, row["uid"], row["sample_idx"], row["task"]),
            "probe": pi is not None,
        })
    return out
