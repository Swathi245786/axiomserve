"""Offline policy evaluation: replay recorded traces to measure accuracy vs compute.

Because Phase 2 recorded K independent answers per problem, with signals and forced
answers at many checkpoints, we can ask "what would policy X have done?" without running
the GPU again: walk through a problem's candidates in order, apply the policy's decisions,
and add up the tokens it would have generated.

COST = generated tokens + PROBE_COST tokens for every forced-answer probe the policy runs
(probes are needed to read the probe features and to return an early answer). Prompt
processing is shared through prefix caching and is ignored for all policies alike.

Candidates are independent samples, so their order is arbitrary. To reduce noise each
problem is replayed K times, starting from each candidate in turn (rotations), and the
results are averaged.

POLICIES
  fixed@1              one answer, run to the end                       (the usual default)
  majority@N           N answers, majority vote                         (self-consistency)
  rerank@N             N answers, return the one with the highest average token
                       confidence                                       (untrained heuristic)
  probe-exit(t)        one answer; stop at the first checkpoint whose forced answer has
                       confidence >= t                                  (untrained heuristic)
  signal-adaptive(t)   draw answers one at a time; a single raw signal, turned into a
                       probability by 1-D logistic regression, scores each one; stop
                       drawing once an answer's combined confidence >= t (strong baseline)
  learned-exit(t)      one answer; stop when the controller's P(correct if stop) >= t
  learned-adaptive(s, t)  AxiomServe: inside each answer stop early when P(stop) >= s;
                       across answers keep drawing until an answer's combined confidence
                       >= t, or K answers are used
  oracle               knows the labels: cheapest correct stopping point (upper bound)

"Combined confidence" of an answer a = 1 - prod(1 - p_i) over the answers i that agree on a
(noisy-OR: agreement between independent answers raises confidence).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..traces.stats import auroc
from .dataset import ExampleSet
from .features import FEATURE_NAMES
from .metrics import fit_platt

PROBE_COST = 8
SIGNAL_CANDIDATES = {  # raw signal -> sign (+1: higher means more likely correct)
    "lp_mean": 1, "lp_min": 1, "lp_last32": 1, "ent_mean": -1, "top1_frac": 1,
    "low_frac": -1, "probe_lp": 1, "margin_mean": 1,
}


@dataclass
class Ck:
    c: int
    n: int
    finished: bool
    probe: bool
    answer: str
    y: bool          # correct if we stop here
    p: float         # controller P(correct if stop here)
    sig: float       # single-signal baseline probability
    probe_lp: float  # raw forced-answer confidence (heuristic)
    lp_mean: float   # raw average token confidence (heuristic)
    pf: float = 0.0  # controller P(correct if this answer runs to its end)      (Phase 5)
    rem: float = 0.0  # controller's predicted remaining tokens                   (Phase 5)


def build_problems(es: ExampleSet, p_stop: np.ndarray, sig: np.ndarray, p_final: np.ndarray | None = None,
                   remain: np.ndarray | None = None) -> dict[str, dict]:
    i_plp, i_lpm = FEATURE_NAMES.index("probe_lp"), FEATURE_NAMES.index("lp_mean")
    probs: dict[str, dict] = {}
    cands: dict[tuple, list] = defaultdict(list)
    for i in range(len(es)):
        cands[(es.uid[i], int(es.sample_idx[i]))].append(Ck(
            int(es.c[i]), int(es.n[i]), bool(es.finished[i]), bool(es.probe[i]), str(es.answer[i]),
            bool(es.y_stop[i] > 0.5), float(p_stop[i]), float(sig[i]),
            float(es.X[i, i_plp]), float(es.X[i, i_lpm]),
            float(p_final[i]) if p_final is not None else 0.0, float(remain[i]) if remain is not None else 0.0))
        probs.setdefault(es.uid[i], {"dataset": str(es.dataset[i]), "cands": []})
    for (uid, _), cks in sorted(cands.items()):
        probs[uid]["cands"].append(sorted(cks, key=lambda k: k.c))
    return probs


# ----------------------------------------------------------------- one candidate

def _run(cks: list[Ck], stop=None, need_score: bool = False, probe_mode: str = "every") -> tuple[Ck, int]:
    """Walk one candidate's checkpoints. Returns (checkpoint where it stopped, cost).

    probe_mode "every":   a forced-answer probe runs at every checkpoint visited (its
                          features feed the decision) - the Phase 3 controller.
    probe_mode "on_stop": decisions use only FREE signals (token statistics, hidden states);
                          a single probe runs only when we decide to stop early, to get the
                          answer to return - the Phase 4 probe-free controller.
    """
    if probe_mode == "on_stop":
        for k in cks:
            if k.finished:
                return k, k.c
            if stop is not None and stop(k):
                return k, k.c + PROBE_COST
        return cks[-1], cks[-1].c
    if stop is None:  # no early exit: run to the end
        end = cks[-1]
        return end, end.c + (PROBE_COST if need_score and end.probe else 0)
    probes = 0
    for k in cks:
        probes += k.probe
        if k.finished or stop(k):
            return k, k.c + probes * PROBE_COST
    return cks[-1], cks[-1].c + probes * PROBE_COST


def _vote(picks: list[tuple[str, float]]) -> str:
    conf: dict[str, float] = {}
    for a, p in picks:
        conf[a] = 1 - (1 - conf.get(a, 0.0)) * (1 - min(max(p, 0.0), 0.999))
    return max(conf, key=lambda a: conf[a])


# ----------------------------------------------------------------- policies

def _sequential(cands, stop, score, accept, k_max, probe_mode: str = "every"):
    """Draw candidates one at a time until an answer's noisy-OR confidence >= accept."""
    picks, cost, answers = [], 0, {}
    for cks in cands[:k_max]:
        k, c = _run(cks, stop, need_score=True, probe_mode=probe_mode)
        cost += c
        p = score(k)
        picks.append((k.answer, p))
        answers[k.answer] = answers.get(k.answer, False) or k.y
        conf: dict[str, float] = {}
        for a, q in picks:
            conf[a] = 1 - (1 - conf.get(a, 0.0)) * (1 - min(max(q, 0.0), 0.999))
        if max(conf.values()) >= accept:
            break
    best = _vote(picks)
    return answers[best], cost


def policy_fns(k_max: int) -> dict[str, callable]:
    """name -> function(cands) -> (correct, cost). Parameterised policies are built in sweep()."""
    def fixed(cands):
        k, c = _run(cands[0])
        return k.y, c

    def majority(n):
        def f(cands):
            picks, cost, ok = [], 0, {}
            for cks in cands[:n]:
                k, c = _run(cks)
                cost += c
                picks.append((k.answer, 0.5))
                ok[k.answer] = ok.get(k.answer, False) or k.y
            counts = defaultdict(int)
            for a, _ in picks:
                counts[a] += 1
            best = max(picks, key=lambda t: counts[t[0]])[0]  # ties -> earliest answer
            return ok[best], cost
        return f

    def rerank(n):
        def f(cands):
            ends = [_run(cks) for cks in cands[:n]]
            best = max(ends, key=lambda t: t[0].lp_mean)[0]
            return best.y, sum(c for _, c in ends)
        return f

    def oracle(cands):
        best = None
        for cks in cands:
            for k in cks:
                if k.y and (best is None or k.c < best):
                    best = k.c
        return (best is not None), (best if best is not None else cands[0][-1].c)

    out = {"fixed@1": fixed, "oracle": oracle}
    for n in range(2, k_max + 1):
        out[f"majority@{n}"] = majority(n)
        out[f"rerank@{n}"] = rerank(n)
    return out


def per_problem(problems: dict, fn, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy and cost of a policy for every problem (averaged over its rotations)."""
    accs, costs = [], []
    for pr in problems.values():
        cands = pr["cands"]
        K = min(k_max, len(cands))
        res = [fn(cands[r:] + cands[:r]) for r in range(K)]
        accs.append(np.mean([ok for ok, _ in res]))
        costs.append(np.mean([c for _, c in res]))
    return np.asarray(accs, float), np.asarray(costs, float)


def evaluate(problems: dict, fn, k_max: int) -> dict:
    a, c = per_problem(problems, fn, k_max)
    return {"accuracy": float(a.mean()), "tokens_per_problem": float(c.mean())}


def make_fn(name: str, params: dict, k_max: int):
    """Rebuild a policy function from the name/params stored in a sweep point."""
    if name in policy_fns(k_max):
        return policy_fns(k_max)[name]
    if name.startswith("signal-adaptive"):
        return lambda c: _sequential(c, None, lambda k: k.sig, params["accept"], k_max)
    if name.startswith("learned-adaptive"):
        s = params["stop"]
        stop = None if s is None else (lambda k: k.p >= s)
        return lambda c: _sequential(c, stop, lambda k: k.p, params["accept"], k_max)
    raise ValueError(name)


def paired_bootstrap(problems: dict, fn_a, fn_b, k_max: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Resample PROBLEMS with replacement and recompute (A - B). Both policies see the same
    resampled problems ("paired"), which removes problem-difficulty noise. Returns 95% CIs."""
    aa, ca = per_problem(problems, fn_a, k_max)
    ab, cb = per_problem(problems, fn_b, k_max)
    return bootstrap_arrays(aa, ca, ab, cb, n_boot, seed)


ACCEPTS = [0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
STOPS = [None, 0.6, 0.7, 0.8, 0.9, 0.95]


def adaptive_fn(stop: float | None, accept: float, k_max: int, probe_mode: str = "every"):
    st = None if stop is None else (lambda k: k.p >= stop)
    return lambda c: _sequential(c, st, lambda k: k.p, accept, k_max, probe_mode)


def adaptive_sweep(problems: dict, k_max: int, has_probes: bool, family: str, probe_mode: str = "every"):
    """The AxiomServe policy family for one predictor (whatever is stored in Ck.p)."""
    pts = []
    for s in (STOPS if has_probes else [None]):
        for t in ACCEPTS:
            pts.append({"policy": family, "name": f"{family}(stop={s},accept={t})",
                        "params": {"stop": s, "accept": t, "probe_mode": probe_mode},
                        **evaluate(problems, adaptive_fn(s, t, k_max, probe_mode), k_max)})
    for p in pts:
        p["accuracy"] = round(p["accuracy"], 4)
        p["tokens_per_problem"] = round(p["tokens_per_problem"], 1)
    return pts


def bootstrap_arrays(aa, ca, ab, cb, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(aa)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_acc = aa[idx].mean(1) - ab[idx].mean(1)
    save = 1 - ca[idx].mean(1) / cb[idx].mean(1)
    def ci(x):
        return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]

    return {"accuracy_diff": round(float(aa.mean() - ab.mean()), 4), "accuracy_diff_95ci": ci(d_acc),
            "token_savings": round(float(1 - ca.mean() / cb.mean()), 4), "token_savings_95ci": ci(save)}


def sweep(problems: dict, k_max: int, has_probes: bool) -> list[dict]:
    """Evaluate every policy configuration. Returns a list of points."""
    pts = []
    for name, fn in policy_fns(k_max).items():
        pts.append({"policy": name.split("@")[0], "name": name, "params": {}, **evaluate(problems, fn, k_max)})

    accepts = [0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
    for t in accepts:
        fn = lambda c, t=t: _sequential(c, None, lambda k: k.sig, t, k_max)  # noqa: E731
        pts.append({"policy": "signal-adaptive", "name": f"signal-adaptive({t})", "params": {"accept": t},
                    **evaluate(problems, fn, k_max)})
    stops = [None]
    if has_probes:
        stops += [0.6, 0.7, 0.8, 0.9, 0.95]
        for t in [-1.0, -0.5, -0.3, -0.2, -0.1, -0.05, -0.02, -0.01]:
            def fn(c, t=t):
                k, cost = _run(c[0], lambda k: k.probe and k.probe_lp >= t)
                return k.y, cost
            pts.append({"policy": "probe-exit", "name": f"probe-exit({t})", "params": {"min_probe_logprob": t},
                        **evaluate(problems, fn, k_max)})
        for s in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            def fn(c, s=s):
                k, cost = _run(c[0], lambda k: k.p >= s)
                return k.y, cost
            pts.append({"policy": "learned-exit", "name": f"learned-exit({s})", "params": {"stop": s},
                        **evaluate(problems, fn, k_max)})
    for s in stops:
        stop = None if s is None else (lambda k, s=s: k.p >= s)
        for t in accepts:
            fn = lambda c, stop=stop, t=t: _sequential(c, stop, lambda k: k.p, t, k_max)  # noqa: E731
            pts.append({"policy": "learned-adaptive", "name": f"learned-adaptive(stop={s},accept={t})",
                        "params": {"stop": s, "accept": t}, **evaluate(problems, fn, k_max)})
    for p in pts:
        p["correct_per_1k_tokens"] = round(1000 * p["accuracy"] / max(p["tokens_per_problem"], 1e-9), 3)
        p["accuracy"] = round(p["accuracy"], 4)
        p["tokens_per_problem"] = round(p["tokens_per_problem"], 1)
    return pts


# ----------------------------------------------------------------- single-signal baseline

def fit_signal_baseline(es: ExampleSet) -> dict[str, dict]:
    """Per dataset: pick the raw signal with the best AUROC on CALIB finished answers and
    turn it into a probability with 1-D logistic regression (also fitted on CALIB)."""
    out = {}
    for ds in sorted(set(es.dataset)):
        m = (es.part == "calib") & (es.dataset == ds) & es.finished
        if m.sum() < 10 or len(set(es.y_stop[m])) < 2:
            continue
        best = None
        for name, sign in SIGNAL_CANDIDATES.items():
            x = es.X[m, FEATURE_NAMES.index(name)] * sign
            if np.std(x) < 1e-9:
                continue
            a = auroc(x.tolist(), (es.y_stop[m] > 0.5).tolist())
            if a is not None and (best is None or a > best[1]):
                best = (name, a)
        x = es.X[m, FEATURE_NAMES.index(best[0])]
        a, b = fit_platt(x.astype(np.float64), es.y_stop[m].astype(np.float64))
        out[ds] = {"signal": best[0], "calib_auroc": round(best[1], 4), "a": a, "b": b}
    return out


def signal_probs(es: ExampleSet, base: dict) -> np.ndarray:
    p = np.full(len(es), 0.5)
    for ds, cfg in base.items():
        m = es.dataset == ds
        x = es.X[m, FEATURE_NAMES.index(cfg["signal"])].astype(np.float64)
        p[m] = 1 / (1 + np.exp(-(cfg["a"] * x + cfg["b"])))
    return p


# ----------------------------------------------------------------- choosing operating points fairly

def compare(calib_pts: list[dict], eval_pts: list[dict], family: str) -> list[dict]:
    """For each fixed baseline B: choose, ON CALIB, the cheapest config of `family` whose
    accuracy >= B's calib accuracy; then report that config's EVAL accuracy and cost next to
    B's EVAL numbers. Choosing on calib and scoring on eval keeps the comparison honest."""
    ev = {p["name"]: p for p in eval_pts}
    cal = {p["name"]: p for p in calib_pts}
    fam = [p for p in calib_pts if p["policy"] == family]
    rows = []
    for b in [p for p in calib_pts if p["policy"] in ("fixed", "majority", "rerank")]:
        ok = [p for p in fam if p["accuracy"] >= b["accuracy"] - 1e-9]
        if not ok:
            rows.append({"baseline": b["name"], "matched": None})
            continue
        pick = min(ok, key=lambda p: p["tokens_per_problem"])
        be, pe = ev[b["name"]], ev[pick["name"]]
        rows.append({
            "baseline": b["name"], "baseline_eval_accuracy": be["accuracy"],
            "baseline_eval_tokens": be["tokens_per_problem"],
            "matched": pick["name"], "matched_eval_accuracy": pe["accuracy"],
            "matched_eval_tokens": pe["tokens_per_problem"],
            "token_savings": round(1 - pe["tokens_per_problem"] / max(be["tokens_per_problem"], 1e-9), 4),
            "accuracy_change": round(pe["accuracy"] - be["accuracy"], 4),
            "calib_accuracy_target": cal[b["name"]]["accuracy"],
        })
    return rows


def pareto(points: list[dict]) -> list[dict]:
    """Configs not beaten on both accuracy and cost by another config of the same family."""
    pts = sorted(points, key=lambda p: (p["tokens_per_problem"], -p["accuracy"]))
    front, best = [], -1.0
    for p in pts:
        if p["accuracy"] > best + 1e-12:
            front.append(p)
            best = p["accuracy"]
    return front
