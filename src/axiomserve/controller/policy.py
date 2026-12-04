"""Phase 5b: the value-of-compute (VOC) policy - one knob, lambda = the price of one token.

Every decision compares "expected gain in correctness" with "lambda x expected tokens":

  STOP this answer?  (at each checkpoint, while an answer is being written)
      gain of finishing = P(correct if it finishes) - P(correct if we stop now)   [controller heads]
      cost of finishing = predicted remaining tokens                             [controller head]
      -> stop when gain <= lambda * cost

  DRAW another answer?  (after each answer is finished or stopped)
      gain = predicted increase in P(final answer correct) from one more answer  [learned GAIN MODEL]
      cost = average tokens spent per answer so far on this request
      -> draw when gain > lambda * cost   (at most k_max answers)

  ANSWER  = the answer with the highest combined (noisy-OR) confidence.

The GAIN MODEL is a small neural network trained as a contextual bandit, from replayed
experience: in every recorded state ("2 answers so far, they disagree, best confidence 0.6,
...") we observe what actually happened when one more answer was drawn (did the final answer
go from wrong to right, right to wrong, or stay the same?) and learn to predict that change.

Sweeping lambda from 0 (accuracy at any cost) to large values (cheapest possible) traces the
whole accuracy-vs-compute curve: this is the "price per token" dial the scheduler (Phase 6)
turns when the GPU is busy.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .replay import PROBE_COST, Ck, _run

LAMBDAS = [0.0] + [float(x) for x in np.logspace(-6, -2, 17)]
# stopping margin m: stop an answer when gain + m <= lambda * remaining tokens.
# None = never stop an answer early (the gain estimate is noisy; for some tasks early stopping
# does not pay). The policy family is the grid lambda x margin; deployment picks one setting.
MARGINS = [None, 0.05, 0.0]


def configs(has_probes: bool) -> list[tuple[float, float | None]]:
    return [(lam, m) for m in (MARGINS if has_probes else [None]) for lam in LAMBDAS]
STATE_FEATURES = ["k", "conf_best", "conf_second", "vote_share_best", "distinct_share", "p_max", "p_mean",
                  "log_mean_cost", "early_stopped_share", "ds_gsm8k", "ds_math", "ds_mbpp", "ds_leetcode"]


def stop_rule(lam: float, margin: float | None):
    """STOP when P(final) - P(stop) + margin <= lambda * predicted remaining tokens."""
    if margin is None:
        return None
    return lambda k: (k.pf - k.p) + margin <= lam * max(k.rem, 1.0)


def _conf(picks) -> dict[str, float]:
    conf: dict[str, float] = {}
    for a, p in picks:
        conf[a] = 1 - (1 - conf.get(a, 0.0)) * (1 - min(max(p, 0.0), 0.999))
    return conf


def state_features(picks: list[tuple[str, float]], costs: list[float], early: list[bool], dataset: str) -> list[float]:
    conf = _conf(picks)
    ranked = sorted(conf.values(), reverse=True) + [0.0]
    best = max(conf, key=lambda a: conf[a])
    votes = sum(1 for a, _ in picks if a == best)
    ps = [p for _, p in picks]
    k = len(picks)
    return [k, ranked[0], ranked[1], votes / k, len(conf) / k, max(ps), sum(ps) / k,
            math.log1p(sum(costs) / k), sum(early) / k,
            float(dataset == "gsm8k"), float(dataset == "math"), float(dataset == "mbpp"),
            float(dataset == "leetcode")]


class GainModel:
    """Tiny MLP (13 -> 32 -> 1) predicting the change in correctness from one more answer.
    Inference is done in numpy (it is called inside the replay loop thousands of times)."""

    def __init__(self, hidden: int = 32):
        self.net = nn.Sequential(nn.Linear(len(STATE_FEATURES), hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.mean = np.zeros(len(STATE_FEATURES), np.float32)
        self.std = np.ones(len(STATE_FEATURES), np.float32)
        self._np = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0, epochs: int = 30, lr: float = 3e-3) -> GainModel:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.mean, sd = X.mean(0).astype(np.float32), X.std(0)
        sd[sd < 1e-6] = 1.0
        self.std = sd.astype(np.float32)
        Xt = torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(len(Xt)))
            for i in range(0, len(perm), 1024):
                b = perm[i: i + 1024]
                opt.zero_grad()
                loss = ((self.net(Xt[b]).squeeze(-1) - yt[b]) ** 2).mean()
                loss.backward()
                opt.step()
        sd = self.net.state_dict()
        self._np = [sd["0.weight"].numpy(), sd["0.bias"].numpy(), sd["2.weight"].numpy(), sd["2.bias"].numpy()]
        return self

    def predict_one(self, x: list[float]) -> float:
        w1, b1, w2, b2 = self._np
        h = ((np.asarray(x, np.float32) - self.mean) / self.std) @ w1.T + b1
        h = 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))  # GELU (tanh approximation)
        return float((h @ w2.T + b2)[0])

    def state(self) -> dict:
        return {"weights": [w.tolist() for w in self._np], "mean": self.mean.tolist(), "std": self.std.tolist()}


def run_policy(cands: list[list[Ck]], lam: float, margin: float | None, k_max: int, probe_mode: str,
               dataset: str, gain: GainModel | None, record: list | None = None) -> tuple[bool, float]:
    """Execute the VOC policy on one problem. If `record` is given, every draw-decision state is
    appended with what actually happened next (training data for the gain model)."""
    stop = stop_rule(lam, margin)
    picks, costs, early, ok = [], [], [], {}
    states = []
    for j, cks in enumerate(cands[:k_max]):
        k, c = _run(cks, stop, need_score=True, probe_mode=probe_mode)
        picks.append((k.answer, k.p))
        costs.append(c)
        early.append(not k.finished)
        ok[k.answer] = ok.get(k.answer, False) or k.y
        conf = _conf(picks)
        correct_now = ok[max(conf, key=lambda a: conf[a])]
        x = state_features(picks, costs, early, dataset)
        states.append((x, correct_now))
        if j == min(k_max, len(cands)) - 1:
            break
        if record is None and lam > 0:  # lambda = 0: compute is free, always draw
            g = gain.predict_one(x) if gain is not None else 1.0
            if g <= lam * (sum(costs) / len(costs)):
                break
    if record is not None:  # explore: always draw everything, then label each decision
        for (x, now), (_, nxt) in zip(states, states[1:]):
            record.append((x, float(nxt) - float(now)))
    conf = _conf(picks)
    return ok[max(conf, key=lambda a: conf[a])], float(sum(costs))


def train_gain_model(problems: dict, k_max: int, probe_mode: str, has_probes: bool, seed: int = 0,
                     max_rows: int = 400_000) -> GainModel | None:
    """ONE gain model per controller and dataset, trained as a contextual bandit on states
    pooled across a spread of (lambda, margin) settings (the stopping rule shapes the states,
    so the model must see all of them). Trained ONLY on cross-fitted TRAIN problems, using
    every rotation of the candidates."""
    rec: list = []
    for lam, m in configs(has_probes)[::3]:
        for pr in problems.values():
            cands = pr["cands"]
            for r in range(min(k_max, len(cands))):
                run_policy(cands[r:] + cands[:r], lam, m, k_max, probe_mode, pr["dataset"], None, record=rec)
    if not rec:
        return None
    rng = np.random.default_rng(seed)
    if len(rec) > max_rows:
        rec = [rec[i] for i in rng.choice(len(rec), max_rows, replace=False)]
    X = np.asarray([x for x, _ in rec], np.float32)
    y = np.asarray([d for _, d in rec], np.float32)
    return GainModel().fit(X, y, seed=seed, epochs=8)


def policy_fn(lam: float, margin: float | None, k_max: int, probe_mode: str, dataset: str, gain: GainModel | None):
    return lambda cands: run_policy(cands, lam, margin, k_max, probe_mode, dataset, gain)


__all__ = ["LAMBDAS", "MARGINS", "PROBE_COST", "GainModel", "configs", "run_policy", "train_gain_model",
           "policy_fn", "stop_rule"]
