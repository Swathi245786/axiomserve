"""The per-request decision logic, as a state machine the engine drives step by step.

It reproduces controller/policy.py:run_policy (VOC), controller/replay.py:_sequential (threshold)
and the fixed baselines decision for decision, including how cost is counted, so live serving
can be checked against the offline numbers (see parity.py). Two things are added for serving:
  * `lam` can change per call: the scheduler raises the price of tokens when the GPU is busy
  * the scheduler can veto a draw or force a stop when a deadline would be missed
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .bundle import DatasetPolicy

PROBE_COST = 8  # cost convention of Phases 3-5 (replay.py)


@dataclass
class Point:
    """What the controller says at one checkpoint of one answer (the live twin of replay.Ck)."""
    c: int
    finished: bool
    answer: str          # answer key (normalized) used for voting
    p: float = 0.0       # P(correct if we stop here)
    pf: float = 0.0      # P(correct if this answer runs to its end)
    rem: float = 0.0     # predicted remaining tokens
    lp_mean: float = 0.0
    probe: bool = False  # a forced-answer probe was counted at this checkpoint


def _conf(picks) -> dict[str, float]:
    conf: dict[str, float] = {}
    for a, p in picks:
        conf[a] = 1 - (1 - conf.get(a, 0.0)) * (1 - min(max(p, 0.0), 0.999))
    return conf


def state_features(picks, costs, early, dataset: str) -> list[float]:
    """Same as controller/policy.py:state_features (the gain model's input)."""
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


class RequestPolicy:
    def __init__(self, spec: DatasetPolicy, k_max: int):
        self.spec, self.k_max = spec, k_max
        self.picks: list[tuple[str, float]] = []
        self.costs: list[float] = []
        self.early: list[bool] = []
        self.lp_means: list[float] = []
        self.payload: list = []          # what to return to the user for each pick (answer text / code)
        self.labels: list = []           # correctness of each pick, when known (replay: recorded labels)
        self.decisions: list[str] = []   # human-readable trace

    # ---- inside one answer -------------------------------------------------------------
    @property
    def probe_mode(self) -> str:
        return self.spec.probe_mode if self.spec.uses_controller else "none"

    def should_stop(self, pt: Point, lam: float) -> bool:
        """Stop this (unfinished) answer here? (the policy's own rule, no deadlines)"""
        s = self.spec
        if s.kind == "voc" and s.margin is not None:
            return (pt.pf - pt.p) + s.margin <= lam * max(pt.rem, 1.0)
        if s.kind == "threshold" and s.stop is not None:
            return pt.p >= s.stop
        return False

    def branch_cost(self, end: Point, probes_counted: int, stopped_early: bool) -> float:
        """Tokens charged for one answer, exactly like replay._run."""
        mode = self.probe_mode
        if mode == "on_stop":
            return end.c + (PROBE_COST if stopped_early else 0)
        if mode == "every":
            if not self.spec.has_stop_rule:  # ran to the end; one probe scores the end (math)
                return end.c + (PROBE_COST if end.probe else 0)
            return end.c + probes_counted * PROBE_COST
        return end.c  # baselines: no probes

    # ---- across answers ----------------------------------------------------------------
    def add(self, end: Point, cost: float, early: bool, payload=None, label: bool | None = None) -> None:
        self.picks.append((end.answer, end.p))
        self.costs.append(cost)
        self.early.append(early)
        self.lp_means.append(end.lp_mean)
        self.payload.append(payload)
        self.labels.append(label)

    def wants_more(self, lam: float) -> bool:
        """Draw one more answer? (the policy's own rule, no deadlines)"""
        s, k = self.spec, len(self.picks)
        if k >= self.k_max:
            return False
        if s.kind in ("fixed", "majority", "rerank"):
            return k < s.n
        if s.kind == "threshold":
            return max(_conf(self.picks).values()) < s.accept
        if lam <= 0:  # VOC with free compute: always draw
            return True
        g = s.gain.predict_one(state_features(self.picks, self.costs, self.early, s.dataset)) \
            if s.gain is not None else 1.0
        return not g <= lam * (sum(self.costs) / len(self.costs))

    def best_index(self) -> int:
        """Index of the pick that is returned."""
        s = self.spec
        if s.kind == "rerank":
            return max(range(len(self.picks)), key=lambda i: self.lp_means[i])
        if s.kind in ("fixed", "majority"):
            counts: dict[str, int] = defaultdict(int)
            for a, _ in self.picks:
                counts[a] += 1
            best = max(self.picks, key=lambda t: counts[t[0]])[0]  # ties -> earliest
        else:
            conf = _conf(self.picks)
            best = max(conf, key=lambda a: conf[a])
        return next(i for i, (a, _) in enumerate(self.picks) if a == best)

    def correct(self) -> bool | None:
        """Is the returned answer correct (from per-pick labels)? Same rule as offline: an answer
        key counts as correct if any pick with that key was labeled correct."""
        if not self.picks or any(lb is None for lb in self.labels):
            return None
        i = self.best_index()
        if self.spec.kind == "rerank":
            return bool(self.labels[i])
        best = self.picks[i][0]
        return any(lb for (a, _), lb in zip(self.picks, self.labels) if a == best)

    @property
    def tokens(self) -> float:
        return float(sum(self.costs))
