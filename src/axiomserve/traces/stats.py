"""Small, dependency-free statistics used in the Phase 2 report.

pass@k   - probability that at least one of k sampled answers is correct
           (unbiased estimator from Chen et al. 2021, computed from n >= k samples)
maj@k    - accuracy if we return the most common answer among k samples (self-consistency)
AUROC    - how well a single number (e.g. average token confidence) separates correct from
           wrong answers. 0.5 = useless, 1.0 = perfect. Equivalent to "pick one correct and
           one wrong answer at random: how often does the correct one score higher?"
"""

from __future__ import annotations

import math
from collections import Counter


def pass_at_k(n: int, c: int, k: int) -> float:
    """n samples, c of them correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Mann-Whitney U formulation, with ties counted as half. None if only one class."""
    pairs = [(s, bool(y)) for s, y in zip(scores, labels) if s == s]  # drop NaN
    pos = sum(1 for _, y in pairs if y)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2  # ranks are 1-based; ties share the average rank
        rank_sum += avg_rank * sum(1 for t in pairs[i:j] if t[1])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def majority_correct(answers: list[str | None], correct: list[bool]) -> bool:
    """Return whether the most common (normalized) answer is a correct one.
    Ties are broken by first appearance, which is deterministic."""
    keyed = [(a, c) for a, c in zip(answers, correct) if a]
    if not keyed:
        return False
    counts = Counter(a for a, _ in keyed)
    best = max(counts.values())
    for a, c in keyed:
        if counts[a] == best:
            return c
    return False


def topk_entropy(topk: list[float]) -> float:
    """Entropy (in nats) of the model's next-token distribution, approximated from the
    top-k log-probabilities (renormalized). Phase 4 computes the exact full-vocabulary
    entropy on the GPU with a Triton kernel."""
    if not topk:
        return float("nan")
    ps = [math.exp(x) for x in topk]
    z = sum(ps)
    return -sum((p / z) * math.log(p / z) for p in ps if p > 0)


def mean(xs) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")
