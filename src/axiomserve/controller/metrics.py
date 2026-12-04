"""How good are the controller's probabilities?

AUROC  - ranking: does it give correct answers higher scores than wrong ones? (0.5 = random)
Brier  - mean squared error of the probability vs the 0/1 outcome (lower is better)
ECE    - Expected Calibration Error: group predictions into 15 bins by predicted value and
         compare the average prediction with the actual accuracy in each bin. 0 = perfectly
         calibrated ("0.8" means right 80% of the time).
"""

from __future__ import annotations

import numpy as np

from ..traces.stats import auroc


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else float("nan")


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    if not len(y):
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()),
                        "mean_pred": round(float(p[m].mean()), 4), "actual": round(float(y[m].mean()), 4)})
    return out


def summarize(p: np.ndarray, y: np.ndarray) -> dict:
    a = auroc(p.tolist(), (y > 0.5).tolist())
    return {"n": int(len(y)), "positive_rate": round(float(y.mean()), 4) if len(y) else None,
            "auroc": None if a is None else round(a, 4), "brier": round(brier(p, y), 4),
            "ece": round(ece(p, y), 4), "log_loss": round(log_loss(p, y), 4)}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Pick T that minimises log-loss of sigmoid(logits / T). A 1-D search is enough."""
    best_t, best = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 121)):
        ll = log_loss(1 / (1 + np.exp(-logits / t)), y)
        if ll < best:
            best_t, best = float(t), ll
    return best_t


def fit_platt(x: np.ndarray, y: np.ndarray, steps: int = 500) -> tuple[float, float]:
    """1-D logistic regression p = sigmoid(a*x + b) by gradient descent. Used to turn a
    single raw signal into a probability for the single-signal baseline."""
    mu, sd = float(x.mean()), float(x.std() + 1e-9)
    z = (x - mu) / sd
    a, b = 0.0, 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a * z + b)))
        g = p - y
        a -= 0.5 * float(np.mean(g * z))
        b -= 0.5 * float(np.mean(g))
    return a / sd, b - a * mu / sd
