"""Phase 5c: budget-matched comparison of whole accuracy-vs-tokens curves.

Phase 3-4 compared policies at ONE operating point chosen on calib problems. A noisy choice
can make a good policy look bad (the Phase 4 MATH "regression"). Here each policy family is
a CURVE (every threshold / lambda setting), and curves are compared at EQUAL budgets:

  accuracy_at(B)   best accuracy the family reaches spending B tokens per problem on average
  tokens_at(A)     fewest tokens per problem the family needs to reach accuracy A
  area             average accuracy over budgets 0..B_max (one-number summary)

"Best accuracy at budget B" uses the upper concave hull of the family's (tokens, accuracy)
points plus the origin (0 tokens, 0 correct). Any point on a hull segment is achievable by
randomly mixing the two neighbouring settings, so the hull is the honest frontier of what
the family can deliver.

Uncertainty: the whole computation (all settings, the hull, the read-out) is repeated on
bootstrap resamples of the EVAL problems, paired across families.
"""

from __future__ import annotations

import numpy as np


def upper_hull(costs: np.ndarray, accs: np.ndarray) -> np.ndarray:
    """Upper concave, non-decreasing frontier through (0, 0). Returns (k, 2) [cost, acc]."""
    pts = sorted(zip([0.0, *map(float, costs)], [0.0, *map(float, accs)]))
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:  # hull[-1] lies on/below the chord
                hull.pop()
            else:
                break
        hull.append(p)
    out, best = [], -1.0
    for x, y in hull:  # keep the rising part only (spending more never has to hurt)
        if y > best:
            out.append((x, y))
            best = y
    return np.asarray(out)


def acc_at(h: np.ndarray, budget: float) -> float:
    return float(np.interp(budget, h[:, 0], h[:, 1]))  # beyond the last point: its accuracy


def tokens_at(h: np.ndarray, target: float) -> float:
    if target > h[-1, 1] + 1e-12:
        return float("nan")  # this family never reaches the target accuracy
    return float(np.interp(target, h[:, 1], h[:, 0]))


def area(h: np.ndarray, b_max: float, n: int = 200) -> float:
    grid = np.linspace(0, b_max, n)
    return float(np.mean(np.interp(grid, h[:, 0], h[:, 1])))


def family_metrics(A: np.ndarray, C: np.ndarray, budgets: dict[str, float], targets: dict[str, float],
                   b_max: float) -> dict:
    """A, C: (settings, problems) per-problem accuracy and tokens. Returns point estimates."""
    h = upper_hull(C.mean(1), A.mean(1))
    return {"acc_at": {k: acc_at(h, b) for k, b in budgets.items()},
            "tokens_at": {k: tokens_at(h, t) for k, t in targets.items()},
            "area": area(h, b_max), "hull": h.round(4).tolist()}


def bootstrap_compare(fams: dict[str, tuple[np.ndarray, np.ndarray]], budgets: dict[str, float],
                      targets: dict[str, float], b_max: float, ref: str, n_boot: int = 1000,
                      seed: int = 0) -> dict:
    """Paired bootstrap over problems for every family, and for its difference to `ref`."""
    n = next(iter(fams.values()))[0].shape[1]
    rng = np.random.default_rng(seed)
    draws = {f: {"acc_at": {k: [] for k in budgets}, "tokens_at": {k: [] for k in targets}, "area": []}
             for f in fams}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for f, (A, C) in fams.items():
            h = upper_hull(C[:, idx].mean(1), A[:, idx].mean(1))
            for k, b in budgets.items():
                draws[f]["acc_at"][k].append(acc_at(h, b))
            for k, t in targets.items():
                draws[f]["tokens_at"][k].append(tokens_at(h, t))
            draws[f]["area"].append(area(h, b_max))

    def ci(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)] if len(x) else None

    out = {}
    np_err = np.seterr(invalid="ignore", divide="ignore")  # "not reached" (NaN) draws are dropped in ci()
    for f in fams:
        d = draws[f]
        r = draws[ref]
        out[f] = {
            "acc_at_ci": {k: ci(d["acc_at"][k]) for k in budgets},
            "acc_at_diff_vs_ref_ci": {k: ci(np.subtract(d["acc_at"][k], r["acc_at"][k])) for k in budgets},
            "tokens_at_ci": {k: ci(d["tokens_at"][k]) for k in targets},
            "tokens_saving_vs_ref_ci": {k: ci(1 - np.divide(d["tokens_at"][k], r["tokens_at"][k])) for k in targets},
            "area_ci": ci(d["area"]),
            "area_diff_vs_ref_ci": ci(np.subtract(d["area"], r["area"])),
            "reaches_target_share": {k: round(float(np.mean(~np.isnan(d["tokens_at"][k]))), 3) for k in targets},
        }
    np.seterr(**np_err)
    return out
