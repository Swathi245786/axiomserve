"""Phase 5a: leakage-free predictions for EVERY problem, including the 4,370 train problems.

Why: Phases 3-4 tuned policy thresholds on 719 calib problems, which was noisy enough to
produce a misleading conclusion. Policies need predictions on many more problems, but a
controller's predictions on its own training problems are over-confident.

Fix (cross-fitting, a.k.a. out-of-fold prediction):
  - split train problems into 5 folds (by problem, same folds as the hidden-state probes)
  - for each fold k: train the controller on the other 4 folds, predict fold k
  - calib/eval problems are predicted by a controller trained on ALL train problems
Every prediction then comes from a model that never saw that problem.
"""

from __future__ import annotations

import numpy as np

from ..data.splits import _bucket
from .dataset import ExampleSet
from .hidden import FOLD_SEED
from .sequence import train_sequence_controller
from .train import train_controller


def fold_of(es: ExampleSet, n_folds: int = 5) -> np.ndarray:
    """Fold id per example for train rows (by problem), -1 elsewhere."""
    f = np.full(len(es), -1, np.int8)
    tr = np.where(es.part == "train")[0]
    cache: dict[str, int] = {}
    for i in tr:
        u = str(es.uid[i])
        if u not in cache:
            cache[u] = int(_bucket(u, FOLD_SEED) * n_folds)
        f[i] = cache[u]
    return f


def _with(es: ExampleSet, X: np.ndarray, part: np.ndarray) -> ExampleSet:
    return ExampleSet(**{k: (X if k == "X" else part if k == "part" else getattr(es, k))
                         for k in es.__dataclass_fields__})


def crossfit_predictions(es: ExampleSet, X: np.ndarray, kind: str, n_folds: int = 5, seed: int = 0,
                         names: list[str] | None = None, log=print):
    """Out-of-fold p_stop / p_final / remain_tokens for every row. kind: 'mlp' or 'seq'.
    Returns (predictions, the model trained on ALL train problems)."""
    folds = fold_of(es, n_folds)
    out = {k: np.zeros(len(es), np.float32) for k in ("p_stop", "p_final", "remain_tokens")}

    holder = {}

    def fit_predict(part: np.ndarray, rows: np.ndarray):
        sub = _with(es, X, part)
        if kind == "seq":
            model, _ = train_sequence_controller(sub, X, seed=seed, log=lambda *_: None)
            pr = model.predict(X[rows], es.uid[rows], es.sample_idx[rows], es.c[rows])
        else:
            model, _ = train_controller(sub, seed=seed, feature_names=names, log=lambda *_: None)
            pr = model.predict(X[rows])
        for k in out:
            out[k][rows] = pr[k]
        holder["model"] = model

    for k in range(n_folds):
        part = es.part.copy()
        part[folds == k] = "heldout"       # not "train" -> excluded from fitting
        fit_predict(part, np.where(folds == k)[0])
        log(f"      fold {k + 1}/{n_folds} done")
    fit_predict(es.part, np.where(es.part != "train")[0])
    log("      full model (for calib/eval) done")
    return out, holder["model"]
