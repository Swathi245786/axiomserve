"""Controller features for ONE answer that is being written, computed at each checkpoint.

Everything here reuses the offline code (TokenStats, ProbeTracker, point_features) or copies a
formula 1:1 (the exact-statistics features of controller/hidden.py:align_reencode). The replay
parity test checks that the numbers are identical to what the controller was trained on.
"""

from __future__ import annotations

import numpy as np

from ..controller.features import FEATURE_NAMES, ProbeTracker, TokenStats, point_features
from ..controller.hidden import EXACT_FEATURES


def exact_features(ent: np.ndarray, maxlp: np.ndarray, c: int) -> list[float]:
    """Same formula as align_reencode: full-vocabulary entropy / max-logprob summaries of tokens[:c]."""
    if c <= 0:
        return [0.0] * len(EXACT_FEATURES)
    e, m = np.asarray(ent)[:c], np.asarray(maxlp)[:c]
    ce, cm = np.concatenate([[0.0], np.cumsum(e)]), np.concatenate([[0.0], np.cumsum(m)])
    emax = np.maximum.accumulate(e)
    a = max(0, c - 32)
    return [float(x) for x in (ce[c] / c, (ce[c] - ce[a]) / (c - a), emax[c - 1], cm[c] / c, (cm[c] - cm[a]) / (c - a))]


def probe_logit_features(layers: list[int], probes: list, hidden: np.ndarray) -> dict[str, float]:
    """hidden: (layer_slots, d) at the checkpoint -> hprobe_L{layer}_{stop,final} logits."""
    out = {}
    for slot, (la, pr) in enumerate(zip(layers, probes)):
        lg = pr.logits(np.asarray(hidden)[slot][None], np.asarray([0]))[0]
        out[f"hprobe_L{la}_stop"], out[f"hprobe_L{la}_final"] = float(lg[0]), float(lg[1])
    return out


class BranchFeaturizer:
    """Accumulates one answer's checkpoint features (a list of name->value dicts)."""

    def __init__(self, uid: str, sample_idx: int, task: str, dataset: str, prompt_n_tokens: int):
        self.task, self.dataset, self.prompt_n_tokens = task, dataset, prompt_n_tokens
        self.tracker = ProbeTracker(uid, sample_idx, task)
        self.history: list[dict] = []
        self.last_c = -1

    def add_probe(self, answer: str | None, mean_logprob: float) -> dict[str, float]:
        """Call once per forced-answer probe, in checkpoint order (probe_same_prev needs the order)."""
        return self.tracker.update(answer, mean_logprob)

    def checkpoint(self, c: int, finished: bool, chosen, topk, ranks, probe: dict | None = None,
                   exact: tuple[np.ndarray, np.ndarray] | None = None, hidden_feats: dict | None = None) -> dict:
        ts = TokenStats(chosen[:c], topk[:c], ranks[:c])
        f = dict(zip(FEATURE_NAMES, point_features(ts, c, finished, self.prompt_n_tokens, self.task,
                                                   self.dataset, probe)))
        if exact is not None:
            f.update(zip(EXACT_FEATURES, exact_features(exact[0], exact[1], c)))
        if hidden_feats:
            f.update(hidden_feats)
        self.history.append(f)
        self.last_c = c
        return f
