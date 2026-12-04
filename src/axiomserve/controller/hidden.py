"""Phase 4b: use the re-encoded data (hidden states + exact token statistics).

1. ALIGN  every controller example (uid, sample, checkpoint c) with its hidden-state vectors
          and with the exact full-vocabulary entropy of the tokens generated so far.
2. PROBE  train a linear "probe" (logistic regression on the 1,536-number hidden vector) per
          layer, predicting stop-correctness and final-correctness. Linear probes are the
          standard tool for asking "does the model internally KNOW whether it is right?".
3. CROSS-FIT the probe scores before handing them to the controller: the controller is
          trained on train problems, so the probe score of a train example must come from a
          probe that never saw that problem. We split train problems into 5 folds and score
          each fold with a probe trained on the other 4. Calib/eval examples are scored by a
          probe trained on all train problems. Without this, the probe would look perfect on
          its own training data and the controller would learn to over-trust it.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.splits import _bucket
from .dataset import ExampleSet

EXACT_FEATURES = ["xent_mean", "xent_last32", "xent_max", "xmaxlp_mean", "xmaxlp_last32"]
FOLD_SEED = 777


# --------------------------------------------------------------------- alignment

def _dirs(reenc_dir) -> list[Path]:
    """One folder or a list of folders (one per trace run)."""
    if isinstance(reenc_dir, (list, tuple)):
        return [Path(d) for d in reenc_dir]
    return [Path(reenc_dir)]


def reencode_summary(reenc_dir) -> dict:
    """Merge the reencode.json of several folders: encoder info from the first, totals summed,
    acceptance checks AND-ed (a check passes only if it passed in every folder)."""
    out: dict = {}
    for d in _dirs(reenc_dir):
        f = d / "reencode.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        if not out:
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in s.items()}
            continue
        for k, v in (s.get("totals") or {}).items():
            if isinstance(v, (int, float)) and isinstance(out.get("totals", {}).get(k), (int, float)):
                out["totals"][k] += v
        for k, v in (s.get("acceptance") or {}).items():
            out.setdefault("acceptance", {})[k] = bool(out["acceptance"].get(k, True)) and bool(v)
    return out


def align_reencode(es: ExampleSet, reenc_dir, log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns H (N, layers, d) float16, XE (N, 5) exact-statistics features, info.
    `reenc_dir` may be one folder or a list (e.g. runs/main/reencode and runs/code/reencode)."""
    files = sorted(f for d in _dirs(reenc_dir) for f in d.glob("*.npz"))
    if not files:
        raise SystemExit(f"no re-encoded shards in {reenc_dir} - run `axiom reencode` on the GPU first")
    want: dict[tuple, list[int]] = defaultdict(list)
    for i in range(len(es)):
        want[(str(es.uid[i]), int(es.sample_idx[i]))].append(i)
    with np.load(files[0]) as z:
        _, n_layers, d = z["hidden"].shape
    H = np.zeros((len(es), n_layers, d), np.float16)
    XE = np.zeros((len(es), len(EXACT_FEATURES)), np.float32)
    found = np.zeros(len(es), bool)
    for fi, f in enumerate(files, 1):
        with np.load(f) as z:
            uid, sidx, cko, pos, hid = z["uid"], z["sample_idx"], z["ck_offsets"], z["positions"], z["hidden"]
            tko, ent, mlp = z["tok_offsets"], z["ent"], z["maxlp"]
            for j in range(len(uid)):
                idxs = want.get((str(uid[j]), int(sidx[j])))
                if not idxs:
                    continue
                p = pos[cko[j]: cko[j + 1]]
                where = {int(c): cko[j] + k for k, c in enumerate(p)}
                e, m = ent[tko[j]: tko[j + 1]], mlp[tko[j]: tko[j + 1]]
                ce, cm = np.concatenate([[0.0], np.cumsum(e)]), np.concatenate([[0.0], np.cumsum(m)])
                emax = np.maximum.accumulate(e) if len(e) else e
                for i in idxs:
                    c = int(es.c[i])
                    if c not in where:
                        continue
                    H[i] = hid[where[c]]
                    if c > 0:
                        a = max(0, c - 32)
                        XE[i] = [ce[c] / c, (ce[c] - ce[a]) / (c - a), emax[c - 1],
                                 cm[c] / c, (cm[c] - cm[a]) / (c - a)]
                    found[i] = True
        if fi % 20 == 0 or fi == len(files):
            log(f"  aligned {fi}/{len(files)} re-encoded shards")
    info = {"layers": int(n_layers), "hidden_size": int(d), "examples_aligned": int(found.sum()),
            "examples_total": len(es)}
    if not found.all():
        info["missing_examples"] = int((~found).sum())
    return H, XE, info


# --------------------------------------------------------------------- linear probe

class LinearProbe:
    """Standardize -> Linear(d, 2) -> (stop logit, final logit)."""

    def state(self) -> dict[str, np.ndarray]:
        sd = self.lin.state_dict()
        return {"weight": sd["weight"].numpy(), "bias": sd["bias"].numpy(), "mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, st: dict) -> LinearProbe:
        pr = cls(int(np.asarray(st["weight"]).shape[1]))
        pr.lin.load_state_dict({"weight": torch.as_tensor(np.asarray(st["weight"], np.float32)),
                                "bias": torch.as_tensor(np.asarray(st["bias"], np.float32))})
        pr.mean, pr.std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
        return pr

    def __init__(self, d: int):
        self.lin = nn.Linear(d, 2)
        self.mean = np.zeros(d, np.float32)
        self.std = np.ones(d, np.float32)

    def _x(self, H: np.ndarray, idx: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((H[idx].astype(np.float32) - self.mean) / self.std)

    @torch.no_grad()
    def logits(self, H: np.ndarray, idx: np.ndarray, batch: int = 8192) -> np.ndarray:
        out = [self.lin(self._x(H, idx[i: i + batch])).numpy() for i in range(0, len(idx), batch)]
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def _moments(H: np.ndarray, idx: np.ndarray, chunk: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros(H.shape[1])
    s2 = np.zeros(H.shape[1])
    for i in range(0, len(idx), chunk):
        x = H[idx[i: i + chunk]].astype(np.float64)
        s += x.sum(0)
        s2 += (x * x).sum(0)
    m = s / max(len(idx), 1)
    sd = np.sqrt(np.maximum(s2 / max(len(idx), 1) - m * m, 1e-8))
    return m.astype(np.float32), sd.astype(np.float32)


def train_probe(H: np.ndarray, Y: np.ndarray, tr: np.ndarray, va: np.ndarray, seed: int = 0,
                lr: float = 1e-3, weight_decay: float = 1e-2, batch: int = 2048, max_epochs: int = 12,
                patience: int = 2) -> LinearProbe:
    """H: (N, d) float16 for ONE layer. Y: (N, 2) targets. tr/va: row indices."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    probe = LinearProbe(H.shape[1])
    probe.mean, probe.std = _moments(H, tr)
    opt = torch.optim.AdamW(probe.lin.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Yt = torch.from_numpy(Y.astype(np.float32))
    best, best_state, bad = math.inf, None, 0
    for _ in range(max_epochs):
        perm = rng.permutation(tr)   # new random order every epoch
        for i in range(0, len(perm), batch):
            b = np.sort(perm[i: i + batch])  # sorted indices read a memory-mapped array faster
            opt.zero_grad()
            loss = loss_fn(probe.lin(probe._x(H, b)), Yt[b])
            loss.backward()
            opt.step()
        val = float(loss_fn(torch.from_numpy(probe.logits(H, va)), Yt[va]))
        if val < best - 1e-5:
            best, best_state, bad = val, {k: v.clone() for k, v in probe.lin.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    probe.lin.load_state_dict(best_state)
    return probe


def cross_fit_probe_scores(es: ExampleSet, H: np.ndarray, n_folds: int = 5, seed: int = 0, log=print,
                           full_probes: list | None = None) -> np.ndarray:
    """Probe logits for every example and layer, leakage-free. Returns (N, layers*2).
    If `full_probes` is a list, the probe trained on ALL train problems (one per layer slot) is
    appended to it: this is the probe the live engine uses (Phase 6)."""
    Y = np.stack([es.y_stop, es.y_final], 1)
    train = np.where(es.part == "train")[0]
    calib = np.where(es.part == "calib")[0]
    rest = np.where(es.part != "train")[0]
    fold = np.asarray([int(_bucket(str(u), FOLD_SEED) * n_folds) for u in es.uid[train]])
    out = np.zeros((len(es), H.shape[1] * 2), np.float32)
    for layer in range(H.shape[1]):
        Hl = H[:, layer]
        for f in range(n_folds):
            fit, hold = train[fold != f], train[fold == f]
            p = train_probe(Hl, Y, fit, calib, seed=seed + f)
            out[hold, 2 * layer: 2 * layer + 2] = p.logits(Hl, hold)
        p = train_probe(Hl, Y, train, calib, seed=seed + 99)
        out[rest, 2 * layer: 2 * layer + 2] = p.logits(Hl, rest)
        if full_probes is not None:
            full_probes.append(p)
        log(f"    layer slot {layer}: {n_folds} cross-fit probes + 1 full probe trained")
    return out


def save_probes(probes: list[LinearProbe], layers: list[int], path: Path) -> None:
    """Full-data hidden-state probes, one per layer slot, for the live engine."""
    arrays = {"layers": np.asarray(layers, np.int64)}
    for i, pr in enumerate(probes):
        for k, v in pr.state().items():
            arrays[f"{i}_{k}"] = np.asarray(v, np.float32)
    np.savez(path, **arrays)


def load_probes(path: Path) -> tuple[list[int], list[LinearProbe]]:
    with np.load(path) as z:
        layers = [int(x) for x in z["layers"]]
        probes = [LinearProbe.from_state({k: z[f"{i}_{k}"] for k in ("weight", "bias", "mean", "std")})
                  for i in range(len(layers))]
    return layers, probes
