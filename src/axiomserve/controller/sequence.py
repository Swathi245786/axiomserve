"""Phase 4c: a sequence controller (GRU) that reads an answer's checkpoints IN ORDER.

The MLP sees one checkpoint at a time. A GRU (gated recurrent unit) carries a memory from
checkpoint to checkpoint, so it can react to trajectories ("confidence dropped, then the
forced answer stabilised") rather than snapshots.

It is CAUSAL: its output at checkpoint j depends only on checkpoints 1..j, so it never sees
the future, exactly like the serving system.

    features at ckpt 1 -> GRU -> heads (stop, final, remain)
    features at ckpt 2 -> GRU -> heads ...      (memory carried forward)
"""

from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from .metrics import fit_temperature


class SeqNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.heads = nn.Linear(hidden, 3)  # stop, final, remain

    def forward(self, x):  # x: (batch, steps, features)
        h, _ = self.gru(self.inp(x))
        return self.heads(h)


def _sequences(uid, sidx, c) -> list[np.ndarray]:
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in range(len(uid)):
        groups[(str(uid[i]), int(sidx[i]))].append(i)
    return [np.asarray(sorted(g, key=lambda i: c[i])) for g in groups.values()]


def _pad(seqs, X, cols):
    T = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), T, X.shape[1]), np.float32)
    y = np.zeros((len(seqs), T, len(cols)), np.float32)
    m = np.zeros((len(seqs), T), bool)
    for b, s in enumerate(seqs):
        x[b, : len(s)] = X[s]
        for k, col in enumerate(cols):
            y[b, : len(s), k] = col[s]
        m[b, : len(s)] = True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


class SequenceController:
    def __init__(self, n_features: int, hidden: int = 64):
        self.net = SeqNet(n_features, hidden)
        self.mean = np.zeros(n_features, np.float32)
        self.std = np.ones(n_features, np.float32)
        self.temperature = {"stop": 1.0, "final": 1.0}

    @torch.no_grad()
    def logits(self, X, uid, sidx, c, batch: int = 512) -> np.ndarray:
        """(N, 3) logits aligned with the input rows."""
        self.net.eval()
        Xs = ((X - self.mean) / self.std).astype(np.float32)
        out = np.zeros((len(X), 3), np.float32)
        seqs = _sequences(uid, sidx, c)
        for i in range(0, len(seqs), batch):
            sb = seqs[i: i + batch]
            x, _, m = _pad(sb, Xs, [])
            o = self.net(x).numpy()
            for b, s in enumerate(sb):
                out[s] = o[b, : len(s)]
        return out

    def predict(self, X, uid, sidx, c) -> dict[str, np.ndarray]:
        lg = self.logits(X, uid, sidx, c)
        return {"p_stop": 1 / (1 + np.exp(-lg[:, 0] / self.temperature["stop"])),
                "p_final": 1 / (1 + np.exp(-lg[:, 1] / self.temperature["final"])),
                "remain_tokens": np.expm1(np.clip(lg[:, 2], 0, 12))}


def train_sequence_controller(es, X: np.ndarray, seed: int = 0, hidden: int = 64, lr: float = 2e-3,
                              batch: int = 256, max_epochs: int = 40, patience: int = 5, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_rows = es.part == "train"
    sc = SequenceController(X.shape[1], hidden)
    sc.mean = X[tr_rows].mean(0).astype(np.float32)
    sd = X[tr_rows].std(0)
    sd[sd < 1e-6] = 1.0
    sc.std = sd.astype(np.float32)
    Xs = ((X - sc.mean) / sc.std).astype(np.float32)
    cols = [es.y_stop, es.y_final, es.remain]

    def seqs_for(part):
        m = es.part == part
        idx = np.where(m)[0]
        return [idx[s] for s in _sequences(es.uid[m], es.sample_idx[m], es.c[m])]

    train_seqs, calib_seqs = seqs_for("train"), seqs_for("calib")
    bce = nn.BCEWithLogitsLoss(reduction="none")
    hub = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(sc.net.parameters(), lr=lr, weight_decay=1e-4)

    def batch_loss(sb):
        x, y, m = _pad(sb, Xs, cols)
        o = sc.net(x)
        mf = m.float()
        loss = (bce(o[..., 0], y[..., 0]) + bce(o[..., 1], y[..., 1]) + 0.2 * hub(o[..., 2], y[..., 2])) * mf
        return loss.sum() / mf.sum()

    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        sc.net.train()
        order = rng.permutation(len(train_seqs))
        for i in range(0, len(order), batch):
            opt.zero_grad()
            loss = batch_loss([train_seqs[j] for j in order[i: i + batch]])
            loss.backward()
            nn.utils.clip_grad_norm_(sc.net.parameters(), 1.0)
            opt.step()
        sc.net.eval()
        with torch.no_grad():
            val = float(np.mean([float(batch_loss(calib_seqs[i: i + 1024])) for i in range(0, len(calib_seqs), 1024)]))
        epochs = epoch
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(sc.net.state_dict()), 0
        else:
            bad += 1
        if epoch == 1 or epoch % 5 == 0:
            log(f"    epoch {epoch:3d}  calib loss {val:.4f}")
        if bad >= patience:
            break
    sc.net.load_state_dict(best_state)
    cm = es.part == "calib"
    lg = sc.logits(X[cm], es.uid[cm], es.sample_idx[cm], es.c[cm])
    sc.temperature = {"stop": fit_temperature(lg[:, 0], es.y_stop[cm]),
                      "final": fit_temperature(lg[:, 1], es.y_final[cm])}
    info = {"epochs_run": epochs, "best_calib_loss": round(best, 5),
            "parameters": sum(p.numel() for p in sc.net.parameters()), "temperature": sc.temperature}
    return sc, info
