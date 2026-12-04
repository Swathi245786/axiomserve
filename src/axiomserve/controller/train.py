"""Train the controller.

1. Standardize features with the TRAIN mean/std (never peek at calib/eval statistics).
2. Minimise  BCE(stop) + BCE(final) + 0.2 * SmoothL1(remain)  with AdamW, mini-batches.
3. After every epoch measure the loss on CALIB; keep the best weights; stop when it has
   not improved for `patience` epochs (early stopping = protection against overfitting).
4. Fit calibration temperatures on CALIB.
5. All reported numbers come from EVAL, which played no part in 1-4.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .dataset import ExampleSet
from .features import FEATURE_NAMES
from .metrics import fit_temperature
from .model import Controller, ControllerNet

DEFAULTS = {"arch": "mlp", "hidden": 64, "dropout": 0.1, "lr": 3e-3, "weight_decay": 1e-4,
            "batch_size": 512, "max_epochs": 60, "patience": 6, "seed": 0, "remain_weight": 0.2}


def _tensors(es: ExampleSet, ctrl: Controller):
    return (ctrl._x(es.X), torch.from_numpy(es.y_stop), torch.from_numpy(es.y_final),
            torch.from_numpy(es.remain))


# a linear model has few parameters and a convex loss: it can take bigger, longer steps
LINEAR_DEFAULTS = {"lr": 2e-2, "max_epochs": 300, "patience": 10}


def train_controller(es: ExampleSet, log=print, feature_names: list[str] | None = None,
                     **overrides) -> tuple[Controller, dict]:
    cfg = DEFAULTS | (LINEAR_DEFAULTS if overrides.get("arch") == "linear" else {}) | overrides
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    train, calib = es.subset(es.part == "train"), es.subset(es.part == "calib")
    if len(train) == 0 or len(calib) == 0:
        raise SystemExit("need both train and calib examples")

    mean = train.X.mean(0)
    std = train.X.std(0)
    std[std < 1e-6] = 1.0  # constant features (e.g. a dataset absent from this run)
    net = ControllerNet(es.X.shape[1], cfg["hidden"], cfg["dropout"], cfg["arch"])
    ctrl = Controller(net, mean, std, feature_names or FEATURE_NAMES, cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()

    Xt, St, Ft, Rt = _tensors(train, ctrl)
    Xc, Sc, Fc, Rc = _tensors(calib, ctrl)

    def loss_on(X, S, F, R):
        o = net(X)
        return bce(o["stop"], S) + bce(o["final"], F) + cfg["remain_weight"] * huber(o["remain"], R)

    best, best_state, bad, history = float("inf"), None, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        net.train()
        order = torch.from_numpy(rng.permutation(len(train)))
        total = 0.0
        for i in range(0, len(order), cfg["batch_size"]):
            idx = order[i: i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_on(Xt[idx], St[idx], Ft[idx], Rt[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        net.eval()
        with torch.no_grad():
            val = float(loss_on(Xc, Sc, Fc, Rc))
        history.append({"epoch": epoch, "train_loss": round(total / len(train), 5), "calib_loss": round(val, 5)})
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        if epoch == 1 or epoch % (5 if cfg["arch"] == "mlp" else 25) == 0:
            log(f"    epoch {epoch:3d}  train loss {total / len(train):.4f}  calib loss {val:.4f}")
        if bad >= cfg["patience"]:
            break
    net.load_state_dict(best_state)

    lg = ctrl.logits(calib.X)
    ctrl.temperature = {"stop": fit_temperature(lg["stop"], calib.y_stop),
                        "final": fit_temperature(lg["final"], calib.y_final)}
    info = {"epochs_run": len(history), "best_calib_loss": round(best, 5),
            "train_seconds": round(time.perf_counter() - t0, 1), "parameters": ctrl.n_parameters(),
            "temperature": ctrl.temperature, "history": history}
    return ctrl, info
