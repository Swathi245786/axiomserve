"""The learned controller: a multi-task neural network (PyTorch).

    features (28 numbers)
        -> standardize (subtract train mean, divide by train std)
        -> shared trunk: Linear -> GELU -> Dropout -> Linear -> GELU
        -> three heads:
             stop head    P(correct if we stop now)        sigmoid
             final head   P(correct if we let it finish)   sigmoid
             remain head  log(1 + tokens still to go)      regression

Why one network with three heads ("multi-task")? The three questions share the same
evidence (how confident / stable the model looks), so a shared trunk learns one good
representation and each head specialises. The difference final - stop is the predicted
GAIN from thinking longer; remain is its predicted COST. Together: value of compute.

Calibration: neural networks are often over-confident. After training we fit one
"temperature" T per probability head on held-out data: p = sigmoid(logit / T). This keeps
the ranking identical but makes "0.8" really mean "right 80% of the time", which matters
because the serving policy compares these probabilities against thresholds.

`arch="linear"` builds the same thing without hidden layers (logistic regression): the
learned-but-simple baseline the MLP has to beat.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """1/(1+e^-z) without overflow warnings for very confident logits."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))

class ControllerNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.1, arch: str = "mlp"):
        super().__init__()
        self.arch = arch
        if arch == "mlp":
            self.trunk = nn.Sequential(
                nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.GELU(),
            )
            width = hidden
        elif arch == "linear":
            self.trunk = nn.Identity()
            width = n_features
        else:
            raise ValueError(arch)
        self.stop = nn.Linear(width, 1)
        self.final = nn.Linear(width, 1)
        self.remain = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x)
        return {"stop": self.stop(h).squeeze(-1), "final": self.final(h).squeeze(-1),
                "remain": self.remain(h).squeeze(-1)}


class Controller:
    """Network + feature standardizer + calibration temperatures, saved together."""

    def __init__(self, net: ControllerNet, mean: np.ndarray, std: np.ndarray, feature_names: list[str],
                 config: dict):
        self.net = net
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.feature_names = feature_names
        self.config = config
        self.temperature = {"stop": 1.0, "final": 1.0}

    def _x(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))

    @torch.no_grad()
    def logits(self, X: np.ndarray, batch: int = 65536) -> dict[str, np.ndarray]:
        self.net.eval()
        outs: dict[str, list] = {"stop": [], "final": [], "remain": []}
        for i in range(0, len(X), batch):
            o = self.net(self._x(X[i: i + batch]))
            for k in outs:
                outs[k].append(o[k].numpy())
        return {k: np.concatenate(v) if v else np.zeros(0, np.float32) for k, v in outs.items()}

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        lg = self.logits(X)
        return {
            "p_stop": _sigmoid(lg["stop"] / self.temperature["stop"]),
            "p_final": _sigmoid(lg["final"] / self.temperature["final"]),
            "remain_tokens": np.expm1(np.clip(lg["remain"], 0, 12)),
        }

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out_dir / "model.pt")
        (out_dir / "controller.json").write_text(json.dumps({
            "feature_names": self.feature_names, "mean": self.mean.tolist(), "std": self.std.tolist(),
            "temperature": self.temperature, "config": self.config,
        }, indent=2))

    @classmethod
    def load(cls, out_dir: Path) -> Controller:
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "controller.json").read_text())
        cfg = meta["config"]
        net = ControllerNet(len(meta["feature_names"]), cfg["hidden"], cfg["dropout"], cfg["arch"])
        net.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True))
        c = cls(net, np.asarray(meta["mean"]), np.asarray(meta["std"]), meta["feature_names"], cfg)
        c.temperature = meta["temperature"]
        return c

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())
