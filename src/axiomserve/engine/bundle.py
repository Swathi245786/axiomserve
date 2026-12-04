"""Load the trained policy that Phase 5 saved, in a form the live engine can call quickly.

Phase 5 writes into its output folder:
    policy.json              per dataset: route (e.g. "voc:free"), operating point, gain model
    v1/ v2/ free/            MLP controllers (controller.json + model.pt)
    seq_controller.pt        the GRU sequence controller
    hidden_probes.npz        full-data hidden-state probes (needed by v2 / free / seq)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..controller.features import FEATURE_NAMES
from ..controller.hidden import EXACT_FEATURES

FAMILY_MODES = {"v1": "every", "v2": "every", "seq": "every", "free": "on_stop"}
BASELINES = ("fixed", "majority", "rerank")


# ----------------------------------------------------------------------------- gain model

class GainNP:
    """The Phase 5 gain model (13 -> 32 -> 1 MLP) from its saved state, numpy only."""

    def __init__(self, st: dict):
        self.w = [np.asarray(w, np.float32) for w in st["weights"]]
        self.mean = np.asarray(st["mean"], np.float32)
        self.std = np.asarray(st["std"], np.float32)

    def predict_one(self, x) -> float:
        w1, b1, w2, b2 = self.w
        h = ((np.asarray(x, np.float32) - self.mean) / self.std) @ w1.T + b1
        h = 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))
        return float((h @ w2.T + b2)[0])


# ----------------------------------------------------------------------------- controllers

class ControllerRuntime:
    """One trained controller. predict() takes, per branch, the list of feature dicts of all its
    checkpoints so far (the GRU needs the history; the MLPs use only the last one)."""

    def __init__(self, family: str, feature_names: list[str], mlp=None, seq=None):
        self.family = family
        self.feature_names = feature_names
        self.mlp, self.seq = mlp, seq
        self.needs_exact = any(n in EXACT_FEATURES for n in feature_names)
        self.needs_hidden = any(n.startswith("hprobe_") for n in feature_names)
        self.needs_history = seq is not None

    def _row(self, f: dict) -> list[float]:
        try:
            return [f[n] for n in self.feature_names]
        except KeyError as e:
            raise KeyError(f"controller {self.family} needs feature {e} that the engine did not compute") from None

    def predict(self, histories: list[list[dict]]) -> list[tuple[float, float, float]]:
        """-> [(p_stop, p_final, remain_tokens)] for the LAST checkpoint of each branch."""
        if not histories:
            return []
        if self.mlp is not None:
            X = np.asarray([self._row(h[-1]) for h in histories], np.float32)
            out = self.mlp.predict(X)
            return [(float(a), float(b), float(c)) for a, b, c in
                    zip(out["p_stop"], out["p_final"], out["remain_tokens"])]
        res = []
        for h in histories:  # causal GRU: run over the branch's checkpoints so far, read the last step
            X = np.asarray([self._row(f) for f in h], np.float32)
            n = len(h)
            pr = self.seq.predict(X, np.asarray(["b"] * n), np.zeros(n, np.int32), np.arange(n))
            res.append((float(pr["p_stop"][-1]), float(pr["p_final"][-1]), float(pr["remain_tokens"][-1])))
        return res


def load_controller(policy_dir: Path, family: str) -> ControllerRuntime:
    if family == "seq":
        import torch

        from ..controller.sequence import SequenceController

        st = torch.load(policy_dir / "seq_controller.pt", weights_only=False)
        hidden = st["state"]["gru.weight_hh_l0"].shape[1]
        sc = SequenceController(len(st["features"]), hidden)
        sc.net.load_state_dict(st["state"])
        sc.mean, sc.std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
        sc.temperature = st["temperature"]
        return ControllerRuntime("seq", list(st["features"]), seq=sc)
    from ..controller.model import Controller

    c = Controller.load(policy_dir / family)
    return ControllerRuntime(family, c.feature_names, mlp=c)


# ----------------------------------------------------------------------------- policy specs

@dataclass
class DatasetPolicy:
    """How one dataset's requests are served."""
    dataset: str
    kind: str                    # voc | threshold | fixed | majority | rerank
    family: str | None = None    # controller family (voc / threshold)
    probe_mode: str = "none"     # every | on_stop | none
    lam: float = 0.0             # VOC price per token
    margin: float | None = None  # VOC stopping margin (None = never stop an answer early)
    stop: float | None = None    # threshold policy: stop an answer when P(stop) >= stop
    accept: float = 1.0          # threshold policy: stop drawing when confidence >= accept
    n: int = 1                   # baselines: number of answers
    gain: GainNP | None = None
    base_kind: str = "majority"  # strongest fixed baseline for this dataset (majority / rerank)

    @property
    def uses_controller(self) -> bool:
        return self.kind in ("voc", "threshold")

    @property
    def has_stop_rule(self) -> bool:
        return (self.kind == "voc" and self.margin is not None) or (self.kind == "threshold" and self.stop is not None)

    def describe(self) -> str:
        if self.kind == "voc":
            return f"voc:{self.family}(lambda={self.lam:.2e},margin={self.margin})"
        if self.kind == "threshold":
            return f"threshold:{self.family}(stop={self.stop},accept={self.accept})"
        return "fixed@1" if self.kind == "fixed" else f"{self.kind}@{self.n}"


def _parse_setting(setting: str) -> dict:
    out = {}
    for k, v in re.findall(r"(\w+)=([^,]+)", setting):
        out[k] = None if v == "None" else float(v)
    return out


def dataset_policy(ds: str, cfg: dict, k_max: int) -> DatasetPolicy:
    route = cfg["route"]
    base_kind = cfg.get("base_kind") or ("majority" if ds in ("gsm8k", "math") else "rerank")
    setting = cfg["operating_point"]["setting"]
    kind, _, fam = route.partition(":")
    if kind == "baseline":
        m = re.match(r"(\w+)@(\d+)", setting)
        bk, n = (m.group(1), int(m.group(2))) if m else ("fixed", 1)
        return DatasetPolicy(ds, "fixed" if bk == "fixed" else bk, n=n, base_kind=base_kind)
    parsed = _parse_setting(setting)
    if kind == "voc":
        lam = cfg.get("lambda", parsed.get("lambda", 0.0))
        margin = cfg["margin"] if "margin" in cfg else parsed.get("margin")
        gain = GainNP(cfg["gain_model"]) if cfg.get("gain_model") else None
        return DatasetPolicy(ds, "voc", fam, FAMILY_MODES[fam], lam=float(lam or 0.0), margin=margin, gain=gain,
                             base_kind=base_kind)
    if kind == "threshold":
        stop = cfg["stop"] if "stop" in cfg else parsed.get("stop")
        accept = cfg.get("accept", parsed.get("accept", 1.0))
        return DatasetPolicy(ds, "threshold", fam, FAMILY_MODES[fam], stop=stop, accept=float(accept),
                             base_kind=base_kind)
    raise ValueError(f"unknown route {route}")


@dataclass
class Bundle:
    k_max: int
    probe_cost: int
    policies: dict[str, DatasetPolicy]
    controllers: dict[str, ControllerRuntime] = field(default_factory=dict)
    probe_layers: list[int] | None = None
    probes: list | None = None   # LinearProbe per layer slot
    source: str = ""

    def policy_for(self, dataset: str) -> DatasetPolicy:
        if dataset not in self.policies:
            raise KeyError(f"no policy for dataset {dataset!r}; trained for {sorted(self.policies)}")
        return self.policies[dataset]

    def with_mode(self, mode: str) -> Bundle:
        """Serving modes compared in the benchmark:
        axiom / axiom-static  the trained policy (the scheduler decides whether deadlines are used)
        fixed1                one answer per request, run to its end
        bestk                 k_max answers: majority vote (math) or rerank (code)"""
        if mode in ("axiom", "axiom-static"):
            return self
        pol = {}
        for ds, p in self.policies.items():
            if mode == "fixed1":
                pol[ds] = DatasetPolicy(ds, "fixed", n=1, base_kind=p.base_kind)
            elif mode == "bestk":
                pol[ds] = DatasetPolicy(ds, p.base_kind, n=self.k_max, base_kind=p.base_kind)
            else:
                raise ValueError(f"unknown mode {mode}")
        return replace(self, policies=pol)


def load_bundle(policy_dir: Path) -> Bundle:
    policy_dir = Path(policy_dir)
    f = policy_dir / "policy.json"
    if not f.exists():
        raise SystemExit(f"{f} not found - run `axiom train-policy` (Phase 5) first")
    cfg = json.loads(f.read_text())
    k_max = int(cfg["k_max"])
    policies = {ds: dataset_policy(ds, c, k_max) for ds, c in cfg["datasets"].items()}
    families = sorted({p.family for p in policies.values() if p.uses_controller})
    controllers = {fam: load_controller(policy_dir, fam) for fam in families}
    layers = probes = None
    if any(c.needs_hidden for c in controllers.values()):
        from ..controller.hidden import load_probes

        pf = policy_dir / "hidden_probes.npz"
        if not pf.exists():
            raise SystemExit(f"{pf} not found: the routed controllers use hidden-state probes. Re-run "
                             "`axiom train-policy` with this version of AxiomServe (it now saves them).")
        layers, probes = load_probes(pf)
    return Bundle(k_max, int(cfg.get("probe_cost", 8)), policies, controllers, layers, probes, str(policy_dir))


__all__ = ["Bundle", "ControllerRuntime", "DatasetPolicy", "GainNP", "load_bundle", "FEATURE_NAMES"]
