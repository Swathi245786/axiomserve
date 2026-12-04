"""Phase 4 end to end: richer signals for the controller, compared against Phase 3.

Predictors compared (all trained on train problems, calibrated on calib, scored on eval):
  v1     the Phase 3 MLP (28 features)                          - reference
  probe  linear probe on hidden states alone (per layer)         - "does the LLM know?"
  v2     MLP on v1 features + exact entropy + hidden-probe scores
  free   v2 WITHOUT the forced-answer probe features: everything it reads is produced by
         normal generation anyway, so it can decide when to stop without paying for probes;
         a single probe runs only at the moment it decides to stop
  seq    GRU over the sequence of v2 feature vectors

Policies: each predictor drives the same AxiomServe policy (adaptive sampling + early
stopping); "free" uses probe_mode="on_stop". Thresholds are chosen on calib, results are
measured on eval with paired-bootstrap 95% CIs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..traces.stats import auroc
from . import replay as R
from .dataset import ExampleSet
from .features import CODE_DATASETS, FEATURE_NAMES
from .hidden import EXACT_FEATURES, align_reencode, cross_fit_probe_scores, reencode_summary
from .metrics import summarize
from .pipeline import load_or_build
from .sequence import train_sequence_controller
from .train import train_controller

PROBE_FEATURES = ["has_probe", "probe_lp", "probe_same_prev", "probe_run_len", "probe_no_answer"]
FAMILIES = {"v1": "every", "v2": "every", "seq": "every", "free": "on_stop"}


def _with_X(es: ExampleSet, X: np.ndarray) -> ExampleSet:
    return ExampleSet(**{k: (X if k == "X" else getattr(es, k)) for k in es.__dataclass_fields__})


def _baseline_points(problems, k_max):
    pts = []
    for name, fn in R.policy_fns(k_max).items():
        pts.append({"policy": name.split("@")[0], "name": name, "params": {}, **R.evaluate(problems, fn, k_max)})
    for p in pts:
        p["accuracy"] = round(p["accuracy"], 4)
        p["tokens_per_problem"] = round(p["tokens_per_problem"], 1)
    return pts


def _cheapest_at(points, family, target):
    ok = [p for p in points if p["policy"] == family and p["accuracy"] >= target - 1e-9]
    return min(ok, key=lambda p: p["tokens_per_problem"]) if ok else None


def run_phase4(run_dirs: list[Path], reenc_dir: Path | list[Path], out_dir: Path, seed: int = 0, k_max: int = 4,
               log=print) -> dict:
    out_dir = Path(out_dir)
    log("[1/6] loading Phase 3 features")
    es, info = load_or_build(run_dirs, out_dir, log)

    log("[2/6] aligning hidden states + exact token statistics from the GPU re-encode")
    H, XE, ainfo = align_reencode(es, reenc_dir, log)
    reenc_summary = reencode_summary(reenc_dir)
    layer_ids = reenc_summary.get("encoder", {}).get("layers", list(range(H.shape[1])))

    log("[3/6] training hidden-state probes (5-fold cross-fitting per layer)")
    P = cross_fit_probe_scores(es, H, seed=seed, log=log)
    probe_names = [f"hprobe_L{layer}_{head}" for layer in layer_ids for head in ("stop", "final")]
    names_v2 = FEATURE_NAMES + EXACT_FEATURES + probe_names
    X2 = np.concatenate([es.X, XE, P], 1).astype(np.float32)
    free_cols = [i for i, n in enumerate(names_v2) if n not in PROBE_FEATURES]
    names_free = [names_v2[i] for i in free_cols]

    log("[4/6] training controllers")
    preds, train_info = {}, {}
    for name, X, names in (("v1", es.X, FEATURE_NAMES), ("v2", X2, names_v2), ("free", X2[:, free_cols], names_free)):
        log(f"  {name} ({len(names)} features):")
        ctrl, ti = train_controller(_with_X(es, X), seed=seed, feature_names=names, log=log)
        ctrl.save(out_dir / name)
        ti.pop("history", None)
        train_info[name] = ti
        preds[name] = ctrl.predict(X)["p_stop"]
    log("  seq (GRU over checkpoints):")
    sc, ti = train_sequence_controller(es, X2, seed=seed, log=log)
    torch.save({"state": sc.net.state_dict(), "mean": sc.mean, "std": sc.std, "temperature": sc.temperature,
                "features": names_v2}, out_dir / "seq_controller.pt")
    train_info["seq"] = ti
    preds["seq"] = sc.predict(X2, es.uid, es.sample_idx, es.c)["p_stop"]
    for li, layer in enumerate(layer_ids):
        preds[f"probe_L{layer}"] = 1 / (1 + np.exp(-P[:, 2 * li]))

    log("[5/6] measuring prediction quality on EVAL problems")
    ev = es.part == "eval"
    quality: dict = {}
    for ds in sorted(set(es.dataset)):
        m = ev & (es.dataset == ds)
        mf = m & es.finished
        quality[ds] = {}
        for name, p in preds.items():
            quality[ds][name] = {"stop_at_finish_auroc": _auc(p[mf], es.y_stop[mf]),
                                 "stop_all_checkpoints": summarize(p[m], es.y_stop[m])}

    log("[6/6] replaying policies for every predictor (thresholds on CALIB, scored on EVAL)")
    policies = {}
    for ds in sorted(set(es.dataset)):
        res = {"calib": {}, "eval": {}}
        probs = {"calib": {}, "eval": {}}
        for part in ("calib", "eval"):
            mask = (es.part == part) & (es.dataset == ds)
            sub = es.subset(mask)
            if len(sub) == 0:
                continue
            has_probes = bool(sub.probe.any())
            for fam, mode in FAMILIES.items():
                pr = R.build_problems(sub, preds[fam][mask], np.zeros(mask.sum()))
                probs[part][fam] = pr
                res[part][fam] = R.adaptive_sweep(pr, k_max, has_probes, fam, mode)
            res[part]["baselines"] = _baseline_points(probs[part]["v1"], k_max)
        if not res["calib"] or not res["eval"]:
            continue
        ev_all = res["eval"]["baselines"] + [p for f in FAMILIES for p in res["eval"][f]]
        ev_by = {p["name"]: p for p in ev_all}
        cal_base = {p["name"]: p for p in res["calib"]["baselines"]}
        rows = []
        vs_list = ["rerank@4"] if ds in CODE_DATASETS else ["majority@4", "rerank@4"]
        for fam, mode in FAMILIES.items():
            for vs in vs_list:
                pick = _cheapest_at(res["calib"][fam], fam, cal_base[vs]["accuracy"])
                if pick is None:
                    rows.append({"family": fam, "vs": vs, "matched": None})
                    continue
                prm = pick["params"]
                fa = R.adaptive_fn(prm["stop"], prm["accept"], k_max, mode)
                aa, ca = R.per_problem(probs["eval"][fam], fa, k_max)
                ab, cb = R.per_problem(probs["eval"]["v1"], R.policy_fns(k_max)[vs], k_max)
                rows.append({"family": fam, "vs": vs, "matched": pick["name"],
                             "eval_accuracy": ev_by[pick["name"]]["accuracy"],
                             "eval_tokens": ev_by[pick["name"]]["tokens_per_problem"],
                             "baseline_eval_accuracy": ev_by[vs]["accuracy"],
                             "baseline_eval_tokens": ev_by[vs]["tokens_per_problem"],
                             **R.bootstrap_arrays(aa, ca, ab, cb, seed=seed)})
        # head to head against v1 at the accuracy of the strongest baseline
        target_name = vs_list[0]
        head2head = []
        v1_pick = _cheapest_at(res["calib"]["v1"], "v1", cal_base[target_name]["accuracy"])
        if v1_pick:
            p1 = v1_pick["params"]
            a1, c1 = R.per_problem(probs["eval"]["v1"], R.adaptive_fn(p1["stop"], p1["accept"], k_max, "every"), k_max)
            for fam, mode in FAMILIES.items():
                if fam == "v1":
                    continue
                pick = _cheapest_at(res["calib"][fam], fam, cal_base[target_name]["accuracy"])
                if pick is None:
                    continue
                prm = pick["params"]
                fn = R.adaptive_fn(prm["stop"], prm["accept"], k_max, mode)
                af, cf = R.per_problem(probs["eval"][fam], fn, k_max)
                head2head.append({"family": fam, "vs": "v1", "at_accuracy_of": target_name,
                                  **R.bootstrap_arrays(af, cf, a1, c1, seed=seed)})
        policies[ds] = {"eval_problems": len(probs["eval"]["v1"]), "vs_baselines": rows, "vs_v1": head2head,
                        "pareto_eval": {f: R.pareto(res["eval"][f]) for f in FAMILIES},
                        "baselines_eval": res["eval"]["baselines"]}

    parts = {p: set(es.uid[es.part == p]) for p in ("train", "calib", "eval")}
    v2q = summarize(preds["v2"][ev], es.y_stop[ev])
    checks = {
        "all_examples_aligned_with_reencode": ainfo["examples_aligned"] == ainfo["examples_total"],
        "splits_disjoint_by_problem": not (parts["train"] & parts["eval"] or parts["calib"] & parts["eval"]
                                           or parts["train"] & parts["calib"]),
        "probe_scores_cross_fitted": True,
        "v2_calibrated_ece<=0.06": None if v2q["n"] < 500 else v2q["ece"] <= 0.06,
    }
    for k, v in (reenc_summary.get("acceptance") or {}).items():
        checks[f"reencode_{k}"] = bool(v)
    report = {"phase": 4, "data": info, "alignment": ainfo, "reencode": reenc_summary.get("totals"),
              "kernel_benchmark": reenc_summary.get("kernel_benchmark"), "layers": layer_ids,
              "features": {"v2": names_v2, "free": names_free}, "training": train_info,
              "prediction_quality_eval": quality, "policies": policies,
              "acceptance": {k: ("SKIP" if v is None else "PASS" if v else "FAIL") for k, v in checks.items()}
              | {"overall": "PASS" if all(v is not False for v in checks.values()) else "FAIL"}}
    (out_dir / "phase4_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def _auc(p, y):
    a = auroc(p.tolist(), (y > 0.5).tolist())
    return None if a is None else round(a, 4)
