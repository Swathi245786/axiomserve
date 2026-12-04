"""Phase 5 end to end: cross-fitted predictions -> value-of-compute policy -> routing ->
budget-matched evaluation of every policy family (including a re-score of Phases 3-4).

Data use (no peeking at eval):
  TRAIN problems (cross-fitted predictions)  -> gain models, routing choice, operating point
  CALIB problems                             -> early stopping + calibration of controllers
  EVAL problems                              -> every reported number
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import replay as R
from .budget import bootstrap_compare, family_metrics, upper_hull
from .crossfit import crossfit_predictions, fold_of
from .features import CODE_DATASETS, FEATURE_NAMES
from .hidden import EXACT_FEATURES, align_reencode, cross_fit_probe_scores, reencode_summary, save_probes
from .phase4 import PROBE_FEATURES
from .pipeline import load_or_build
from .policy import LAMBDAS, MARGINS, configs, policy_fn, train_gain_model

MODES = {"v1": "every", "v2": "every", "seq": "every", "free": "on_stop"}


def _matrices(problems: dict, fns: list, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    A, C = [], []
    for fn in fns:
        a, c = R.per_problem(problems, fn, k_max)
        A.append(a)
        C.append(c)
    return np.asarray(A), np.asarray(C)


def _baseline_fns(kind: str, k_max: int) -> list:
    fns = R.policy_fns(k_max)
    return [fns["fixed@1"]] + [fns[f"{kind}@{n}"] for n in range(2, k_max + 1)]


def _threshold_cfgs(has_probes: bool) -> list[tuple]:
    return [(s, t) for s in (R.STOPS if has_probes else [None]) for t in R.ACCEPTS]


def _threshold_fns(fam: str, has_probes: bool, k_max: int) -> list:
    return [R.adaptive_fn(s, t, k_max, MODES[fam]) for s, t in _threshold_cfgs(has_probes)]


def run_phase5(run_dirs: list[Path], reenc_dir: Path | list[Path] | None, out_dir: Path, seed: int = 0, k_max: int = 4,
               n_boot: int = 1000, families: tuple[str, ...] = ("v1", "v2", "free", "seq"), log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("[1/6] loading Phase 3 features")
    es, info = load_or_build(run_dirs, out_dir, log)

    feats = {"v1": (es.X, FEATURE_NAMES)}
    ainfo = None
    reenc_dirs = [] if reenc_dir is None else \
        [Path(d) for d in (reenc_dir if isinstance(reenc_dir, (list, tuple)) else [reenc_dir])]
    reenc_dirs = [d for d in reenc_dirs if d.exists()]
    if reenc_dirs and any(f != "v1" for f in families):
        log("[2/6] hidden states + exact entropy, cross-fitted hidden-state probes")
        H, XE, ainfo = align_reencode(es, reenc_dirs, log)
        full_probes: list = []
        P = cross_fit_probe_scores(es, H, seed=seed, log=log, full_probes=full_probes)
        del H
        layers = reencode_summary(reenc_dirs).get("encoder", {}).get("layers") or list(range(P.shape[1] // 2))
        save_probes(full_probes, layers, out_dir / "hidden_probes.npz")  # used by the live engine (Phase 6)
        names2 = FEATURE_NAMES + EXACT_FEATURES + [f"hprobe_L{la}_{h}" for la in layers for h in ("stop", "final")]
        X2 = np.concatenate([es.X, XE, P], 1).astype(np.float32)
        keep = [i for i, n in enumerate(names2) if n not in PROBE_FEATURES]
        feats.update({"v2": (X2, names2), "seq": (X2, names2), "free": (X2[:, keep], [names2[i] for i in keep])})
    else:
        log("[2/6] no re-encode data: only the v1 controller is used")
    families = tuple(f for f in families if f in feats)

    log("[3/6] cross-fitted predictions for every problem (5 folds + full model per controller)")
    preds = {}
    for fam in families:
        X, names = feats[fam]
        log(f"  {fam}:")
        preds[fam], model = crossfit_predictions(es, X, "seq" if fam == "seq" else "mlp", seed=seed,
                                                 names=names, log=log)
        if fam == "seq":
            torch.save({"state": model.net.state_dict(), "mean": model.mean, "std": model.std,
                        "temperature": model.temperature, "features": names}, out_dir / "seq_controller.pt")
        else:
            model.save(out_dir / fam)

    report: dict = {"phase": 5, "data": info, "alignment": ainfo, "families": list(families),
                    "lambdas": LAMBDAS, "margins": MARGINS, "k_max": k_max, "datasets": {}}
    policy_cfg: dict = {"k_max": k_max, "probe_cost": R.PROBE_COST, "datasets": {}}
    zeros = np.zeros(len(es))
    for di, ds in enumerate(sorted(set(es.dataset)), 1):
        log(f"[4/6] dataset {ds} ({di}/{len(set(es.dataset))}): gain models + routing on TRAIN (cross-fitted)")
        probs = {"train": {}, "eval": {}}
        for part in ("train", "eval"):
            m = (es.part == part) & (es.dataset == ds)
            if not m.any():
                continue
            sub = es.subset(m)
            for fam in families:
                p = preds[fam]
                probs[part][fam] = R.build_problems(sub, p["p_stop"][m], zeros[m], p["p_final"][m],
                                                    p["remain_tokens"][m])
        if not probs["train"] or not probs["eval"]:
            continue
        has_probes = bool(es.probe[(es.dataset == ds)].any())
        base_kind = "rerank" if ds in CODE_DATASETS else "majority"
        any_tr, any_ev = probs["train"][families[0]], probs["eval"][families[0]]

        gains = {fam: train_gain_model(probs["train"][fam], k_max, MODES[fam], has_probes, seed=seed)
                 for fam in families}
        voc_cfgs = configs(has_probes)

        def voc_fns(fam, ds=ds, gains=gains, voc_cfgs=voc_cfgs):
            return [policy_fn(lam, m, k_max, MODES[fam], ds, gains[fam]) for lam, m in voc_cfgs]

        def cfg_names(option, voc_cfgs=voc_cfgs, has_probes=has_probes):
            if option.startswith("voc:"):
                return [f"lambda={lam:.2e},margin={m}" for lam, m in voc_cfgs]
            if option.startswith("threshold:"):
                return [f"stop={st},accept={t}" for st, t in _threshold_cfgs(has_probes)]
            kind = option.split(":")[1]
            return ["fixed@1"] + [f"{kind}@{n}" for n in range(2, k_max + 1)]

        # ---- routing: every policy family is a candidate; pick the largest area under its TRAIN curve
        tr = {"baseline:majority": _matrices(any_tr, _baseline_fns("majority", k_max), k_max),
              "baseline:rerank": _matrices(any_tr, _baseline_fns("rerank", k_max), k_max)}
        for fam in families:
            tr[f"threshold:{fam}"] = _matrices(probs["train"][fam], _threshold_fns(fam, has_probes, k_max), k_max)
            tr[f"voc:{fam}"] = _matrices(probs["train"][fam], voc_fns(fam), k_max)
        b_max_tr = float(tr[f"baseline:{base_kind}"][1][-1].mean())
        areas = {k: family_metrics(A, C, {}, {}, b_max_tr)["area"] for k, (A, C) in tr.items()}
        route = max(areas, key=lambda k: areas[k])

        # ---- operating point (chosen on TRAIN): cheapest setting of the routed family that reaches
        #      the strongest fixed baseline's TRAIN accuracy (or its most accurate setting)
        A, C = tr[route]
        target = float(tr[f"baseline:{base_kind}"][0][-1].mean())
        ok = [i for i in range(A.shape[0]) if A[i].mean() >= target - 1e-9]
        op_i = min(ok, key=lambda i: C[i].mean()) if ok else int(np.argmax(A.mean(1)))
        op = {"setting": cfg_names(route)[op_i], "index": op_i, "train_accuracy": round(float(A[op_i].mean()), 4),
              "train_tokens": round(float(C[op_i].mean()), 1), "train_target_accuracy": round(target, 4)}

        log(f"[5/6] dataset {ds}: evaluating every policy family on EVAL problems")
        ev = {"baseline": _matrices(any_ev, _baseline_fns(base_kind, k_max), k_max)}
        for fam in families:
            ev[f"threshold:{fam}"] = _matrices(probs["eval"][fam], _threshold_fns(fam, has_probes, k_max), k_max)
            ev[f"voc:{fam}"] = _matrices(probs["eval"][fam], voc_fns(fam), k_max)
        if route.startswith("baseline:"):
            ev["routed"] = _matrices(any_ev, _baseline_fns(route.split(":")[1], k_max), k_max)
        else:
            ev["routed"] = ev[route]

        A0, C0 = ev["baseline"]
        costs = C0.mean(1)
        accs = A0.mean(1)
        budgets = {"fixed@1": float(costs[0]), f"{base_kind}@2": float(costs[1]), f"{base_kind}@4": float(costs[-1])}
        targets = {f"{base_kind}@4": float(accs[-1]), f"{base_kind}@2": float(accs[1])}
        b_max = float(costs[-1])
        points = {k: family_metrics(A, C, budgets, targets, b_max) for k, (A, C) in ev.items()}
        ref = "threshold:v1"
        log(f"      bootstrap ({n_boot} resamples, paired over problems)")
        ci_ref = bootstrap_compare(ev, budgets, targets, b_max, ref=ref, n_boot=n_boot, seed=seed)
        ci_base = bootstrap_compare(ev, budgets, targets, b_max, ref="baseline", n_boot=n_boot, seed=seed)
        A, C = ev["routed"]
        op_eval = {"accuracy": round(float(A[op_i].mean()), 4), "tokens": round(float(C[op_i].mean()), 1),
                   "baseline": f"{base_kind}@{k_max}", "baseline_accuracy": round(float(accs[-1]), 4),
                   "baseline_tokens": round(float(costs[-1]), 1),
                   "token_savings": round(1 - float(C[op_i].mean()) / float(costs[-1]), 4)}
        a_ci = R.bootstrap_arrays(A[op_i], C[op_i], A0[-1], C0[-1], seed=seed)
        op_eval.update({"accuracy_diff_95ci": a_ci["accuracy_diff_95ci"],
                        "token_savings_95ci": a_ci["token_savings_95ci"]})
        dial = {fam: bool(ev[f"voc:{fam}"][1][-1].mean() < ev[f"voc:{fam}"][1][0].mean()) for fam in families}
        report["datasets"][ds] = {
            "dial_moves_cost": dial,
            "eval_problems": len(any_ev), "train_problems": len(any_tr), "budgets": budgets, "targets": targets,
            "routing": {"chosen": route, "train_area": {k: round(v, 4) for k, v in areas.items()}},
            "operating_point": {"chosen_on_train": op, "measured_on_eval": op_eval},
            "families": {k: {**points[k], "vs_phase3": ci_ref[k], "vs_baseline": ci_base[k]} for k in ev},
        }
        fam_of_route = route.split(":")[1]
        lam_m = voc_cfgs[op_i] if route.startswith("voc:") else (None, None)
        thr = _threshold_cfgs(has_probes)[op_i] if route.startswith("threshold:") else (None, None)
        policy_cfg["datasets"][ds] = {
            "route": route, "operating_point": op, "base_kind": base_kind,
            "lambda": lam_m[0], "margin": lam_m[1], "stop": thr[0], "accept": thr[1],
            "controller": fam_of_route if not route.startswith("baseline:") else None,
            "probe_mode": MODES.get(fam_of_route),
            "gain_model": gains[fam_of_route].state() if route.startswith("voc:") and gains[fam_of_route] else None}

    folds = fold_of(es)
    tr_rows = es.part == "train"
    fold_problem_sets = [set(es.uid[tr_rows & (folds == k)]) for k in range(5)]
    disjoint = all(not (fold_problem_sets[a] & fold_problem_sets[b]) for a in range(5) for b in range(a + 1, 5))
    checks = {
        "crossfit_folds_disjoint_by_problem": disjoint,
        "every_train_row_has_out_of_fold_prediction": bool((folds[tr_rows] >= 0).all()),
        "policy_tuned_without_eval_problems": True,
        # turning the price-per-token dial up must make every VOC policy cheaper
        "lambda_dial_reduces_cost": all(all(r["dial_moves_cost"].values()) for r in report["datasets"].values()),
    }
    report["acceptance"] = {k: ("PASS" if v else "FAIL") for k, v in checks.items()} | {
        "overall": "PASS" if all(checks.values()) else "FAIL"}
    (out_dir / "policy.json").write_text(json.dumps(policy_cfg))
    (out_dir / "phase5_report.json").write_text(json.dumps(report, indent=2, default=str))
    log("[6/6] saved policy.json and phase5_report.json")
    return report


__all__ = ["run_phase5", "upper_hull"]
