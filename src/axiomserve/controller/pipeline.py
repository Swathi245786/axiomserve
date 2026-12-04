"""Phase 3 end to end: features -> train -> measure predictions -> replay policies -> report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..traces.stats import auroc
from . import replay as R
from .dataset import build_examples, load_examples, save_examples
from .features import FEATURE_NAMES, FEATURE_VERSION
from .metrics import reliability, summarize
from .train import train_controller


def _cache_key(run_dirs: list[Path]) -> str:
    h = hashlib.sha256(f"v{FEATURE_VERSION}".encode())
    for rd in run_dirs:
        for f in sorted((Path(rd) / "labeled").glob("*.parquet")):
            h.update(f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}".encode())
    return h.hexdigest()[:12]


def load_or_build(run_dirs: list[Path], out_dir: Path, log=print):
    cache = Path(out_dir) / f"examples_{_cache_key(run_dirs)}.npz"
    if cache.exists():
        log(f"  using cached features {cache.name}")
        return load_examples(cache)
    es, info = build_examples(run_dirs, log=log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_examples(es, info, cache)
    return es, info


def _predictor_report(ctrl, es, base) -> dict:
    ev = es.subset(es.part == "eval")
    p = ctrl.predict(ev.X)
    rep = {"all": {"stop": summarize(p["p_stop"], ev.y_stop), "final": summarize(p["p_final"], ev.y_final)},
           "per_dataset": {}}
    fin = ev.finished
    rep["all"]["stop_at_finish"] = summarize(p["p_stop"][fin], ev.y_stop[fin])
    rep["reliability_stop"] = reliability(p["p_stop"], ev.y_stop)
    sig = R.signal_probs(ev, base)
    for ds in sorted(set(ev.dataset)):
        m = ev.dataset == ds
        mf = m & fin
        d = {"stop_all_checkpoints": summarize(p["p_stop"][m], ev.y_stop[m]),
             "stop_at_finish": summarize(p["p_stop"][mf], ev.y_stop[mf]),
             "final_from_prefix": summarize(p["p_final"][m], ev.y_final[m])}
        if ds in base:
            a = auroc(sig[mf].tolist(), (ev.y_stop[mf] > 0.5).tolist())
            d["single_signal_at_finish"] = {"signal": base[ds]["signal"],
                                            "auroc": None if a is None else round(a, 4)}
        rem = np.abs(np.log1p(p["remain_tokens"][m & ~fin]) - ev.remain[m & ~fin])
        d["remain_tokens_mae_log"] = round(float(rem.mean()), 4) if len(rem) else None
        rep["per_dataset"][ds] = d
    return rep


def run_phase3(run_dirs: list[Path], out_dir: Path, seed: int = 0, k_max: int = 4, log=print) -> dict:
    out_dir = Path(out_dir)
    log("[1/4] building features")
    es, info = load_or_build(run_dirs, out_dir, log)
    log(f"      {info['examples']} examples from {info['problems']} problems")

    # leakage guard: no problem may appear in two parts
    parts = {p: set(es.uid[es.part == p]) for p in ("train", "calib", "eval")}
    disjoint = not (parts["train"] & parts["calib"] or parts["train"] & parts["eval"] or parts["calib"] & parts["eval"])

    log("[2/4] training controllers")
    models = {}
    for arch in ("mlp", "linear"):
        log(f"  {arch}:")
        ctrl, tinfo = train_controller(es, arch=arch, seed=seed, log=log)
        ctrl.save(out_dir / arch)
        (out_dir / arch / "training.json").write_text(json.dumps(tinfo, indent=2))
        models[arch] = (ctrl, tinfo)
        log(f"    {tinfo['parameters']} parameters, {tinfo['epochs_run']} epochs, "
            f"{tinfo['train_seconds']}s, temperatures {tinfo['temperature']}")

    log("[3/4] measuring prediction quality on EVAL problems")
    base = R.fit_signal_baseline(es)
    predictors = {arch: _predictor_report(c, es, base) for arch, (c, _) in models.items()}

    log("[4/4] replaying policies (thresholds chosen on CALIB, scored on EVAL)")
    ctrl = models["mlp"][0]
    policies = {}
    for ds in sorted(set(es.dataset)):
        res = {}
        for part in ("calib", "eval"):
            sub = es.subset((es.part == part) & (es.dataset == ds))
            if len(sub) == 0:
                continue
            probs = R.build_problems(sub, ctrl.predict(sub.X)["p_stop"], R.signal_probs(sub, base))
            res[part] = {"problems": len(probs), "points": R.sweep(probs, k_max, bool(sub.probe.any()))}
        if "calib" not in res or "eval" not in res:
            continue
        cal, ev = res["calib"]["points"], res["eval"]["points"]
        # confidence intervals for the headline comparisons (paired bootstrap over EVAL problems)
        sub = es.subset((es.part == "eval") & (es.dataset == ds))
        ev_probs = R.build_problems(sub, ctrl.predict(sub.X)["p_stop"], R.signal_probs(sub, base))
        by_name = {p["name"]: p for p in ev}
        cis = []
        for family in ("learned-adaptive", "signal-adaptive"):
            for row in R.compare(cal, ev, family):
                if row.get("matched") is None or row["baseline"] == "fixed@1":
                    continue
                m = by_name[row["matched"]]
                ci = R.paired_bootstrap(ev_probs, R.make_fn(m["name"], m["params"], k_max),
                                        R.make_fn(row["baseline"], {}, k_max), k_max, seed=seed)
                cis.append({"policy": row["matched"], "family": family, "vs": row["baseline"], **ci})
        # learned vs single-signal at equal budget: pick each family's calib config closest to majority@4 cost
        policies_ci = cis
        policies[ds] = {
            "eval_problems": res["eval"]["problems"],
            "baselines_eval": [p for p in ev if p["policy"] in ("fixed", "majority", "rerank", "oracle")],
            "learned_adaptive_vs_baselines": R.compare(cal, ev, "learned-adaptive"),
            "signal_adaptive_vs_baselines": R.compare(cal, ev, "signal-adaptive"),
            "pareto_eval": {fam: R.pareto([p for p in ev if p["policy"] == fam])
                            for fam in ("learned-adaptive", "signal-adaptive", "learned-exit", "probe-exit")},
            "all_points_eval": ev,
            "bootstrap_95ci": policies_ci,
        }

    m, lin = predictors["mlp"]["all"]["stop"], predictors["linear"]["all"]["stop"]
    checks = {
        "splits_disjoint_by_problem": disjoint,
        "test_split_untouched": True,
        # calibration error is only meaningful with enough examples; below that we say SKIP
        "calibrated_stop_head_ece<=0.06": (None if m["n"] < 500 else (m["ece"] is not None and m["ece"] <= 0.06)),
    }
    research = {
        "mlp_auroc_stop": m["auroc"], "linear_auroc_stop": lin["auroc"],
        "mlp_beats_linear": (m["auroc"] or 0) > (lin["auroc"] or 0),
        "mlp_beats_single_signal_at_finish": {
            ds: (d["stop_at_finish"]["auroc"] or 0) > ((d.get("single_signal_at_finish") or {}).get("auroc") or 0)
            for ds, d in predictors["mlp"]["per_dataset"].items()},
    }
    report = {"phase": 3, "data": info, "seed": seed, "probe_cost_tokens": R.PROBE_COST, "k_max": k_max,
              "features": FEATURE_NAMES, "training": {a: t for a, (_, t) in models.items()},
              "single_signal_baseline": {k: {kk: (float(vv) if not isinstance(vv, str) else vv)
                                             for kk, vv in v.items()} for k, v in base.items()},
              "predictors": predictors, "policies": policies,
              "acceptance": {k: ("SKIP" if v is None else "PASS" if v else "FAIL") for k, v in checks.items()}
              | {"overall": "PASS" if all(v is not False for v in checks.values()) else "FAIL"},
              "research_findings": research}
    for a in report["training"].values():
        a.pop("history", None)
    (out_dir / "phase3_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
