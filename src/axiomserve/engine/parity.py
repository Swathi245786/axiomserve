"""Replay parity: does the LIVE engine make exactly the decisions the OFFLINE evaluation assumed?

Two completely separate code paths are run on the same recorded answers:

  OFFLINE  Phase 3 feature table (candidate_examples) + Phase 4 re-encode alignment, controller
           predictions on whole tables, then controller/policy.py:run_policy (or the threshold /
           baseline replays) with candidates in rotation order r.
  LIVE     the Phase 6 engine: features built token by token as the answer is "written",
           checkpoint by checkpoint, decisions taken by the request state machine, batched with
           other requests, served by the replay backend.

For every (problem, rotation) the two must agree on the correctness of the returned answer and the
token cost. A mismatch means the live system would NOT reproduce the Phase 5 results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..controller import replay as R
from ..controller.features import FEATURE_NAMES
from ..controller.hidden import EXACT_FEATURES, align_reencode
from ..controller.pipeline import load_or_build
from ..controller.policy import run_policy
from .backends import ReplayBackend
from .bundle import Bundle
from .core import Engine, SchedulerConfig, run_until_idle


def offline_features(es, bundle: Bundle, reenc_dirs, log=print) -> dict[str, np.ndarray]:
    """name -> column, for every feature any loaded controller needs (eval rows only)."""
    cols = {n: es.X[:, i] for i, n in enumerate(FEATURE_NAMES)}
    if any(c.needs_exact or c.needs_hidden for c in bundle.controllers.values()):
        H, XE, info = align_reencode(es, reenc_dirs, log=log)
        if info.get("missing_examples"):
            log(f"  warning: {info['missing_examples']} examples have no re-encode data")
        cols.update({n: XE[:, i] for i, n in enumerate(EXACT_FEATURES)})
        idx = np.arange(len(es))
        for slot, (la, pr) in enumerate(zip(bundle.probe_layers or [], bundle.probes or [])):
            lg = pr.logits(H[:, slot], idx)
            cols[f"hprobe_L{la}_stop"], cols[f"hprobe_L{la}_final"] = lg[:, 0], lg[:, 1]
    return cols


def offline_results(es, bundle: Bundle, cols: dict, rotations: int, preds_out: dict | None = None):
    out = {}
    for ds in sorted(set(es.dataset)):
        m = es.dataset == ds
        sub = es.subset(m)
        spec = bundle.policy_for(ds)
        if spec.uses_controller:
            ctrl = bundle.controllers[spec.family]
            X = np.stack([cols[n][m] for n in ctrl.feature_names], 1).astype(np.float32)
            if ctrl.mlp is not None:
                pr = ctrl.mlp.predict(X)
            else:
                pr = ctrl.seq.predict(X, sub.uid, sub.sample_idx, sub.c)
            probs = R.build_problems(sub, pr["p_stop"], np.zeros(len(sub)), pr["p_final"], pr["remain_tokens"])
            if preds_out is not None:
                for i in range(len(sub)):
                    preds_out[(str(sub.uid[i]), int(sub.sample_idx[i]), int(sub.c[i]))] = (
                        float(pr["p_stop"][i]), float(pr["p_final"][i]), float(pr["remain_tokens"][i]))
        else:
            z = np.zeros(len(sub))
            probs = R.build_problems(sub, z, z, z, z)
        k_max = bundle.k_max
        if spec.kind == "voc":
            def fn(c, spec=spec, k_max=k_max):
                return run_policy(c, spec.lam, spec.margin, k_max, spec.probe_mode, spec.dataset, spec.gain)
        elif spec.kind == "threshold":
            fn = R.adaptive_fn(spec.stop, spec.accept, k_max, spec.probe_mode)
        else:
            fn = R.policy_fns(k_max)["fixed@1" if spec.kind == "fixed" else f"{spec.kind}@{spec.n}"]
        for uid, pr_ in probs.items():
            cands = pr_["cands"]
            for r in range(min(rotations, len(cands))):
                ok, cost = fn(cands[r:] + cands[:r])
                out[(uid, r)] = (bool(ok), float(cost))
    return out


def live_results(backend: ReplayBackend, bundle: Bundle, uids: list[str], meta: dict, rotations: int,
                 max_batch: int = 64, preds_out: dict | None = None):
    eng = Engine(backend, bundle, SchedulerConfig(max_batch=max_batch, deadline_aware=False))
    if preds_out is not None:
        eng.predictions = preds_out
    reqs = {}
    for uid in uids:
        for r in range(min(rotations, len(backend.samples[uid]))):
            reqs[(uid, r)] = eng.submit(uid, meta[uid]["dataset"], meta[uid]["task"], [], rotation=r)
    run_until_idle(eng)
    return {k: (bool(q.correct), float(q.tokens)) for k, q in reqs.items()}


def run_parity(run_dirs: list[Path], reenc_dirs: list[Path] | None, bundle: Bundle, policy_dir: Path,
               max_problems: int = 300, rotations: int = 4, seed: int = 0, parts=("eval",), log=print) -> dict:
    log("[1/4] offline feature table (Phase 3 cache)")
    es, _ = load_or_build(run_dirs, policy_dir, log)
    es = es.subset(np.isin(es.part, list(parts)))
    rng = np.random.default_rng(seed)
    picked = []
    for ds in sorted(set(es.dataset)):  # the same number of problems from every dataset
        u = sorted(set(es.uid[es.dataset == ds]))
        picked += list(rng.choice(u, size=min(max_problems, len(u)), replace=False))
    es = es.subset(np.isin(es.uid, picked))
    meta = {}
    for i in range(len(es)):
        meta.setdefault(str(es.uid[i]), {"dataset": str(es.dataset[i]), "task": "code" if es.X[i, 3] > 0.5 else "math"})
    log(f"[2/4] offline decisions: {len(meta)} problems ({'/'.join(parts)}) x {rotations} rotations")
    cols = offline_features(es, bundle, reenc_dirs, log=lambda *_: None)
    off_pred, live_pred = {}, {}
    off = offline_results(es, bundle, cols, rotations, off_pred)
    log("[3/4] live engine on the same recorded answers")
    backend = ReplayBackend(run_dirs, set(meta), reenc_dirs, log=log)
    live = live_results(backend, bundle, sorted(meta), meta, rotations, preds_out=live_pred)
    log("[4/4] comparing")
    per_ds: dict[str, dict] = {}
    mism = []
    for k, (ok, cost) in off.items():
        ds = meta[k[0]]["dataset"]
        d = per_ds.setdefault(ds, {"cases": 0, "same_correct": 0, "same_cost": 0, "offline_acc": 0.0, "live_acc": 0.0,
                                   "offline_tokens": 0.0, "live_tokens": 0.0})
        lok, lcost = live[k]
        d["cases"] += 1
        d["same_correct"] += ok == lok
        d["same_cost"] += abs(cost - lcost) < 1e-6
        d["offline_acc"] += ok
        d["live_acc"] += lok
        d["offline_tokens"] += cost
        d["live_tokens"] += lcost
        if ok != lok or abs(cost - lcost) > 1e-6:
            mism.append({"uid": k[0], "rotation": k[1], "offline": [ok, cost], "live": [lok, lcost]})
    for d in per_ds.values():
        n = d["cases"]
        for k in ("offline_acc", "live_acc", "offline_tokens", "live_tokens"):
            d[k] = round(d[k] / n, 4)
        d["policy"] = None
    for ds in per_ds:
        per_ds[ds]["policy"] = bundle.policy_for(ds).describe()
    # controller outputs at every checkpoint the live engine evaluated must equal the offline ones
    diffs = []
    for k, pr in live_pred.items():
        if k in off_pred:
            diffs.append(max(abs(a - b) / (1.0 if i < 2 else max(1.0, abs(b))) for i, (a, b) in
                             enumerate(zip(pr, off_pred[k]))))
    max_diff = max(diffs) if diffs else 0.0
    missing = sum(1 for k in live_pred if k not in off_pred)
    total = sum(d["cases"] for d in per_ds.values())
    agree = total - len(mism)
    return {"cases": total, "agree": agree, "agreement": round(agree / max(total, 1), 6), "datasets": per_ds,
            "mismatches": mism[:20],
            "controller_outputs": {"compared": len(diffs), "max_abs_diff": max_diff, "not_in_offline_table": missing},
            "acceptance": {"decisions_equal": "PASS" if agree / max(total, 1) >= 0.999 else "FAIL",
                           "controller_outputs_equal": "PASS" if (max_diff < 1e-4 and missing == 0) else "FAIL"}}
