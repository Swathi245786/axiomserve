"""Phase 7: the final held-out evaluation on the TEST split.

Nothing in here chooses anything. Every model, threshold, lambda and scheduler knob was fixed on
train/val problems in Phases 3-6 (models/policy_v1b + scheduler.json). The test traces were
collected once, with the same settings as the training runs, and are only READ here.

OFFLINE ("quality vs cost", no deadlines) - `axiom eval-test`
  Every method answers every test problem, replayed from the recorded test traces through the
  SAME live engine that serves requests (Phase 6 proved engine == offline replay), K rotations
  each (rotation r starts from recorded answer r). Per dataset we report accuracy and tokens per
  problem with 95% bootstrap CIs over problems, and paired differences against two references:
  the strongest fixed method (majority@4 for math, rerank@4 for code) and fixed@1.

  arms
    fixed@1, majority@2..4 / rerank@2..4     classic test-time compute
    budget@B                                 one answer cut at B tokens (math: forced answer at B,
                                             code: an unfinished program fails)
    oracle                                   knows the labels: cheapest correct checkpoint (bound)
    axiom                                    the deployed policy (as chosen on train)
    axiom x lambda/10 ... x10                the deployed policy's price dial -> its Pareto curve
  ablations (each changes ONE thing of the deployed policy)
    -calibration      controller temperatures reset to 1 (raw network probabilities)
    -early-stop       never stop an answer early (margin = None); only the draw decision is learned
    -branching        one answer per request (k_max = 1); only early stopping is learned
    -gain-model       threshold policy on the same controller instead of the bandit gain model
    features          threshold curves of each controller family: v1 (token log-probs only),
                      v2 (+ hidden states), free (probe-free), seq (GRU over the trajectory)

  HumanEval has no training data: it is served with the MBPP policy (a transfer test).

SERVING (goodput under deadlines) - `axiom serve-study`
  The Phase 6 benchmark on test problems with the measured T4 cost model, several workload seeds
  (CIs over seeds), longer deadlines (SLO x 1, 2, 4) and a KV-limited run (preemption rules).
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .backends import ReplayBackend, Step
from .bundle import Bundle, DatasetPolicy, load_controller
from .core import Engine, SchedulerConfig, run_until_idle

MATH = ("gsm8k", "math")
LAMBDA_SCALES = (0.1, 0.3, 1.0, 3.0, 10.0)
ACCEPTS = (0.2, 0.35, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
BUDGETS = (128, 256, 512, 1024)
FAMILIES = ("v1", "v2", "free", "seq")


# ----------------------------------------------------------------------------- problems

def held_out_problems(backend: ReplayBackend) -> list[dict]:
    out = []
    for uid, samples in sorted(backend.samples.items()):
        r = backend.rows[(uid, samples[0])]
        ds = r["dataset"]
        out.append({"uid": uid, "dataset": ds, "task": r["task"], "n_samples": len(samples),
                    "serve_as": "mbpp" if ds == "humaneval" else ds})
    return out


def base_kind(ds: str) -> str:
    return "majority" if ds in MATH else "rerank"


# ----------------------------------------------------------------------------- bundle variants

def _ensure_controllers(b: Bundle, policy_dir: Path) -> Bundle:
    ctrls = dict(b.controllers)
    for p in b.policies.values():
        if p.uses_controller and p.family not in ctrls:
            ctrls[p.family] = load_controller(Path(policy_dir), p.family)
    layers, probes = b.probe_layers, b.probes
    if probes is None and any(c.needs_hidden for c in ctrls.values()):
        from ..controller.hidden import load_probes

        layers, probes = load_probes(Path(policy_dir) / "hidden_probes.npz")
    return replace(b, controllers=ctrls, probe_layers=layers, probes=probes)


def variant(b: Bundle, policy_dir: Path, fn, k_max: int | None = None) -> Bundle:
    """fn(dataset, deployed DatasetPolicy) -> DatasetPolicy for this arm."""
    nb = replace(b, policies={ds: fn(ds, p) for ds, p in b.policies.items()},
                 k_max=b.k_max if k_max is None else k_max)
    return _ensure_controllers(nb, policy_dir)


def uncalibrated(b: Bundle) -> Bundle:
    ctrls = {}
    for fam, c in b.controllers.items():
        c2 = copy.copy(c)
        if c.mlp is not None:
            c2.mlp = copy.copy(c.mlp)
            c2.mlp.temperature = {"stop": 1.0, "final": 1.0}
        if c.seq is not None:
            c2.seq = copy.copy(c.seq)
            c2.seq.temperature = {"stop": 1.0, "final": 1.0}
        ctrls[fam] = c2
    return replace(b, controllers=ctrls)


def family_available(policy_dir: Path, fam: str) -> bool:
    d = Path(policy_dir)
    return (d / "seq_controller.pt").exists() if fam == "seq" else (d / fam / "controller.json").exists()


def engine_arms(b: Bundle, policy_dir: Path, families=FAMILIES, lambda_scales=LAMBDA_SCALES,
                accepts=ACCEPTS) -> dict[str, tuple[Bundle, str]]:
    """name -> (bundle, group). Groups: reference | axiom | ablation | features."""
    arms: dict[str, tuple[Bundle, str]] = {}

    def fixed(kind, n):
        return lambda ds, p: DatasetPolicy(ds, "fixed" if kind == "fixed" else
                                           (base_kind(ds) if kind == "best" else kind), n=n, base_kind=p.base_kind)
    arms["fixed@1"] = (variant(b, policy_dir, fixed("fixed", 1)), "reference")
    for n in range(2, b.k_max + 1):
        arms[f"best@{n}"] = (variant(b, policy_dir, fixed("best", n)), "reference")
    arms["axiom"] = (b, "axiom")
    for s in lambda_scales:
        if s != 1.0:
            arms[f"axiom lambda x{s:g}"] = (variant(b, policy_dir, lambda ds, p, s=s: replace(p, lam=p.lam * s)),
                                            "axiom")
    arms["-calibration"] = (uncalibrated(b), "ablation")
    arms["-early-stop"] = (variant(b, policy_dir, lambda ds, p: replace(p, margin=None)), "ablation")
    arms["-branching"] = (variant(b, policy_dir, lambda ds, p: p, k_max=1), "ablation")
    for a in accepts:
        arms[f"-gain-model accept={a:g}"] = (variant(b, policy_dir, lambda ds, p, a=a: DatasetPolicy(
            ds, "threshold", p.family, p.probe_mode, stop=None, accept=a, base_kind=p.base_kind)), "ablation")
    from .bundle import FAMILY_MODES

    for fam in [f for f in families if family_available(policy_dir, f)]:
        for a in accepts:
            arms[f"features {fam} accept={a:g}"] = (variant(b, policy_dir, lambda ds, p, f=fam, a=a: DatasetPolicy(
                ds, "threshold", f, FAMILY_MODES[f], stop=None, accept=a, base_kind=p.base_kind)), "features")
    return arms


# ----------------------------------------------------------------------------- running arms

def run_engine_arm(backend: ReplayBackend, bundle: Bundle, problems: list[dict], rotations: int,
                   max_batch: int = 256) -> dict[str, list[float]]:
    """-> uid: [accuracy averaged over rotations, tokens averaged over rotations]."""
    eng = Engine(backend, bundle, SchedulerConfig(max_batch=max_batch, deadline_aware=False))
    reqs = []
    for p in problems:
        for r in range(min(rotations, p["n_samples"])):
            reqs.append((p["uid"], eng.submit(p["uid"], p["serve_as"], p["task"], [], rotation=r)))
    run_until_idle(eng)
    acc: dict[str, list] = {}
    for uid, q in reqs:
        acc.setdefault(uid, []).append((bool(q.correct), float(q.tokens)))
    return {u: [float(np.mean([c for c, _ in v])), float(np.mean([t for _, t in v]))] for u, v in acc.items()}


def _trace_view(backend: ReplayBackend, uid: str, j: int) -> dict:
    r = backend.rows[(uid, j)]
    return {"n": int(r["n_tokens"]), "correct": bool(r["correct"]),
            "eos": r["finish_reason"] != "length",
            "probes": {int(c): bool(y) for c, y in zip(r["probe_positions"] or [], r["probe_correct"] or [])}}


def budget_arm(backend: ReplayBackend, problems: list[dict], B: int, rotations: int, probe_cost: int = 8):
    out = {}
    for p in problems:
        res = []
        for j in backend.samples[p["uid"]][:rotations]:
            t = _trace_view(backend, p["uid"], j)
            if t["n"] <= B:
                res.append((t["correct"], t["n"]))
            elif p["task"] == "math" and B in t["probes"]:
                res.append((t["probes"][B], B + probe_cost))
            else:
                res.append((False, B))
        out[p["uid"]] = [float(np.mean([c for c, _ in res])), float(np.mean([n for _, n in res]))]
    return out


def oracle_arm(backend: ReplayBackend, problems: list[dict]):
    """Cheapest correct stopping point over all recorded answers (the same bound as Phase 3-5)."""
    out = {}
    for p in problems:
        best, first_n = None, None
        for j in backend.samples[p["uid"]]:
            t = _trace_view(backend, p["uid"], j)
            first_n = t["n"] if first_n is None else first_n
            cands = [c for c, y in t["probes"].items() if y and c < t["n"]] + ([t["n"]] if t["correct"] else [])
            if cands and (best is None or min(cands) < best):
                best = min(cands)
        out[p["uid"]] = [float(best is not None), float(best if best is not None else first_n)]
    return out


# ----------------------------------------------------------------------------- statistics

def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _ci(x: np.ndarray) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def summarize(results: dict[str, dict], problems: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """results: arm -> uid -> [acc, tokens]. Per dataset, per arm: means, CIs, paired diffs."""
    out = {}
    for ds in sorted({p["dataset"] for p in problems}):
        uids = [p["uid"] for p in problems if p["dataset"] == ds]
        idx = _boot_idx(len(uids), n_boot, seed)
        arrs = {a: (np.asarray([r[u][0] for u in uids]), np.asarray([r[u][1] for u in uids]))
                for a, r in results.items() if all(u in r for u in uids)}
        ref_best = arrs.get(f"best@{max(int(a.split('@')[1]) for a in arrs if a.startswith('best@'))}") \
            if any(a.startswith("best@") for a in arrs) else None
        ref_one = arrs.get("fixed@1")
        d = {"problems": len(uids), "reference_best": f"{base_kind(ds)}@4", "arms": {}}
        for a, (acc, tok) in arrs.items():
            ba, bt = acc[idx].mean(1), tok[idx].mean(1)
            row = {"accuracy": round(float(acc.mean()), 4), "accuracy_ci": _ci(ba),
                   "tokens": round(float(tok.mean()), 1), "tokens_ci": _ci(bt)}
            for name, ref in (("best", ref_best), ("fixed1", ref_one)):
                if ref is None:
                    continue
                da = acc[idx].mean(1) - ref[0][idx].mean(1)
                saving = 1 - tok[idx].mean(1) / np.maximum(ref[1][idx].mean(1), 1e-9)
                row[f"acc_diff_vs_{name}"] = round(float(acc.mean() - ref[0].mean()), 4)
                row[f"acc_diff_vs_{name}_ci"] = _ci(da)
                row[f"token_saving_vs_{name}"] = round(float(1 - tok.mean() / max(ref[1].mean(), 1e-9)), 4)
                row[f"token_saving_vs_{name}_ci"] = _ci(saving)
            d["arms"][a] = row
        out[ds] = d
    return out


def matched_budget(summary: dict, curves: dict[str, list[str]]) -> dict:
    """Upper hull of each curve (family of arms): accuracy at the deployed policy's token cost, and the
    tokens each curve needs to reach the reference accuracy (majority@4 / rerank@4).

    Only MEASURED operating points count: if a curve's cheapest point costs more than the deployed policy,
    its accuracy at that cost is None ("cannot run that cheaply"), never a line drawn toward (0, 0)."""
    from ..controller.budget import acc_at, tokens_at, upper_hull

    out = {}
    for ds, d in summary.items():
        arms = d["arms"]
        if "axiom" not in arms:
            continue
        b_dep = arms["axiom"]["tokens"]
        target = arms.get("best@4", {}).get("accuracy")
        res = {}
        for name, members in curves.items():
            pts = [(arms[a]["tokens"], arms[a]["accuracy"]) for a in members if a in arms]
            if not pts:
                continue
            h = upper_hull(np.asarray([x for x, _ in pts]), np.asarray([y for _, y in pts]))
            cheapest = min(x for x, _ in pts)
            res[name] = {"cheapest_tokens": round(cheapest, 1),
                         "acc_at_axiom_tokens": None if b_dep < cheapest - 1e-9 else round(acc_at(h, b_dep), 4),
                         "tokens_to_reach_best4": None if target is None else
                         (None if np.isnan(tokens_at(h, target)) else round(tokens_at(h, target), 1))}
        out[ds] = {"axiom_tokens": b_dep, "best4_accuracy": target, "curves": res}
    return out


def curve_members(arm_names: list[str]) -> dict[str, list[str]]:
    c = {"classic (fixed@1, best@2..4)": [a for a in arm_names if a == "fixed@1" or a.startswith("best@")],
         "token budget@B": [a for a in arm_names if a.startswith("budget@")],
         "AxiomServe (lambda dial)": [a for a in arm_names if a == "axiom" or a.startswith("axiom lambda")],
         "threshold policy (no gain model)": [a for a in arm_names if a.startswith("-gain-model")]}
    for fam in FAMILIES:
        c[f"features: {fam}"] = [a for a in arm_names if a.startswith(f"features {fam} ")]
    return {k: v for k, v in c.items() if v}


# ----------------------------------------------------------------------------- report

def markdown(summary: dict, mb: dict) -> str:
    lines = []
    show = ["fixed@1", "best@2", "best@4", "budget@256", "budget@512", "oracle", "axiom", "axiom lambda x0.3",
            "axiom lambda x3", "-calibration", "-early-stop", "-branching"]
    for ds, d in summary.items():
        ref = d["reference_best"]
        lines += [f"### {ds} ({d['problems']} test problems; reference = {ref})", "",
                  f"| method | accuracy [95% CI] | tokens / problem | accuracy vs {ref} | tokens saved vs {ref} "
                  "| accuracy vs fixed@1 |", "|---|---|---|---|---|---|"]
        for a in show:
            r = d["arms"].get(a)
            if r is None:
                continue
            name = ref if a == "best@4" else (f"{base_kind(ds)}@2" if a == "best@2" else a)
            lines.append(
                f"| {'**' + name + '**' if a == 'axiom' else name} | {r['accuracy']:.3f} [{r['accuracy_ci'][0]:.3f}, "
                f"{r['accuracy_ci'][1]:.3f}] | {r['tokens']:.0f} | "
                f"{r.get('acc_diff_vs_best', 0):+.3f} [{r.get('acc_diff_vs_best_ci', [0, 0])[0]:+.3f}, "
                f"{r.get('acc_diff_vs_best_ci', [0, 0])[1]:+.3f}] | "
                f"{r.get('token_saving_vs_best', 0):+.1%} [{r.get('token_saving_vs_best_ci', [0, 0])[0]:+.1%}, "
                f"{r.get('token_saving_vs_best_ci', [0, 0])[1]:+.1%}] | {r.get('acc_diff_vs_fixed1', 0):+.3f} |")
        m = mb.get(ds)
        if m:
            lines += ["", f"Matched budget (upper hull of each family): accuracy at AxiomServe's "
                      f"{m['axiom_tokens']:.0f} tokens, and tokens needed to match {ref} ({m['best4_accuracy']}):", "",
                      "| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost "
                      "| tokens to match the reference |", "|---|---|---|---|"]
            for name, r in m["curves"].items():
                acc = r["acc_at_axiom_tokens"]
                at = "cannot run that cheaply" if acc is None else f"{acc:.3f}"
                reach = r["tokens_to_reach_best4"] or "never"
                lines.append(f"| {name} | {r['cheapest_tokens']:.0f} | {at} | {reach} |")
        if ds not in MATH:
            lines.append("")
            lines.append("(-early-stop is a no-op here: the deployed code policies never cut an answer short.)")
        lines.append("")
    lines.append("majority@2 equals fixed@1 by construction: a 1-1 tie keeps the first answer.")
    return "\n".join(lines)


SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical slots 1-4 (light surface)
MARKERS = ["o", "s", "^", "D"]


def plot_pareto(summary: dict, out_dir: Path) -> list[Path]:
    """Accuracy vs tokens per problem, one panel per dataset (+ a features panel). PNG for the report;
    the same numbers are in the markdown tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c9c9", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555", "axes.spines.top": False,
                         "axes.spines.right": False})
    files = []
    for kind in ("pareto", "features"):
        dss = list(summary)
        ncol = min(3, len(dss))
        nrow = -(-len(dss) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow + 0.8), squeeze=False)
        for ax in axes.flat[len(dss):]:
            ax.set_visible(False)
        for ax, ds in zip(axes.flat, dss):
            arms = summary[ds]["arms"]
            curves = curve_members(list(arms))
            if kind == "pareto":
                sel = ["classic (fixed@1, best@2..4)", "token budget@B", "AxiomServe (lambda dial)",
                       "threshold policy (no gain model)"]
            else:
                sel = [f"features: {f}" for f in FAMILIES]
            for i, name in enumerate(s for s in sel if s in curves):
                pts = sorted((arms[a]["tokens"], arms[a]["accuracy"]) for a in curves[name])
                ax.plot([x for x, _ in pts], [y for _, y in pts], color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
                        mec="white", mew=1.5, label=name)
            if kind == "pareto" and "axiom" in arms:
                a = arms["axiom"]
                ax.plot([a["tokens"]], [a["accuracy"]], marker="*", ms=16, color=SERIES[2], mec="white", mew=1.5,
                        ls="none", label="AxiomServe (deployed)")
            if kind == "pareto" and "oracle" in arms:
                o = arms["oracle"]
                ax.axhline(o["accuracy"], color="#9c9c9c", lw=1, ls="--")
                ax.annotate("oracle (bound)", xy=(0, o["accuracy"]), xycoords=("axes fraction", "data"),
                            xytext=(3, -3), textcoords="offset points", ha="left", va="top", fontsize=8,
                            color="#6b6b6b")
            ax.set_title(f"{ds} ({summary[ds]['problems']} test problems)", fontsize=10, color="#222222", pad=10)
            ax.set_xlabel("tokens per problem")
            ax.set_ylabel("accuracy")
            ax.grid(True, color="#ececec", lw=0.8)
            ax.set_xlim(left=0)
        h, lab = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=min(3, len(lab)), frameon=False, fontsize=9)
        fig.suptitle("Accuracy vs cost on the TEST split" if kind == "pareto" else
                     "Feature ablation: threshold policy on each controller family", fontsize=11, color="#222222")
        fig.tight_layout(rect=(0, 0.75 / fig.get_size_inches()[1] + 0.02, 1, 0.95))
        f = out_dir / f"{kind}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f)
    return files


# ----------------------------------------------------------------------------- driver

def eval_test(run_dirs: list[Path], reenc_dirs: list[Path] | None, bundle: Bundle, policy_dir: Path, out: Path,
              rotations: int = 4, sweep_rotations: int = 2, budgets=BUDGETS, n_boot: int = 2000, seed: int = 0,
              only: set[str] | None = None, plots: bool = True, log=print) -> dict:
    out = Path(out)
    (out / "arms").mkdir(parents=True, exist_ok=True)
    backend = ReplayBackend(run_dirs, None, reenc_dirs, log=log)
    problems = held_out_problems(backend)
    log(f"  {len(problems)} test problems: " + ", ".join(
        f"{ds} {sum(p['dataset'] == ds for p in problems)}" for ds in sorted({p['dataset'] for p in problems})))
    missing = {p["serve_as"] for p in problems} - set(bundle.policies)
    if missing:
        raise SystemExit(f"the policy has no route for {sorted(missing)}")
    results: dict[str, dict] = {}

    def cached(name, fn):
        f = out / "arms" / (name.replace(" ", "_").replace("@", "at").replace("=", "") + ".json")
        if f.exists():
            results[name] = json.loads(f.read_text())
            log(f"    {name:32s} (cached)")
            return
        import time

        t0 = time.perf_counter()
        results[name] = fn()
        f.write_text(json.dumps(results[name]))
        log(f"    {name:32s} done in {time.perf_counter() - t0:6.1f}s")

    cached("oracle", lambda: oracle_arm(backend, problems))
    for B in budgets:
        cached(f"budget@{B}", lambda B=B: budget_arm(backend, problems, B, rotations))
    for name, (b, group) in engine_arms(bundle, policy_dir).items():
        if only and group not in only and name not in only:
            continue
        rot = rotations if group in ("reference", "ablation") or name == "axiom" else sweep_rotations
        if name.startswith("-gain-model") or group == "features":
            rot = sweep_rotations
        cached(name, lambda b=b, rot=rot: run_engine_arm(backend, b, problems, rot))
    summary = summarize(results, problems, n_boot, seed)
    mb = matched_budget(summary, curve_members(list(results)))
    rep = {"phase": 7, "split": "test", "runs": [str(r) for r in run_dirs], "policy": str(policy_dir),
           "deployed": {d: p.describe() for d, p in bundle.policies.items()},
           "humaneval": "served with the MBPP policy (no HumanEval training data)",
           "rotations": rotations, "sweep_rotations": sweep_rotations, "datasets": summary, "matched_budget": mb}
    (out / "eval_test.json").write_text(json.dumps(rep, indent=2))
    (out / "eval_test.md").write_text(markdown(summary, mb) + "\n")
    if plots:
        try:
            rep["plots"] = [str(f) for f in plot_pareto(summary, out)]
        except ImportError:
            log("  (matplotlib not installed: `uv sync --extra report` for the plots)")
    return rep


__all__ = ["eval_test", "held_out_problems", "summarize", "matched_budget", "engine_arms", "budget_arm", "oracle_arm",
           "Step"]


# ============================================================================= serving study

def _t_ci(x: list[float]) -> list[float]:
    """95% t-interval of the mean over workload seeds."""
    from math import sqrt

    n = len(x)
    if n < 2:
        return [float("nan"), float("nan")]
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(n, 2.0)
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    return [round(m - t * sd / sqrt(n), 1), round(m + t * sd / sqrt(n), 1)]


def serve_study(backend, bundle: Bundle, problems: list[dict], capacity: float, slo: dict, sched: SchedulerConfig,
                tuned: dict | None, out: Path, seeds=(0, 1, 2, 3, 4), loads=(0.75, 1.5), slo_scales=(1.0, 2.0, 4.0),
                modes=("fixed1", "fixed1-edf", "axiom-static", "axiom"), duration: float = 600.0,
                kv_tokens: float | None = 8192, kv_modes=("fixed1-edf", "axiom", "axiom-lifo"), log=print) -> dict:
    """Goodput under deadlines on held-out problems, repeated over workload seeds (CIs over seeds).
    Studies: 'slo x{s}' (deadline scale) and, if kv_tokens, 'kv{kv_tokens}' (KV-limited, SLO x1)."""
    from . import loadgen

    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    serve = [{**p, "dataset": p["serve_as"]} for p in problems]   # HumanEval is served by the MBPP policy
    plan = [(f"slo x{s:g}", s, sched, modes) for s in slo_scales]
    if kv_tokens:
        plan.append((f"kv {int(kv_tokens)}", 1.0, replace(sched, kv_tokens=float(kv_tokens)), kv_modes))
    rows = []
    for study, scale, cfg, mds in plan:
        sl = {k: v * scale for k, v in slo.items()}
        horizon = duration + 1.25 * max(sl.values())
        for load in loads:
            for seed in seeds:
                jobs = loadgen.make_workload(serve, load * capacity, duration, sl, seed=1000 + seed)
                for mode in mds:
                    f = out / "runs" / f"{study.replace(' ', '')}_load{load:g}_seed{seed}_{mode}.json"
                    if f.exists():
                        r = json.loads(f.read_text())
                    else:
                        r = loadgen.run_one(backend, bundle, mode, jobs, cfg, True, horizon=horizon, tuned=tuned)
                        r.pop("requests_detail", None)
                        f.write_text(json.dumps(r, default=str))
                    rows.append({"study": study, "load": load, "seed": seed, "mode": mode,
                                 "goodput": r["goodput_per_gpu_hour"], "share": r["goodput_share"],
                                 "accuracy": r["accuracy_of_answered"], "p90": r["latency_p90_s"],
                                 "shed": r["shed"], "preemptions": r.get("preemptions", 0),
                                 "tokens": r["tokens_per_request"]})
                log(f"  {study:9s} load {load:g}x seed {seed}: " + "  ".join(
                    f"{m} {x['goodput']:.0f}" for m in mds for x in rows[-len(mds):] if x["mode"] == m))
    agg = []
    for study in dict.fromkeys(r["study"] for r in rows):
        for load in loads:
            sel = [r for r in rows if r["study"] == study and r["load"] == load]
            ref_mode = "fixed1-edf" if any(r["mode"] == "fixed1-edf" for r in sel) else None
            for mode in dict.fromkeys(r["mode"] for r in sel):
                g = [r["goodput"] for r in sel if r["mode"] == mode]
                a = {"study": study, "load": load, "mode": mode, "seeds": len(g),
                     "goodput_mean": round(float(np.mean(g)), 1), "goodput_ci": _t_ci(g),
                     "accuracy_mean": round(float(np.mean([r["accuracy"] or 0 for r in sel if r["mode"] == mode])), 4),
                     "p90_mean": round(float(np.nanmean([r["p90"] for r in sel if r["mode"] == mode])), 1),
                     "shed_mean": round(float(np.mean([r["shed"] for r in sel if r["mode"] == mode])), 1),
                     "preemptions_mean": round(float(np.mean([r["preemptions"] for r in sel if r["mode"] == mode])), 1)}
                if ref_mode and mode != ref_mode:   # paired by seed: same arrivals, same problems
                    base = {r["seed"]: r["goodput"] for r in sel if r["mode"] == ref_mode}
                    rel = [100 * (r["goodput"] / base[r["seed"]] - 1)
                           for r in sel if r["mode"] == mode and base.get(r["seed"])]   # percent, per seed
                    a["vs_edf_pct_mean"] = round(float(np.mean(rel)), 2) if rel else None
                    a["vs_edf_pct_ci"] = _t_ci(rel) if len(rel) > 1 else None
                agg.append(a)
    rep = {"capacity_rps": capacity, "timing": backend.timing.__dict__, "slo_s": slo, "duration_s": duration,
           "seeds": list(seeds), "loads": list(loads), "slo_scales": list(slo_scales), "kv_tokens": kv_tokens,
           "tuned_knobs": {m: t.get("best") for m, t in (tuned or {}).items()}, "summary": agg, "runs": rows}
    (out / "serve_study.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "serve_study.md").write_text(study_markdown(rep) + "\n")
    return rep


def study_markdown(rep: dict) -> str:
    lines = [f"Capacity (fixed@1, saturated): {rep['capacity_rps']:.3f} requests/s; {len(rep['seeds'])} workload "
             f"seeds x {rep['duration_s']:.0f} s per cell; 95% t-intervals over seeds; 'vs EDF' is paired by seed.", "",
             "| study | load | mode | goodput / GPU-h [95% CI] | vs fixed1-edf [95% CI] | accuracy (answered) "
             "| p90 latency (s) | shed | preemptions |", "|---|---|---|---|---|---|---|---|---|"]
    for a in rep["summary"]:
        vs = "" if a.get("vs_edf_pct_mean") is None else \
            f"{a['vs_edf_pct_mean']:+.1f}% [{a['vs_edf_pct_ci'][0]:+.1f}, {a['vs_edf_pct_ci'][1]:+.1f}]"
        lines.append(f"| {a['study']} | {a['load']:g}x | {a['mode']} | {a['goodput_mean']:.0f} "
                     f"[{a['goodput_ci'][0]:.0f}, {a['goodput_ci'][1]:.0f}] | {vs} | {a['accuracy_mean']:.3f} | "
                     f"{a['p90_mean']} | {a['shed_mean']} | {a['preemptions_mean']} |")
    return "\n".join(lines)


# ============================================================================= re-tuned deadlines

# a wider price grid than Phase 6: prices below 1 let AxiomServe spend MORE when deadlines allow it
RETUNE_STAGE1 = {
    "axiom": [{"price_mult": pm, "elasticity": el} for pm in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
              for el in (0.0, 1.0, 2.0)],
    "fixed1-edf": [{"shed_factor": sf} for sf in (0.5, 1.0, 1.5, 2.0, 3.0)],
}


def retune_study(calib_backend, calib_problems: list[dict], calib_capacity: float, test_backend, bundle: Bundle,
                 test_problems: list[dict], test_capacity: float, slo: dict, sched: SchedulerConfig, out: Path,
                 slo_scales=(1.0, 2.0, 4.0), seeds=(0, 1, 2, 3, 4), loads=(0.75, 1.5), duration: float = 600.0,
                 log=print) -> dict:
    """For each deadline scale: tune BOTH deadline-aware modes on CALIB problems (train runs) with the measured
    cost model, then measure them on the TEST problems over several seeds. Tuning never sees a test problem."""
    from . import loadgen

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, knobs = [], {}
    for s in slo_scales:
        sl = {k: v * s for k, v in slo.items()}
        f = out / f"tuned_slo{s:g}.json"
        if f.exists():
            tuned = json.loads(f.read_text())
            log(f"  [slo x{s:g}] knobs (cached): " + str({m: t["best"] for m, t in tuned.items()}))
        else:
            log(f"  [slo x{s:g}] tuning on {len(calib_problems)} CALIB problems (measured costs) ...")
            tuned = loadgen.tune_scheduler(calib_backend, bundle, calib_problems, calib_capacity, sl, sched, seed=11,
                                           stage1=RETUNE_STAGE1, log=log)
            f.write_text(json.dumps({m: {"best": t["best"]} for m, t in tuned.items()}, indent=2))
        knobs[f"slo x{s:g}"] = {m: t["best"] for m, t in tuned.items()}
        rep = serve_study(test_backend, bundle, test_problems, test_capacity, slo, sched, tuned, out / f"slo{s:g}",
                          seeds=seeds, loads=loads, slo_scales=(s,), modes=("fixed1-edf", "axiom"), duration=duration,
                          kv_tokens=None, log=log)
        rows += rep["summary"]
    res = {"capacity_test_rps": test_capacity, "capacity_calib_rps": calib_capacity, "knobs": knobs, "summary": rows,
           "seeds": list(seeds), "duration_s": duration}
    (out / "retune.json").write_text(json.dumps(res, indent=2))
    lines = ["Scheduler knobs re-tuned per deadline on CALIB problems with the measured T4 costs; "
             f"evaluated on TEST problems, {len(seeds)} seeds x {duration:.0f} s, 95% t-intervals, paired by seed.", "",
             "| deadlines | knobs (axiom) | knobs (fixed1-edf) | load | fixed1-edf | axiom | axiom vs EDF [95% CI] |"
             " accuracy (axiom / EDF) |", "|---|---|---|---|---|---|---|---|"]
    for st in knobs:
        for ld in loads:
            e = next(a for a in rows if a["study"] == st and a["load"] == ld and a["mode"] == "fixed1-edf")
            a = next(a for a in rows if a["study"] == st and a["load"] == ld and a["mode"] == "axiom")
            ci = a.get("vs_edf_pct_ci") or [float("nan")] * 2
            lines.append(f"| {st} | {knobs[st].get('axiom')} | {knobs[st].get('fixed1-edf')} | {ld:g}x | "
                         f"{e['goodput_mean']:.0f} | {a['goodput_mean']:.0f} | {a['vs_edf_pct_mean']:+.1f}% "
                         f"[{ci[0]:+.1f}, {ci[1]:+.1f}] | {a['accuracy_mean']:.3f} / {e['accuracy_mean']:.3f} |")
    (out / "retune.md").write_text("\n".join(lines) + "\n")
    return res
