"""The serving benchmark: open-loop Poisson traffic with deadlines, four serving modes, one table.

WORKLOAD  requests arrive at random (Poisson process) at a given rate; each asks one eval problem
          (never a train problem, never the untouched test split) and has a deadline
          (SLO x a random factor in [0.75, 1.25]). The same arrival sequence is replayed for every mode.

MODES     fixed1        one answer, run to its end              (the usual serving default)
          fixed1-edf    fixed1 + the AxiomServe scheduler (EDF + shedding): isolates the scheduler
          bestk         k_max answers, majority vote / rerank  (accuracy at any cost)
          axiom-static  the trained Phase 5 policy, fixed price, FIFO, no deadline logic
          axiom         the same policy + deadline-aware scheduler (price rises with the queue,
                        deadline-driven early answers, EDF admission, shedding)

METRIC    GOODPUT = verified-correct answers delivered BEFORE their deadline, per GPU-hour.
          Late answers, shed requests and wrong answers all count as zero.
          Every mode gets the same GPU window: the arrival period plus the longest possible deadline
          (horizon). Anything unfinished at the horizon is necessarily late, so the run stops there.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Engine, SchedulerConfig, SimClock, WallClock

MODES = ("fixed1", "fixed1-edf", "bestk", "axiom-static", "axiom")


@dataclass
class Job:
    t: float
    uid: str
    dataset: str
    task: str
    deadline_s: float
    rotation: int
    prompt_ids: list
    reference: object = None


def make_workload(problems: list[dict], rate: float, duration: float, slo: dict[str, float], seed: int = 0,
                  mix: dict[str, float] | None = None) -> list[Job]:
    """problems: [{"uid","dataset","task","prompt_ids","reference","n_samples"}]."""
    rng = np.random.default_rng(seed)
    by_ds: dict[str, list] = {}
    for p in problems:
        by_ds.setdefault(p["dataset"], []).append(p)
    names = sorted(by_ds)
    w = np.asarray([(mix or {}).get(d, 1.0) for d in names], float)
    w = w / w.sum()
    jobs, t = [], 0.0
    while True:
        t += rng.exponential(1.0 / rate)
        if t > duration:
            break
        ds = names[rng.choice(len(names), p=w)]
        p = by_ds[ds][rng.integers(len(by_ds[ds]))]
        jobs.append(Job(t, p["uid"], ds, p["task"], slo[p["task"]] * rng.uniform(0.75, 1.25),
                        int(rng.integers(p.get("n_samples", 1))), p.get("prompt_ids", []), p.get("reference")))
    return jobs


def _policy_mode(mode: str) -> str:
    if mode == "fixed1-edf":
        return "fixed1"
    return "axiom" if mode == "axiom-lifo" else mode


def mode_config(mode: str, base: SchedulerConfig, tuned: dict | None = None) -> SchedulerConfig:
    """axiom-lifo: the full AxiomServe scheduler but vLLM's preemption rule (ablation of the victim rule)."""
    knobs = (tuned or {}).get("axiom" if mode == "axiom-lifo" else mode, {}).get("best", {})
    extra = {"victim_rule": "lifo"} if mode == "axiom-lifo" else {}
    return SchedulerConfig(**{**base.__dict__, **knobs, **extra,
                              "deadline_aware": mode in ("axiom", "axiom-lifo", "fixed1-edf")})


def run_one(backend, bundle, mode: str, jobs: list[Job], sched: SchedulerConfig, simulated: bool,
            verify=None, horizon: float | None = None, tuned: dict | None = None, log=print) -> dict:
    clock = SimClock() if simulated else WallClock()
    if horizon is None:
        horizon = float("inf")
    cfg = mode_config(mode, sched, tuned)
    eng = Engine(backend, bundle.with_mode(_policy_mode(mode)), cfg, clock)
    reqs, i = [], 0
    while i < len(jobs) or eng.busy():
        now = clock.now()
        if now > horizon:   # everything still unfinished has missed its deadline
            break
        while i < len(jobs) and jobs[i].t <= now:
            j = jobs[i]
            reqs.append(eng.submit(j.uid, j.dataset, j.task, j.prompt_ids, arrival=j.t, deadline_s=j.deadline_s,
                                   rotation=j.rotation, seed=i, reference=j.reference))
            i += 1
        if not eng.busy():
            clock.wait_until(jobs[i].t)
            continue
        eng.step()
    if verify is not None:  # live mode: check the returned answers now (off the latency path)
        for r in reqs:
            if r.status == "done" and r.answer is not None and r.correct is None:
                r.correct = verify(r)
    rows = [r.summary() for r in reqs] + [  # never submitted before the horizon (cannot happen normally)
        {"rid": -1, "uid": j.uid, "dataset": j.dataset, "status": "unfinished", "answers": 0, "tokens": 0,
         "gen_tokens": 0, "probe_tokens": 0, "probes": 0, "wasted_tokens": 0, "latency_s": None,
         "deadline_s": j.deadline_s, "on_time": False, "correct": None, "forced_stops": 0, "vetoed_draws": 0,
         "lambda_max": 0.0, "switched": False, "preempted": 0} for j in jobs[i:]]
    for r in rows:
        if r["status"] in ("queued", "active"):
            r["status"] = "unfinished"
    span = horizon if horizon != float("inf") else clock.now()
    pol = {d: p.describe() for d, p in bundle.with_mode(_policy_mode(mode)).policies.items()}
    return {"mode": mode, "policy": pol, **summarize(rows, span, eng.busy_seconds), "iterations": eng.iterations,
            "preemptions": eng.preemptions, "recompute_tokens": eng.recompute_tokens, "requests_detail": rows}


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def summarize(rows: list[dict], span_s: float, busy_s: float) -> dict:
    n = len(rows)
    done = [r for r in rows if r["status"] == "done"]
    good = [r for r in done if r["on_time"] and r["correct"]]
    lat = [r["latency_s"] for r in done]
    hours = max(span_s, 1e-9) / 3600
    by_ds: dict[str, dict] = {}
    for ds in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == ds]
        d = [r for r in rs if r["status"] == "done"]
        by_ds[ds] = {"requests": len(rs), "on_time_correct": sum(1 for r in d if r["on_time"] and r["correct"]),
                     "accuracy_of_answered": round(float(np.mean([bool(r["correct"]) for r in d])), 4) if d else None,
                     "tokens_per_request": round(float(np.mean([r["tokens"] for r in d])), 1) if d else None}
    return {
        "requests": n, "answered": len(done), "shed": sum(r["status"] == "shed" for r in rows),
        "unfinished": sum(r["status"] == "unfinished" for r in rows),
        "on_time": sum(1 for r in done if r["on_time"]), "on_time_correct": len(good),
        "goodput_per_gpu_hour": round(len(good) / hours, 1),
        "goodput_share": round(len(good) / max(n, 1), 4),
        "accuracy_of_answered": round(float(np.mean([bool(r["correct"]) for r in done])), 4) if done else None,
        "latency_p50_s": round(_pct(lat, 50), 2), "latency_p90_s": round(_pct(lat, 90), 2),
        "latency_p99_s": round(_pct(lat, 99), 2),
        "tokens_per_request": round(float(np.mean([r["tokens"] for r in done])), 1) if done else None,
        "decoded_tokens_per_request": round(float(np.mean([r["gen_tokens"] + r["probe_tokens"] for r in done])), 1)
        if done else None,
        "forced_stops": sum(r["forced_stops"] for r in rows), "vetoed_draws": sum(r["vetoed_draws"] for r in rows),
        "switched_to_fixed1": sum(bool(r.get("switched")) for r in rows),
        "span_s": round(span_s, 1), "gpu_busy_share": round(busy_s / max(span_s, 1e-9), 3), "datasets": by_ds,
    }


def measure_capacity(backend, bundle, problems: list[dict], sched: SchedulerConfig, simulated: bool,
                     seed: int = 0, waves: int = 16) -> float:
    """Steady-state requests/second of fixed@1 with a full batch: `waves` x max_batch requests at time 0,
    rate measured between the 25% and 75% completion marks (the start-up and the long-answer tail,
    where the batch is no longer full, are excluded)."""
    rng = np.random.default_rng(seed + 7)
    n = waves * sched.max_batch
    pick = [problems[int(i)] for i in rng.integers(len(problems), size=n)]
    jobs = [Job(0.0, p["uid"], p["dataset"], p["task"], 1e12, int(rng.integers(p.get("n_samples", 1))),
                p.get("prompt_ids", []), p.get("reference")) for p in pick]
    r = run_one(backend, bundle, "fixed1", jobs, SchedulerConfig(**{**sched.__dict__, "deadline_aware": False}),
                simulated)
    done = np.sort([x["latency_s"] for x in r["requests_detail"] if x["latency_s"] is not None])
    lo, hi = done[int(0.25 * len(done))], done[int(0.75 * len(done))]
    return 0.5 * len(done) / max(hi - lo, 1e-9)


def bench(backend, bundle, problems: list[dict], loads: list[float], duration: float, slo: dict[str, float],
          sched: SchedulerConfig, simulated: bool, modes=MODES, seed: int = 0, mix=None, verify=None,
          capacity: float | None = None, resume_dir: Path | None = None, tuned: dict | None = None,
          log=print) -> dict:
    """resume_dir: every finished (load, mode) run is saved there and skipped when re-run (Colab)."""
    horizon = duration + 1.25 * max(slo.values())
    if resume_dir is not None:
        resume_dir = Path(resume_dir) / "runs"
        resume_dir.mkdir(parents=True, exist_ok=True)
        cf = resume_dir / "capacity.json"
        if capacity is None and cf.exists():
            capacity = json.loads(cf.read_text())["capacity_rps"]
    if capacity is None:
        capacity = measure_capacity(backend, bundle, problems, sched, simulated, seed)
        log(f"  measured fixed@1 capacity: {capacity:.3f} requests/s (saturated batch of {sched.max_batch})")
        if resume_dir is not None:
            (resume_dir / "capacity.json").write_text(json.dumps({"capacity_rps": capacity}))
    report = {"capacity_rps": round(capacity, 4), "horizon_s": horizon, "scheduler_tuning": tuned,
              "duration_s": duration, "slo_s": slo,
              "max_batch": sched.max_batch, "loads": {}}
    for load in loads:
        rate = load * capacity
        jobs = make_workload(problems, rate, duration, slo, seed=seed, mix=mix)
        log(f"  load {load:g}x capacity = {rate:.3f} requests/s -> {len(jobs)} requests")
        res = {}
        for mode in modes:
            f = resume_dir / f"load{load:g}_{mode}.json" if resume_dir is not None else None
            if f is not None and f.exists():
                r = json.loads(f.read_text())
                log(f"    {mode:13s} (already done, loaded from {f.name})")
            else:
                r = run_one(backend, bundle, mode, jobs, sched, simulated, verify=verify, horizon=horizon, tuned=tuned,
                            log=log)
                if f is not None:
                    f.write_text(json.dumps(r, default=str))
            res[mode] = r
            log(f"    {mode:13s} goodput {r['goodput_per_gpu_hour']:8.1f}/GPU-h  on-time+correct "
                f"{r['on_time_correct']:4d}/{r['requests']:<4d} shed {r['shed']:3d}  p90 {r['latency_p90_s']:7.1f}s  "
                f"tokens/req {r['tokens_per_request']}")
        report["loads"][str(load)] = res
    report["summary"] = summary_table(report)
    return report


def summary_table(report: dict) -> list[dict]:
    out = []
    for load, res in report["loads"].items():
        base = res.get("fixed1", {}).get("goodput_per_gpu_hour") or float("nan")
        for mode, r in res.items():
            g = r["goodput_per_gpu_hour"]
            out.append({"load": float(load), "mode": mode, "goodput_per_gpu_hour": g,
                        "vs_fixed1": round(g / base, 3) if base and not math.isnan(base) and base > 0 else None,
                        "on_time_correct_share": r["goodput_share"], "shed": r["shed"],
                        "accuracy_of_answered": r["accuracy_of_answered"], "latency_p90_s": r["latency_p90_s"],
                        "tokens_per_request": r["tokens_per_request"]})
    return out


def markdown(report: dict) -> str:
    lines = ["| load | mode | goodput / GPU-h | vs fixed@1 | on-time & correct | shed | accuracy (answered) "
             "| p90 latency (s) | tokens / request |", "|---|---|---|---|---|---|---|---|---|"]
    for r in report["summary"]:
        lines.append(f"| {r['load']:g}x | {r['mode']} | {r['goodput_per_gpu_hour']:.0f} | {r['vs_fixed1']} | "
                     f"{r['on_time_correct_share']:.1%} | {r['shed']} | {r['accuracy_of_answered']} | "
                     f"{r['latency_p90_s']} | {r['tokens_per_request']} |")
    return "\n".join(lines)


def save(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(report, default=str))
    for res in slim["loads"].values():
        for r in res.values():
            r.pop("requests_detail", None)
    (out / "serve_bench.json").write_text(json.dumps(slim, indent=2))
    (out / "serve_bench_requests.jsonl").write_text("\n".join(
        json.dumps({"load": load, **row}) for load, res in report["loads"].items()
        for r in res.values() for row in r["requests_detail"]))
    (out / "serve_bench.md").write_text(markdown(report) + "\n")


# ----------------------------------------------------------------------------- scheduler tuning

TUNE_STAGE1 = {  # price level x price elasticity (the two knobs that move the policy along its frontier)
    "axiom": [{"price_mult": pm, "elasticity": el} for pm in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
              for el in (0.0, 1.0, 2.0)],
    "fixed1-edf": [{"shed_factor": sf} for sf in (0.5, 1.0, 1.5, 2.0, 3.0)],
}
TUNE_STAGE2 = {"axiom": [{"switch_pressure": sp} for sp in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)]
               + [{"deadline_stop": ds, "shed_factor": sf} for ds in (True, False) for sf in (0.75, 1.5)]}


def tune_scheduler(backend, bundle, problems: list[dict], capacity: float, slo: dict, sched: SchedulerConfig,
                   loads=(0.75, 1.25, 2.0), duration: float = 600.0, seed: int = 1, log=print,
                   stage1: dict | None = None, stage2: dict | None = None) -> dict:
    """Pick the scheduler knobs of each deadline-aware mode by total on-time-correct answers on CALIB
    problems over a spread of loads (simulated). Two stages: price level x elasticity, then the rest.
    Eval problems are never used for any choice."""
    horizon = duration + 1.25 * max(slo.values())
    work = {ld: make_workload(problems, ld * capacity, duration, slo, seed=seed) for ld in loads}

    def score(mode, knobs):
        cfg = SchedulerConfig(**{**sched.__dict__, **knobs})
        return sum(run_one(backend, bundle, mode, jobs, cfg, True, horizon=horizon)["on_time_correct"]
                   for jobs in work.values())

    out = {}
    stage1 = TUNE_STAGE1 if stage1 is None else stage1
    stage2 = TUNE_STAGE2 if stage2 is None else stage2
    for mode, grid in stage1.items():
        rows = [{**k, "on_time_correct": score(mode, k)} for k in grid]
        best = {k: v for k, v in max(rows, key=lambda r: r["on_time_correct"]).items() if k != "on_time_correct"}
        best_score = max(r["on_time_correct"] for r in rows)
        for k2 in stage2.get(mode, []):   # one knob at a time, keeping every improvement
            sc = score(mode, {**best, **k2})
            rows.append({**best, **k2, "on_time_correct": sc})
            if sc > best_score:
                best, best_score = {**best, **k2}, sc
        top = {**best, "on_time_correct": best_score}
        out[mode] = {"best": {k: v for k, v in top.items() if k != "on_time_correct"}, "grid": rows}
        log(f"  tuned {mode:11s} on calib problems: {out[mode]['best']} ({top['on_time_correct']} on-time correct)")
    return out
