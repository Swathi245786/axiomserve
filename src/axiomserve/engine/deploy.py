"""Phase 8 helpers: a small self-contained serving bundle for containers, and an HTTP load generator.

`export_demo` copies the deployed policy plus the recorded answers of a few hundred EVAL problems (never
train or test) into one folder, so a Docker image or a Kubernetes pod can run the replay backend without
the multi-GB `runs/` folders. `loadtest` sends Poisson traffic to a running server and reports goodput.
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

POLICY_SKIP = ("examples_", "phase5_report")


def _copy_policy(src: Path, dst: Path) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        if f.is_file() and not f.name.startswith(POLICY_SKIP):
            out = dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
            n += 1
    return n


def _subset_reencode(src: Path, dst: Path, want: set[str]) -> int:
    """Keep only the answers of `want` problems; per-answer, per-checkpoint and per-token arrays are sliced."""
    with np.load(src) as z:
        data = {k: z[k] for k in z.files}
    uid = data["uid"].astype(str)
    keep = np.flatnonzero(np.isin(uid, sorted(want)))
    if not len(keep):
        return 0
    n, cko, tko = len(uid), data["ck_offsets"], data["tok_offsets"]
    ck_idx = np.concatenate([np.arange(cko[i], cko[i + 1]) for i in keep])
    tok_idx = np.concatenate([np.arange(tko[i], tko[i + 1]) for i in keep])
    out = {"ck_offsets": np.concatenate([[0], np.cumsum([cko[i + 1] - cko[i] for i in keep])]).astype(cko.dtype),
           "tok_offsets": np.concatenate([[0], np.cumsum([tko[i + 1] - tko[i] for i in keep])]).astype(tko.dtype)}
    for k, v in data.items():
        if k in out:
            continue
        if v.ndim and len(v) == n:
            out[k] = v[keep]
        elif v.ndim and len(v) == cko[-1]:
            out[k] = v[ck_idx]
        elif v.ndim and len(v) == tko[-1]:
            out[k] = v[tok_idx]
        else:
            out[k] = v
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)
    return len(keep)


def export_demo(policy: Path, runs: list[Path], problems: list[dict], out: Path, timing: Path | None = None,
                log=print) -> dict:
    """Write `out/{policy,runs/<name>,problems.json}`; returns a summary dict."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    want = {p["uid"] for p in problems}
    summary = {"policy_files": _copy_policy(Path(policy), out / "policy"), "runs": {}, "problems": len(problems)}
    for rd in map(Path, runs):
        dst = out / "runs" / rd.name
        dst.mkdir(parents=True)
        if (rd / "run.json").exists():
            shutil.copy2(rd / "run.json", dst / "run.json")
        rows = 0
        for f in sorted((rd / "labeled").glob("*.parquet")):
            t = pq.read_table(f)
            t = t.filter(pc.is_in(t["uid"], value_set=pa.array(sorted(want))))
            if t.num_rows:
                (dst / "labeled").mkdir(exist_ok=True)
                pq.write_table(t, dst / "labeled" / f.name, compression="zstd")
                rows += t.num_rows
        answers = 0
        if (rd / "reencode").exists():
            for f in sorted((rd / "reencode").glob("*.npz")):
                answers += _subset_reencode(f, dst / "reencode" / f.name, want)
            for extra in ("reencode.json",):
                if (rd / "reencode" / extra).exists() and answers:
                    shutil.copy2(rd / "reencode" / extra, dst / "reencode" / extra)
        summary["runs"][rd.name] = {"answers": rows, "reencoded_answers": answers}
        log(f"  {rd.name}: {rows} recorded answers, {answers} with re-encode data")
    (out / "problems.json").write_text(json.dumps(problems, indent=1))
    if timing is not None and Path(timing).exists():
        shutil.copy2(timing, out / "timing.json")     # measured GPU cost model: the replay feels like a real T4
        summary["timing"] = "measured"
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    summary["megabytes"] = round(size / 2**20, 1)
    (out / "bundle.json").write_text(json.dumps(summary, indent=2))
    return summary


# ------------------------------------------------------------------------------ load generator

def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


async def _loadtest(url: str, rates: list[float], step_s: float, deadline: float | None, dataset: str | None,
                    seed: int, timeout: float, fresh_connections: bool, log) -> dict:
    import httpx

    rng = random.Random(seed)
    # Behind a Kubernetes Service, a kept-alive connection sticks to one pod; fresh connections let new
    # replicas (after autoscaling) receive traffic.
    limits = httpx.Limits(max_keepalive_connections=0) if fresh_connections else httpx.Limits()
    async with httpx.AsyncClient(base_url=url.rstrip("/"), timeout=timeout, limits=limits) as client:
        r = await client.get("/v1/examples", params={"dataset": dataset} if dataset else None)
        r.raise_for_status()
        examples = r.json()["examples"]
        if not examples:
            raise SystemExit("the server exposes no recorded problems (/v1/examples is empty)")
        results: list[dict] = []
        tasks: list[asyncio.Task] = []

        async def one(ex: dict, rate: float):
            t0 = time.perf_counter()
            body = {"uid": ex["uid"], "dataset": ex["dataset"]}
            if deadline is not None:
                body["deadline_s"] = deadline
            try:
                resp = await client.post("/v1/solve", json=body)
                rep = resp.json() if resp.status_code == 200 else {"status": f"http_{resp.status_code}"}
            except httpx.HTTPError as e:
                rep = {"status": f"error:{type(e).__name__}"}
            rep["client_latency_s"] = time.perf_counter() - t0
            rep["rate"] = rate
            results.append(rep)

        for rate in rates:
            log(f"  sending {rate:g} requests/s for {step_s:.0f} s")
            end = time.perf_counter() + step_s
            while time.perf_counter() < end:
                tasks.append(asyncio.create_task(one(rng.choice(examples), rate)))
                await asyncio.sleep(rng.expovariate(rate))
        log(f"  waiting for {sum(not t.done() for t in tasks)} requests still in flight")
        await asyncio.gather(*tasks)

    by_rate = {}
    for rate in rates:
        rs = [x for x in results if x["rate"] == rate]
        ok = [x for x in rs if x.get("status") == "done"]
        lat = [x["client_latency_s"] for x in ok]
        by_rate[str(rate)] = {
            "sent": len(rs), "answered": len(ok), "shed": sum(x.get("status") == "shed" for x in rs),
            "errors": sum(str(x.get("status", "")).startswith(("http_", "error")) for x in rs),
            "on_time": sum(bool(x.get("on_time")) for x in ok),
            "correct": sum(x.get("correct_if_known") is True for x in ok),
            "on_time_correct": sum(bool(x.get("on_time")) and x.get("correct_if_known") is True for x in ok),
            "mean_answers": float(np.mean([x["answers_used"] for x in ok])) if ok else None,
            "p50_latency_s": _pct(lat, 50), "p90_latency_s": _pct(lat, 90), "p99_latency_s": _pct(lat, 99)}
    return {"url": url, "step_seconds": step_s, "deadline_s": deadline, "by_rate": by_rate}


def loadtest(url: str, rates: list[float], step_s: float, deadline: float | None = None, dataset: str | None = None,
             seed: int = 0, timeout: float = 600.0, fresh_connections: bool = False, log=print) -> dict:
    return asyncio.run(_loadtest(url, rates, step_s, deadline, dataset, seed, timeout, fresh_connections, log))


def loadtest_table(rep: dict) -> str:
    lines = ["| rate (req/s) | sent | answered | shed | errors | on time & correct | mean answers "
             "| p50 / p90 latency (s) |", "|---|---|---|---|---|---|---|---|"]
    for rate, r in rep["by_rate"].items():
        lat = "-" if r["p50_latency_s"] is None else f"{r['p50_latency_s']:.1f} / {r['p90_latency_s']:.1f}"
        ma = "-" if r["mean_answers"] is None else f"{r['mean_answers']:.2f}"
        lines.append(f"| {rate} | {r['sent']} | {r['answered']} | {r['shed']} | {r['errors']} | "
                     f"{r['on_time_correct']} | {ma} | {lat} |")
    return "\n".join(lines)
