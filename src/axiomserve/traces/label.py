"""Phase 2b: label every collected candidate as correct / wrong, then summarize.

Runs on the laptop (not Colab) because code answers written by the LLM must be executed,
and the Docker sandbox from Phase 1 is the safe place to do that.

Adds these columns to each trace row and writes runs/<name>/labeled/<shard>.parquet:
    correct, status, extracted, extract_method     - for the full answer
    probe_correct, probe_answers                   - for every forced early answer (math)

Then writes runs/<name>/phase2_report.json with the statistics described in stats.py.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..data import store
from ..types import Problem
from ..verify import Verifier, verify_math
from ..verify.math_equiv import normalize
from .schema import ROW_SCHEMA, validate_rows
from .stats import auroc, majority_correct, mean, pass_at_k, topk_entropy

LABEL_FIELDS = [
    ("correct", pa.bool_()), ("status", pa.string()), ("extracted", pa.string()),
    ("extract_method", pa.string()), ("probe_correct", pa.list_(pa.bool_())),
    ("probe_answers", pa.list_(pa.string())),
]
LABELED_SCHEMA = pa.schema(list(ROW_SCHEMA) + [pa.field(n, t) for n, t in LABEL_FIELDS])


def _load_problems(data_dir: Path) -> dict[str, Problem]:
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    index: dict[str, Problem] = {}
    for ds, splits in manifest["datasets"].items():
        for split in splits:
            for p in store.load_split(data_dir, ds, split):
                index[p.uid] = p
    return index


def _label_rows(rows: list[dict], problems: dict[str, Problem], verifier: Verifier, workers: int):
    def one(r):
        p = problems.get(r["uid"])
        if p is None:
            return dict(correct=False, status="error", extracted=None,
                        extract_method="missing_problem", probe_correct=[], probe_answers=[])
        if r["task"] == "math":
            res = verify_math(p, r["text"])
            pc, pa_ = [], []
            for t in r["probe_texts"]:
                pr = verify_math(p, "\\boxed{" + t)
                pc.append(bool(pr.correct))
                pa_.append(pr.extracted)
        else:
            res = verifier.verify(p, r["text"])
            pc, pa_ = [], []
        extracted = res.extracted if r["task"] == "math" else None  # code text already in `text`
        return dict(correct=bool(res.correct), status=res.status, extracted=extracted,
                    extract_method=res.method, probe_correct=pc, probe_answers=pa_)

    # math checks are fast and use a signal-based timeout that must run on the main thread;
    # code checks run in parallel threads (each one waits on its own sandbox process)
    out: list[dict | None] = [None] * len(rows)
    code_idx = [i for i, r in enumerate(rows) if r["task"] == "code"]
    for i, r in enumerate(rows):
        if r["task"] != "code":
            out[i] = one(r)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, lab in zip(code_idx, ex.map(lambda i: one(rows[i]), code_idx)):
            out[i] = lab
    return out


def label_run(run_dir: Path, data_dir: Path, backend: str = "docker", workers: int = 4,
              timeout_s: float = 10.0, log=print) -> dict:
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    k = run["config"]["logprobs"]
    problems = _load_problems(data_dir)
    verifier = Verifier(sandbox_backend=backend, timeout_s=timeout_s)
    if backend == "docker":
        verifier.sandbox.prepare()
    out_dir = run_dir / "labeled"
    out_dir.mkdir(exist_ok=True)

    shards = sorted((run_dir / "shards").glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no shards found in {run_dir / 'shards'}")
    schema_errors: list[str] = []
    t0 = time.perf_counter()
    for i, path in enumerate(shards, 1):
        target = out_dir / path.name
        rows = pq.read_table(path).to_pylist()
        schema_errors += validate_rows(rows, k)
        if target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
            continue  # already labeled (resume)
        log(f"[{i}/{len(shards)}] labeling {path.name} ({len(rows)} candidates)")
        labels = _label_rows(rows, problems, verifier, workers)
        for r, lab in zip(rows, labels):
            r.update(lab)
        table = pa.Table.from_pylist(rows, schema=LABELED_SCHEMA)
        tmp = target.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(target)

    all_rows = []
    for path in sorted(out_dir.glob("*.parquet")):
        all_rows += pq.read_table(path).to_pylist()
    report = build_report(all_rows, run)
    report["labeling"] = {"sandbox_backend": backend, "seconds": round(time.perf_counter() - t0, 1),
                          "schema_errors": len(schema_errors), "schema_error_examples": schema_errors[:20]}
    report["acceptance"] = acceptance(report)
    (run_dir / "phase2_report.json").write_text(json.dumps(report, indent=2))
    return report


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def _signals(r: dict) -> dict[str, float]:
    lps = [x for x in r["chosen_logprobs"] if x == x]
    ents = [topk_entropy(t) for t in r["topk_logprobs"]]
    return {
        "mean_logprob": mean(lps),
        "min_logprob": min(lps) if lps else float("nan"),
        "last64_mean_logprob": mean(lps[-64:]),
        "neg_mean_entropy": -mean(ents),
        "top1_fraction": mean([1.0 if x == 1 else 0.0 for x in r["chosen_ranks"]]),
    }


def build_report(rows: list[dict], run: dict) -> dict:
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    positions = run["config"]["probe_positions"]
    out = {"model": run.get("model"), "environment": run.get("environment"),
           "collection_totals": run.get("totals"), "datasets": {}}

    for ds, rs in sorted(by_ds.items()):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            groups[r["uid"]].append(r)
        ks = [len(g) for g in groups.values()]
        K = min(ks)
        e: dict = {"problems": len(groups), "samples_per_problem": K, "candidates": len(rs)}
        e["pass@1"] = round(mean([pass_at_k(len(g), sum(x["correct"] for x in g), 1) for g in groups.values()]), 4)
        e[f"pass@{K}"] = round(mean([pass_at_k(len(g), sum(x["correct"] for x in g), K) for g in groups.values()]), 4)
        if rs[0]["task"] == "math":
            maj = [majority_correct([normalize(x["extracted"]) if x["extracted"] else None for x in g],
                                    [x["correct"] for x in g]) for g in groups.values()]
            e[f"maj@{K}"] = round(mean([1.0 if m else 0.0 for m in maj]), 4)
        e["truncated_rate"] = round(mean([1.0 if r["finish_reason"] == "length" else 0.0 for r in rs]), 4)
        fmt_ok = {"boxed"} if rs[0]["task"] == "math" else {"fenced", "fenced_entry_point"}
        e["format_follow_rate"] = round(mean([1.0 if r["extract_method"] in fmt_ok else 0.0 for r in rs]), 4)
        e["status_counts"] = dict(sorted(_count(r["status"] for r in rs).items()))
        e["mean_tokens_correct"] = round(mean([r["n_tokens"] for r in rs if r["correct"]]), 1)
        e["mean_tokens_wrong"] = round(mean([r["n_tokens"] for r in rs if not r["correct"]]), 1)

        sig = [_signals(r) for r in rs]
        labels = [r["correct"] for r in rs]
        e["untrained_signal_auroc"] = {
            name: (None if (a := auroc([s[name] for s in sig], labels)) is None else round(a, 4))
            for name in sig[0]
        }

        if rs[0]["task"] == "math":
            e.update(_probe_stats(rs, positions))
        out["datasets"][ds] = e
    return out


def _count(xs):
    c: dict = {}
    for x in xs:
        c[x] = c.get(x, 0) + 1
    return c


def _probe_stats(rs: list[dict], positions: list[int]) -> dict:
    curve = []
    for c in positions:
        hits = [r["probe_correct"][r["probe_positions"].index(c)] for r in rs if c in r["probe_positions"][:-1]]
        if hits:
            curve.append({"stop_after_tokens": c, "candidates_still_running": len(hits),
                          "forced_answer_accuracy": round(mean([1.0 if h else 0.0 for h in hits]), 4)})
    end_agree = mean([1.0 if (r["probe_correct"][-1] == r["correct"]) else 0.0 for r in rs if r["probe_correct"]])

    # ORACLE early stopping: for a candidate that ends correct, find the earliest checkpoint
    # after which every forced answer is correct. An oracle could stop there with no loss.
    used, needed, early = 0, 0, 0
    for r in rs:
        if not r["correct"] or not r["probe_correct"]:
            continue
        n = r["n_tokens"]
        earliest = n
        for c, ok in reversed(list(zip(r["probe_positions"], r["probe_correct"]))):
            if not ok:
                break
            earliest = c
        used += n
        needed += earliest
        early += earliest < n
    return {
        "probe_curve": curve,
        "forced_end_answer_matches_natural": round(end_agree, 4),
        "oracle_early_stop": {
            "correct_candidates": sum(1 for r in rs if r["correct"]),
            "could_stop_early_fraction": round(early / max(1, sum(1 for r in rs if r["correct"])), 4),
            "token_savings_on_correct_answers": round(1 - needed / used, 4) if used else None,
        },
    }


def acceptance(report: dict) -> dict:
    res = {"schema_valid": report["labeling"]["schema_errors"] == 0}
    for ds, e in report["datasets"].items():
        K = e["samples_per_problem"]
        ok = e["status_counts"].get("error", 0) == 0 and e[f"pass@{K}"] >= e["pass@1"]
        if "forced_end_answer_matches_natural" in e:
            ok &= e["forced_end_answer_matches_natural"] >= 0.8
        res[ds] = ok
    res["overall"] = all(res.values())
    return {k: ("PASS" if v else "FAIL") for k, v in res.items()}
