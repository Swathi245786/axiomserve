"""Phase 2a: run the frozen LLM over many problems and save everything it did ("traces").

For each problem we sample K answers ("candidates") with a generous token budget and
record per-token signals (see backends.py). For math we also record PROBES:

    A probe asks: "if we had stopped this candidate after c tokens, what would its
    answer have been?" We take the prompt + the first c generated tokens, append
    "... my final answer is \\boxed{" and let the model finish greedily for a few tokens.

Probes at c = 32, 64, 128, ... give the training labels for the controller's most
important decision, STOP NOW vs KEEP THINKING (Phase 3).

Output layout (one run folder):
    runs/<name>/run.json                     config, environment, per-shard timing
    runs/<name>/shards/<ds>_<split>_0000.parquet   one row per candidate

Shards are written atomically (write to .tmp, then rename). Re-running the same command
skips finished shards, so a Colab disconnect only loses the shard in progress.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..data import store
from ..data.splits import _bucket
from ..types import Problem
from .backends import stable_seed
from .schema import ROW_SCHEMA, rows_to_table

PROBE_SUFFIX = "\n\nI have to stop here. My final answer is \\boxed{"


@dataclass
class CollectConfig:
    selections: list[tuple[str, str, int]]          # (dataset, split, how many problems)
    samples_per_problem: int = 4                     # K
    max_tokens_math: int = 1024
    max_tokens_code: int = 768
    temperature: float = 0.7
    top_p: float = 0.95
    logprobs: int = 5                                # k in top-k
    probe_positions: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 384, 512, 768])
    probe_max_tokens: int = 24
    shard_size: int = 50                             # problems per shard
    seed: int = 1234


def parse_selections(spec: str) -> list[tuple[str, str, int]]:
    """'gsm8k:train:150,math:train:150' -> [('gsm8k','train',150), ('math','train',150)]
    Use 0 for "all problems in that split"."""
    out = []
    for part in spec.split(","):
        ds, split, n = part.strip().split(":")
        out.append((ds, split, int(n)))
    return out


def select_problems(problems: list[Problem], limit: int, seed: int) -> list[Problem]:
    """A fixed pseudo-random order (hash of seed + uid). Taking the first N is a random
    sample that never changes, and asking for more later only ADDS problems."""
    ordered = sorted(problems, key=lambda p: (_bucket(p.uid, seed), p.uid))
    return ordered if limit <= 0 else ordered[:limit]


def probe_positions_for(n_tokens: int, positions: list[int]) -> list[int]:
    """Checkpoints strictly inside the answer, plus the very end (a forced answer at the end
    should match the natural answer - a useful sanity check)."""
    return [c for c in positions if c < n_tokens] + [n_tokens]


def _shard_rows(backend, problems: list[Problem], cfg: CollectConfig) -> tuple[list[dict], dict]:
    t0 = time.perf_counter()
    prompt_ids = [backend.encode_chat(p.prompt) for p in problems]
    rows: list[dict] = []
    stats = {"problems": len(problems), "candidates": 0, "gen_tokens": 0, "probe_requests": 0}

    # group by token budget (math vs code) so each generate() call is one big batch
    for task, budget in (("math", cfg.max_tokens_math), ("code", cfg.max_tokens_code)):
        idx = [i for i, p in enumerate(problems) if p.task == task]
        if not idx:
            continue
        seeds = [stable_seed(cfg.seed, problems[i].uid) for i in idx]
        outs = backend.sample([prompt_ids[i] for i in idx], cfg.samples_per_problem, budget,
                              cfg.temperature, cfg.top_p, cfg.logprobs, seeds)
        for i, samples in zip(idx, outs):
            p = problems[i]
            for j, s in enumerate(samples):
                rows.append({
                    "uid": p.uid, "dataset": p.dataset, "split": p.split, "task": p.task,
                    "sample_idx": j, "model": backend.model_id,
                    "prompt_n_tokens": len(prompt_ids[i]), "token_ids": s.token_ids, "text": s.text,
                    "finish_reason": s.finish_reason, "n_tokens": len(s.token_ids),
                    "chosen_logprobs": s.chosen_logprobs, "chosen_ranks": s.chosen_ranks,
                    "topk_logprobs": s.topk_logprobs,
                    "probe_positions": [], "probe_texts": [], "probe_mean_logprobs": [],
                    "_prompt_ids": prompt_ids[i],
                })
                stats["gen_tokens"] += len(s.token_ids)

    # probes (math only): stop after c tokens and force an answer
    suffix = backend.encode(PROBE_SUFFIX)
    requests, owners = [], []
    for r_i, r in enumerate(rows):
        if r["task"] != "math":
            continue
        for c in probe_positions_for(r["n_tokens"], cfg.probe_positions):
            requests.append(r["_prompt_ids"] + r["token_ids"][:c] + suffix)
            owners.append((r_i, c))
    if requests:
        outs = backend.greedy(requests, cfg.probe_max_tokens)
        for (r_i, c), o in zip(owners, outs):
            row = rows[r_i]
            row["probe_positions"].append(c)
            row["probe_texts"].append(o.text)
            lps = [x for x in o.token_logprobs if x == x]  # drop NaN
            row["probe_mean_logprobs"].append(sum(lps) / len(lps) if lps else float("nan"))
    stats["probe_requests"] = len(requests)
    for r in rows:
        r.pop("_prompt_ids")
    stats["candidates"] = len(rows)
    elapsed = max(time.perf_counter() - t0, 1e-3)
    stats["seconds"] = round(elapsed, 3)
    stats["gen_tokens_per_s"] = round(stats["gen_tokens"] / elapsed, 1)
    return rows, stats


def _env_info(backend) -> dict:
    info = dict(getattr(backend, "info", {}))
    info.update({"python": platform.python_version(), "platform": platform.platform()})
    return info


def collect(backend, data_dir: Path, out_dir: Path, cfg: CollectConfig, log=print) -> dict:
    out_dir = Path(out_dir)
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    cfg_dict = asdict(cfg) | {"selections": [list(s) for s in cfg.selections]}
    if run:
        # Resuming is allowed (and so is asking for MORE problems), but every other setting
        # must match, otherwise one run folder would mix two different experiments.
        old = run.get("config", {})
        diff = [k for k in cfg_dict if k != "selections" and old.get(k) != cfg_dict[k]]
        if diff or run.get("model") != backend.model_id:
            raise SystemExit(f"{out_dir} already holds a run with different settings {diff or ['model']}. "
                             "Use a new --out folder, or the same settings to resume.")
    run.update({"config": cfg_dict, "model": backend.model_id, "environment": _env_info(backend)})
    run.setdefault("shards", {})

    planned = []
    for ds, split, limit in cfg.selections:
        problems = store.load_split(data_dir, ds, split)
        chosen = select_problems(problems, limit, cfg.seed)
        if hasattr(backend, "register_problems"):
            backend.register_problems(chosen)
        for s in range(0, len(chosen), cfg.shard_size):
            planned.append((f"{ds}_{split}_{s // cfg.shard_size:04d}", chosen[s: s + cfg.shard_size]))

    done = skipped = 0
    for i, (name, probs) in enumerate(planned, 1):
        path = shard_dir / f"{name}.parquet"
        # A shard is done only if it holds every problem it should. (If you later ask for
        # MORE problems, the old last shard was partly filled and must be redone.)
        if path.exists() and run["shards"].get(name, {}).get("problems") == len(probs):
            skipped += 1
            continue
        log(f"[{i}/{len(planned)}] shard {name}: {len(probs)} problems x {cfg.samples_per_problem} samples")
        rows, stats = _shard_rows(backend, probs, cfg)
        table = rows_to_table(rows)
        tmp = path.with_suffix(".tmp")
        import pyarrow.parquet as pq
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)  # atomic: a shard file is either complete or absent
        run["shards"][name] = stats
        run_path.write_text(json.dumps(run, indent=2))
        log(f"    {stats['gen_tokens']} tokens in {stats['seconds']}s "
            f"({stats['gen_tokens_per_s']} tok/s), {stats['probe_requests']} probes")
        done += 1

    totals = {"shards_total": len(planned), "shards_written_now": done, "shards_skipped": skipped}
    s = run["shards"].values()
    totals["gen_tokens"] = sum(x["gen_tokens"] for x in s)
    totals["seconds"] = round(sum(x["seconds"] for x in s), 1)
    totals["gen_tokens_per_s"] = round(totals["gen_tokens"] / max(totals["seconds"], 1e-9), 1)
    totals["candidates"] = sum(x["candidates"] for x in s)
    run["totals"] = totals
    run_path.write_text(json.dumps(run, indent=2))
    return run


__all__ = ["CollectConfig", "collect", "parse_selections", "select_problems", "ROW_SCHEMA"]
