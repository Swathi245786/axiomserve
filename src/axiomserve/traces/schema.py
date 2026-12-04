"""The exact columns of a trace file, and a validator that checks every row is sane.

Parquet is a compressed column format (like a typed spreadsheet). One row = one candidate
answer. List columns hold one value per generated token.
"""

from __future__ import annotations

import math

import pyarrow as pa

f32, i32 = pa.float32(), pa.int32()

ROW_SCHEMA = pa.schema([
    ("uid", pa.string()), ("dataset", pa.string()), ("split", pa.string()), ("task", pa.string()),
    ("sample_idx", i32), ("model", pa.string()),
    ("prompt_n_tokens", i32),
    ("token_ids", pa.list_(i32)),
    ("text", pa.string()),
    ("finish_reason", pa.string()),
    ("n_tokens", i32),
    ("chosen_logprobs", pa.list_(f32)),
    ("chosen_ranks", pa.list_(i32)),
    ("topk_logprobs", pa.list_(pa.list_(f32))),
    ("probe_positions", pa.list_(i32)),
    ("probe_texts", pa.list_(pa.string())),
    ("probe_mean_logprobs", pa.list_(f32)),
])


def rows_to_table(rows: list[dict]) -> pa.Table:
    cols = {name: [r[name] for r in rows] for name in ROW_SCHEMA.names}
    return pa.Table.from_pydict(cols, schema=ROW_SCHEMA)


def validate_rows(rows: list[dict], k: int) -> list[str]:
    """Return a list of problems found (empty list = all good)."""
    errors: list[str] = []
    seen = set()
    for r in rows:
        tag = f"{r['uid']}#{r['sample_idx']}"
        if (r["uid"], r["sample_idx"]) in seen:
            errors.append(f"{tag}: duplicate row")
        seen.add((r["uid"], r["sample_idx"]))
        n = r["n_tokens"]
        for col in ("token_ids", "chosen_logprobs", "chosen_ranks", "topk_logprobs"):
            if len(r[col]) != n:
                errors.append(f"{tag}: len({col})={len(r[col])} but n_tokens={n}")
        lps = [x for x in r["chosen_logprobs"] if not math.isnan(x)]
        if len(lps) < n:
            errors.append(f"{tag}: {n - len(lps)} tokens have no logprob")
        if any(x > 1e-4 for x in lps):
            errors.append(f"{tag}: a log-probability is > 0 (impossible)")
        for t, row in enumerate(r["topk_logprobs"]):
            if len(row) != k or any(a < b - 1e-6 for a, b in zip(row, row[1:])):
                errors.append(f"{tag}: top-k at token {t} is not {k} sorted values")
                break
            if lps and t < len(r["chosen_logprobs"]) and row and r["chosen_logprobs"][t] > row[0] + 1e-3:
                errors.append(f"{tag}: chosen token beats the top-1 at token {t}")
                break
        if r["finish_reason"] not in ("stop", "length"):
            errors.append(f"{tag}: unexpected finish_reason {r['finish_reason']!r}")
        if r["task"] == "math":
            pos = r["probe_positions"]
            if not pos or pos[-1] != n or pos != sorted(pos):
                errors.append(f"{tag}: probe positions {pos} must be increasing and end at {n}")
            if not (len(pos) == len(r["probe_texts"]) == len(r["probe_mean_logprobs"])):
                errors.append(f"{tag}: probe columns have different lengths")
        if len(errors) > 50:
            errors.append("... (stopping after 50 errors)")
            break
    return errors
