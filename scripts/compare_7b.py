"""Paired 1.5B vs 7B comparison on the problems both runs answered.

Usage:  uv run python scripts/compare_7b.py [runs_dir] [small_run] [big_run]
Defaults: runs, main, q7b. Writes reports/phase7/q7b_compare.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["uid", "dataset", "sample_idx", "n_tokens", "correct", "extracted", "finish_reason"]
METRICS = ("p1", "maj", "any", "tok", "trunc")


def load(run_dir: Path) -> pd.DataFrame:
    return pd.concat(pd.read_parquet(p, columns=COLS) for p in sorted((run_dir / "labeled").glob("*.parquet")))


def majority_correct(answers: list, correct: list) -> bool:
    """Majority vote over extracted answers; ties keep the earliest answer (same rule as the engine)."""
    valid = [(a, c) for a, c in zip(answers, correct) if a not in (None, "", "None")]
    if not valid:
        return correct[0]
    counts = Counter(a for a, _ in valid)
    top = max(counts.values())
    winner = next(a for a, _ in valid if counts[a] == top)
    return next(c for a, c in valid if a == winner)


def per_problem(df: pd.DataFrame, uids: set) -> pd.DataFrame:
    rows = {}
    for uid, g in df[df.uid.isin(uids)].groupby("uid"):
        g = g.sort_values("sample_idx")
        corr = g.correct.astype(bool).tolist()
        ans = [None if a is None else str(a) for a in g.extracted]
        rows[uid] = {"ds": g.dataset.iloc[0], "p1": float(np.mean(corr)), "maj": majority_correct(ans, corr),
                     "any": any(corr), "tok": float(g.n_tokens.mean()), "agree": len(set(ans)) == 1,
                     "trunc": float((g.finish_reason == "length").mean())}
    return pd.DataFrame.from_dict(rows, orient="index")


def bootstrap(x, rng, n=2000):
    x = np.asarray(x, float)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    small_name = sys.argv[2] if len(sys.argv) > 2 else "main"
    big_name = sys.argv[3] if len(sys.argv) > 3 else "q7b"
    small, big = load(runs / small_name), load(runs / big_name)
    uids = set(small.uid) & set(big.uid)
    S, B = per_problem(small, uids), per_problem(big, uids)
    rng = np.random.default_rng(0)
    res = {"shared_problems": len(uids)}
    for run, name in ((small_name, "small"), (big_name, "big")):
        totals = json.loads((runs / run / "run.json").read_text())["totals"]
        res[f"{name}_tokens_per_s"] = totals["gen_tokens_per_s"]
    for ds in sorted(B.ds.unique()):
        b = B[B.ds == ds]
        s = S.loc[b.index]
        r = {"n": len(b)}
        for k in METRICS:
            r[k] = {"small": bootstrap(s[k], rng), "big": bootstrap(b[k], rng),
                    "diff": bootstrap(b[k].astype(float).values - s[k].astype(float).values, rng)}
        gain_s = s.maj.astype(float) - s.p1
        gain_b = b.maj.astype(float) - b.p1
        r["maj_gain"] = {"small": bootstrap(gain_s, rng), "big": bootstrap(gain_b, rng),
                         "diff": bootstrap(gain_b.values - gain_s.values, rng)}
        r["all_agree"] = {"small": bootstrap(s.agree, rng), "big": bootstrap(b.agree, rng)}
        res[ds] = r
        print(f"\n{ds} ({len(b)} shared problems)")
        for k, v in r.items():
            if k != "n":
                print(f"  {k:10s} " + "  ".join(f"{m}: {t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]" for m, t in v.items()))
    print(f"\ntokens/s: {small_name} {res['small_tokens_per_s']}  {big_name} {res['big_tokens_per_s']}")
    out = Path("reports/phase7/q7b_compare.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
