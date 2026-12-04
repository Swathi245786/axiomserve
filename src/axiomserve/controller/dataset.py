"""Build the controller's training data from labeled Phase 2 runs.

Data is split BY PROBLEM, never by row: all candidates and checkpoints of one problem land
in the same split. (Rows of the same problem are highly similar; splitting them apart would
let the model "recognise" a problem it saw in training and inflate the scores.)

Splits used in Phase 3:
  train  - problems from the dataset's train split           -> fit the model
  calib  - half of the val problems (hash-chosen)            -> early stopping + calibration
  eval   - the other half of the val problems                -> every number we report
  The official TEST splits are not touched until the final evaluation (Phase 7).

If a run has no val problems (the pilot run), train problems are hash-split 70/15/15
instead, and the report says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..data.splits import _bucket
from .features import FEATURE_NAMES, FEATURE_VERSION, candidate_examples

SPLIT_SEED = 20261129


@dataclass
class ExampleSet:
    X: np.ndarray          # (rows, features) float32
    y_stop: np.ndarray     # (rows,) float32 0/1
    y_final: np.ndarray    # (rows,) float32 0/1
    remain: np.ndarray     # (rows,) float32  log1p(tokens left)
    c: np.ndarray          # checkpoint position (tokens generated so far)
    n: np.ndarray          # total tokens of the candidate
    finished: np.ndarray   # bool
    probe: np.ndarray      # bool: a probe was run at this checkpoint
    uid: np.ndarray        # problem id (str)
    dataset: np.ndarray    # str
    sample_idx: np.ndarray # int
    answer: np.ndarray     # str: normalized answer returned if we stop here
    part: np.ndarray       # str: train / calib / eval

    def subset(self, mask) -> ExampleSet:
        return ExampleSet(**{k: getattr(self, k)[mask] for k in self.__dataclass_fields__})

    def __len__(self):
        return len(self.y_stop)


def _part_for(uid: str, split: str, has_val: bool) -> str:
    if has_val:
        if split == "train":
            return "train"
        return "calib" if _bucket(uid, SPLIT_SEED) < 0.5 else "eval"
    b = _bucket(uid, SPLIT_SEED)
    return "train" if b < 0.70 else ("calib" if b < 0.85 else "eval")


def build_examples(run_dirs: list[Path], log=print) -> tuple[ExampleSet, dict]:
    files = []
    for rd in run_dirs:
        files += sorted((Path(rd) / "labeled").glob("*.parquet"))
    if not files:
        raise SystemExit("no labeled shards found - run `axiom label --run ...` first")

    # which (dataset) have val problems? decided per dataset
    splits_seen: dict[str, set] = {}
    for f in files:
        t = pq.read_table(f, columns=["dataset", "split"])
        for ds, sp in zip(t.column("dataset").to_pylist(), t.column("split").to_pylist()):
            splits_seen.setdefault(ds, set()).add(sp)
    has_val = {ds: "val" in s for ds, s in splits_seen.items()}

    cols: dict[str, list] = {k: [] for k in ExampleSet.__dataclass_fields__ if k != "X"}
    X: list[list[float]] = []
    for i, f in enumerate(files, 1):
        for row in pq.read_table(f).to_pylist():
            if row["split"] == "test":
                continue  # never touch test data in Phase 3
            part = _part_for(row["uid"], row["split"], has_val[row["dataset"]])
            for ex in candidate_examples(row):
                X.append(ex["x"])
                cols["y_stop"].append(ex["y_stop"])
                cols["y_final"].append(ex["y_final"])
                cols["remain"].append(ex["remain"])
                cols["c"].append(ex["c"])
                cols["n"].append(ex["n"])
                cols["finished"].append(ex["finished"])
                cols["probe"].append(ex["probe"])
                cols["uid"].append(row["uid"])
                cols["dataset"].append(row["dataset"])
                cols["sample_idx"].append(row["sample_idx"])
                cols["answer"].append(ex["answer"])
                cols["part"].append(part)
        if i % 20 == 0 or i == len(files):
            log(f"  features: {i}/{len(files)} shards, {len(X)} examples")

    es = ExampleSet(
        X=np.asarray(X, dtype=np.float32),
        y_stop=np.asarray(cols["y_stop"], dtype=np.float32),
        y_final=np.asarray(cols["y_final"], dtype=np.float32),
        remain=np.asarray(cols["remain"], dtype=np.float32),
        c=np.asarray(cols["c"], dtype=np.int32),
        n=np.asarray(cols["n"], dtype=np.int32),
        finished=np.asarray(cols["finished"], dtype=bool),
        probe=np.asarray(cols["probe"], dtype=bool),
        uid=np.asarray(cols["uid"]),
        dataset=np.asarray(cols["dataset"]),
        sample_idx=np.asarray(cols["sample_idx"], dtype=np.int32),
        answer=np.asarray(cols["answer"]),
        part=np.asarray(cols["part"]),
    )
    info = {
        "feature_version": FEATURE_VERSION, "features": FEATURE_NAMES,
        "runs": [str(r) for r in run_dirs], "shards": len(files),
        "split_mode": {ds: ("val split -> calib/eval halves" if v else "train hash-split 70/15/15")
                       for ds, v in has_val.items()},
        "examples": {p: int((es.part == p).sum()) for p in ("train", "calib", "eval")},
        "problems": {p: int(len(set(es.uid[es.part == p]))) for p in ("train", "calib", "eval")},
    }
    return es, info


def save_examples(es: ExampleSet, info: dict, path: Path) -> None:
    np.savez_compressed(path, **{k: getattr(es, k) for k in es.__dataclass_fields__})
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))


def load_examples(path: Path) -> tuple[ExampleSet, dict]:
    z = np.load(path, allow_pickle=False)
    es = ExampleSet(**{k: z[k] for k in ExampleSet.__dataclass_fields__})
    return es, json.loads(path.with_suffix(".json").read_text())
