"""Where tokens come from. The engine talks to a backend through four batched calls:

    advance(steps)   continue each answer by up to `max_new` tokens (stops early at end-of-text)
    probe(steps, c)  force an answer after the first c tokens ("I have to stop here ... \\boxed{")
    observe(steps,c) exact full-vocabulary statistics + hidden states (only for v2 / free / seq)
    text(step)       the answer text written so far

Two backends:
  ReplayBackend  serves RECORDED answers from Phase 2 traces (and Phase 4 re-encode files) and
                 charges time with a GPU cost model. CPU only, deterministic: used for the
                 replay-parity proof and for big load sweeps on a laptop.
  VLLMBackend    a real GPU: vLLM generates in chunks (prefix caching makes continuing a
                 sequence cheap); an optional Hugging Face "observer" re-encodes a sequence at a
                 checkpoint to get the exact entropy and hidden states the v2/free/seq controllers need.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..traces.backends import stable_seed
from ..traces.collect import PROBE_SUFFIX, CollectConfig

DEFAULTS = CollectConfig(selections=[])   # sampling settings must match Phase 2 collection


def _datasets_in(run_dir: Path) -> set[str]:
    """Datasets present in a run's labeled (or raw) shards: a run can be collected in several steps."""
    import pyarrow.parquet as pq

    out: set[str] = set()
    for sub in ("labeled", "shards"):
        for f in sorted((Path(run_dir) / sub).glob("*.parquet")):
            out |= set(pq.read_table(f, columns=["dataset"]).column("dataset").to_pylist())
        if out:
            break
    return out


@dataclass
class Decoding:
    """Checkpoints and token budgets: must be the ones the controller was trained with.
    Both can differ per dataset (runs/main: math to 2,048 tokens with 19 checkpoints; runs/code:
    LeetCode with 1,024 code tokens; MBPP with 768)."""
    checkpoints: list[int] = field(default_factory=lambda: list(DEFAULTS.probe_positions))
    max_tokens: dict = field(default_factory=lambda: {"math": DEFAULTS.max_tokens_math,
                                                      "code": DEFAULTS.max_tokens_code})
    probe_max_tokens: int = DEFAULTS.probe_max_tokens
    per_dataset: dict = field(default_factory=dict)              # dataset -> max tokens
    per_dataset_checkpoints: dict = field(default_factory=dict)  # dataset -> checkpoints

    def budget(self, dataset: str, task: str) -> int:
        return int(self.per_dataset.get(dataset, self.max_tokens[task]))

    def next_checkpoint(self, c: int, task: str, dataset: str = "") -> int:
        mx = self.budget(dataset, task)
        if task == "code":
            return mx
        cks = self.per_dataset_checkpoints.get(dataset, self.checkpoints)
        return min(next((p for p in cks if p > c), mx), mx)

    @classmethod
    def from_run(cls, run_dir: Path) -> Decoding:
        return cls.from_runs([run_dir])

    @classmethod
    def from_runs(cls, run_dirs) -> Decoding:
        """Read the collection settings of every trace run (run.json), per dataset."""
        d = cls()
        probe_max = set()
        for rd in run_dirs:
            f = Path(rd) / "run.json"
            if not f.exists():
                continue
            c = json.loads(f.read_text()).get("config", {})
            cks = [int(x) for x in c.get("probe_positions", d.checkpoints)]
            probe_max.add(int(c.get("probe_max_tokens", d.probe_max_tokens)))
            datasets = {sel[0] for sel in c.get("selections", [])} | _datasets_in(rd)
            for ds in sorted(datasets):
                task = "math" if ds in ("gsm8k", "math") else "code"
                mx = int(c.get(f"max_tokens_{task}", d.max_tokens[task]))
                if d.per_dataset.get(ds, mx) != mx or d.per_dataset_checkpoints.get(ds, cks) != cks:
                    raise SystemExit(f"dataset {ds} was collected with different settings in different runs")
                d.per_dataset[ds] = mx
                d.per_dataset_checkpoints[ds] = cks
        if len(probe_max) > 1:
            raise SystemExit(f"the runs used different probe lengths: {probe_max}")
        if probe_max:
            d.probe_max_tokens = next(iter(probe_max))
        return d


@dataclass
class Step:
    """One answer ("branch") being written."""
    uid: str
    sample: int                 # which answer of the request (replay: which recorded sample)
    task: str
    prompt_ids: list[int]
    gen_ids: list[int] = field(default_factory=list)
    seed: int = 0


@dataclass
class StepOut:
    token_ids: list[int]
    chosen: list[float]
    ranks: list[int]
    topk: list[list[float]]
    eos: bool                   # the model ended the answer


@dataclass
class Timing:
    """GPU cost model for the replay backend: a decode step of B sequences takes
    a + b*B seconds; prefill costs `prefill` s/token; the HF observer `observe` s/token.
    Defaults are rough T4 numbers for a 1.5B model; `serve-bench --backend vllm` measures the
    real ones and writes timing.json, which the replay backend can then load."""
    a: float = 0.022
    b: float = 0.00035
    prefill: float = 0.00004
    observe: float = 0.00015

    def decode(self, steps: int, batch: int) -> float:
        return steps * (self.a + self.b * batch) if batch else 0.0

    @classmethod
    def load(cls, path: Path | None) -> Timing:
        if path is None or not Path(path).exists():
            return cls()
        d = json.loads(Path(path).read_text())
        return cls(**{k: float(d[k]) for k in ("a", "b", "prefill", "observe") if k in d})


# ============================================================================ replay

class ReplayBackend:
    name = "replay"

    def __init__(self, run_dirs: list[Path], uids: set[str] | None = None, reenc_dirs: list[Path] | None = None,
                 timing: Timing | None = None, log=print, realtime: bool = False):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        self.timing = timing or Timing()
        self.realtime = realtime  # sleep for the modeled GPU time (HTTP demo feels like a real GPU)
        self.decoding = Decoding.from_runs(run_dirs)
        self.rows: dict[tuple[str, int], dict] = {}
        cols = ["uid", "dataset", "split", "task", "sample_idx", "prompt_n_tokens", "token_ids", "text", "n_tokens",
                "chosen_logprobs", "chosen_ranks", "topk_logprobs", "probe_positions", "probe_texts",
                "probe_mean_logprobs", "probe_answers", "probe_correct", "correct", "extracted", "finish_reason"]
        files = [f for rd in run_dirs for f in sorted((Path(rd) / "labeled").glob("*.parquet"))]
        if not files:
            raise SystemExit(f"no labeled traces under {run_dirs}")
        for f in files:
            t = pq.read_table(f, columns=cols)
            if uids is not None:
                t = t.filter(pc.is_in(t["uid"], value_set=__import__("pyarrow").array(sorted(uids))))
            for r in t.to_pylist():
                self.rows[(r["uid"], int(r["sample_idx"]))] = r
        self.samples: dict[str, list[int]] = defaultdict(list)
        for (u, j) in sorted(self.rows):
            self.samples[u].append(j)
        self.obs: dict[tuple[str, int], dict] = {}
        if reenc_dirs:
            self._load_reencode(reenc_dirs, set(self.samples))
        log(f"  replay backend: {len(self.samples)} problems, {len(self.rows)} recorded answers"
            + (f", re-encode data for {len(self.obs)}" if reenc_dirs else ""))

    def _load_reencode(self, dirs, want: set[str]) -> None:
        for f in sorted(fl for d in dirs for fl in Path(d).glob("*.npz")):
            with np.load(f) as z:
                uid = z["uid"]
                if not any(str(u) in want for u in uid):
                    continue
                sidx, cko, pos, hid, tko, ent, mlp = (z[k] for k in ("sample_idx", "ck_offsets", "positions", "hidden",
                                                                     "tok_offsets", "ent", "maxlp"))
                for j in range(len(uid)):
                    if str(uid[j]) not in want:
                        continue
                    p = pos[cko[j]: cko[j + 1]]
                    self.obs[(str(uid[j]), int(sidx[j]))] = {
                        "ent": ent[tko[j]: tko[j + 1]].copy(), "maxlp": mlp[tko[j]: tko[j + 1]].copy(),
                        "hidden": {int(c): hid[cko[j] + k].copy() for k, c in enumerate(p)}}

    # ---------------------------------------------------------------- engine calls
    def row(self, s: Step) -> dict:
        return self.rows[(s.uid, s.sample)]

    def prompt_len(self, uid: str) -> int:
        return int(self.rows[(uid, self.samples[uid][0])]["prompt_n_tokens"])

    def advance(self, steps: list[Step], max_new: list[int], charge: bool = True) -> tuple[list[StepOut], float]:
        outs, longest, new_prefill = [], 0, 0
        for s, m in zip(steps, max_new):
            r = self.row(s)
            a = len(s.gen_ids)
            b = min(a + m, r["n_tokens"])
            if a == 0:
                new_prefill += r["prompt_n_tokens"]
            outs.append(StepOut(list(r["token_ids"][a:b]), list(r["chosen_logprobs"][a:b]),
                                list(r["chosen_ranks"][a:b]), [list(x) for x in r["topk_logprobs"][a:b]],
                                eos=b >= r["n_tokens"] and r["finish_reason"] != "length"))
            longest = max(longest, b - a)
        if not charge:
            return outs, 0.0
        return outs, self._t(self.timing.decode(longest, len(steps)) + self.timing.prefill * new_prefill)

    def _t(self, seconds: float) -> float:
        if self.realtime:
            time.sleep(seconds)
        return seconds

    def run(self, steps: list[Step], max_new: list[int], probe_steps: list[Step], probe_cs: list[int]):
        """ONE batched GPU call: decode chunks AND forced-answer probes together. Decode is memory-bound,
        so extra sequences in the batch are cheap; a separate probe call would stall every request."""
        outs, _ = self.advance(steps, max_new, charge=False)
        pres, _ = self.probe(probe_steps, probe_cs, charge=False)
        longest = max([len(o.token_ids) for o in outs] + ([self.decoding.probe_max_tokens] if probe_steps else []),
                      default=0)
        prefill = sum(self.row(s)["prompt_n_tokens"] for s in steps if not s.gen_ids)
        return outs, pres, self._t(self.timing.decode(longest, len(steps) + len(probe_steps))
                                   + self.timing.prefill * prefill)

    def probe(self, steps: list[Step], cs: list[int], charge: bool = True) -> tuple[list[tuple[str, float]], float]:
        res = []
        for s, c in zip(steps, cs):
            r = self.row(s)
            i = list(r["probe_positions"]).index(c)
            res.append(("\\boxed{" + r["probe_texts"][i], float(r["probe_mean_logprobs"][i])))
        if not charge:
            return res, 0.0
        return res, self._t(self.timing.decode(self.decoding.probe_max_tokens, len(steps)) if steps else 0.0)

    def observe(self, steps: list[Step], cs: list[int]) -> tuple[list[tuple], float]:
        res, toks = [], 0
        for s, c in zip(steps, cs):
            o = self.obs.get((s.uid, s.sample))
            if o is None or c not in o["hidden"]:
                raise KeyError(f"no re-encode data for {s.uid} sample {s.sample} at checkpoint {c}")
            res.append((o["ent"], o["maxlp"], o["hidden"][c]))
            toks += self.row(s)["prompt_n_tokens"] + c   # the observer re-encodes prompt + answer so far
        return res, self._t(self.timing.observe * toks)

    def text(self, s: Step) -> str:
        return self.row(s)["text"]

    def label(self, s: Step, c: int, finished: bool) -> bool:
        r = self.row(s)
        if finished:
            return bool(r["correct"])
        return bool(r["probe_correct"][list(r["probe_positions"]).index(c)])


# ============================================================================ vLLM (GPU)

class VLLMBackend:
    """Real generation. `observer=True` also loads the model in Hugging Face transformers to
    compute exact entropy + hidden states at checkpoints (the same Reencoder code as Phase 4)."""
    name = "vllm"

    def __init__(self, model: str, observer_layers: list[int] | None = None, seed: int = 1234,
                 gpu_memory_utilization: float | None = None, max_model_len: int = 4096, log=print,
                 decoding: Decoding | None = None):
        from ..traces.backends import VLLMBackend as _V

        if gpu_memory_utilization is None:
            gpu_memory_utilization = 0.55 if observer_layers else 0.85
        self.v = _V(model, seed=seed, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization)
        self.seed = seed
        self.decoding = decoding or Decoding()
        self.suffix = self.v.encode(PROBE_SUFFIX)
        self.enc = None
        if observer_layers:
            from ..traces.reencode import Reencoder

            self.enc = Reencoder(model, layers=",".join(str(x) for x in observer_layers))
            log(f"  observer: HF {model} on {self.enc.device}, layers {self.enc.layers}")
        self.calls: list[dict] = []   # timing log -> fit_timing()

    def encode_chat(self, prompt: str) -> list[int]:
        return self.v.encode_chat(prompt)

    def _sync(self):
        try:
            import torch
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass

    def advance(self, steps: list[Step], max_new: list[int]) -> tuple[list[StepOut], float]:
        from vllm import SamplingParams

        if not steps:
            return [], 0.0
        t0 = time.perf_counter()
        params = [SamplingParams(n=1, temperature=DEFAULTS.temperature, top_p=DEFAULTS.top_p, max_tokens=m,
                                 logprobs=DEFAULTS.logprobs, seed=stable_seed(s.seed, s.uid, s.sample, len(s.gen_ids)))
                  for s, m in zip(steps, max_new)]
        outs = self.v.llm.generate(self.v._prompts([s.prompt_ids + s.gen_ids for s in steps]), params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            ids = list(c.token_ids)
            chosen, ranks, topk = self.v._signals(ids, c.logprobs, DEFAULTS.logprobs)
            res.append(StepOut(ids, chosen, ranks, topk, eos=(c.finish_reason == "stop")))
        dt = time.perf_counter() - t0
        longest = max((len(r.token_ids) for r in res), default=0)
        self.calls.append({"kind": "decode", "batch": len(steps), "steps": longest, "seconds": dt})
        return res, dt

    def run(self, steps: list[Step], max_new: list[int], probe_steps: list[Step], probe_cs: list[int]):
        """Decode chunks and probes in ONE vLLM generate call (mixed sampling parameters)."""
        from vllm import SamplingParams

        if not steps and not probe_steps:
            return [], [], 0.0
        t0 = time.perf_counter()
        prompts = [s.prompt_ids + s.gen_ids for s in steps] + \
                  [s.prompt_ids + s.gen_ids[:c] + self.suffix for s, c in zip(probe_steps, probe_cs)]
        params = [SamplingParams(n=1, temperature=DEFAULTS.temperature, top_p=DEFAULTS.top_p, max_tokens=m,
                                 logprobs=DEFAULTS.logprobs, seed=stable_seed(s.seed, s.uid, s.sample, len(s.gen_ids)))
                  for s, m in zip(steps, max_new)]
        params += [SamplingParams(temperature=0.0, max_tokens=self.decoding.probe_max_tokens, logprobs=1)
                   for _ in probe_steps]
        outs = self.v.llm.generate(self.v._prompts(prompts), params, use_tqdm=False)
        dec, pro = [], []
        for o in outs[: len(steps)]:
            c = o.outputs[0]
            ids = list(c.token_ids)
            chosen, ranks, topk = self.v._signals(ids, c.logprobs, DEFAULTS.logprobs)
            dec.append(StepOut(ids, chosen, ranks, topk, eos=(c.finish_reason == "stop")))
        for o in outs[len(steps):]:
            c = o.outputs[0]
            chosen, _, _ = self.v._signals(list(c.token_ids), c.logprobs, 1)
            lps = [x for x in chosen if x == x]
            pro.append(("\\boxed{" + c.text, sum(lps) / len(lps) if lps else float("nan")))
        dt = time.perf_counter() - t0
        steps_run = max([len(d.token_ids) for d in dec] + ([self.decoding.probe_max_tokens] if pro else []), default=0)
        self.calls.append({"kind": "decode", "batch": len(prompts), "steps": steps_run, "seconds": dt})
        return dec, pro, dt

    def probe(self, steps: list[Step], cs: list[int]) -> tuple[list[tuple[str, float]], float]:
        from vllm import SamplingParams

        if not steps:
            return [], 0.0
        t0 = time.perf_counter()
        params = SamplingParams(temperature=0.0, max_tokens=DEFAULTS.probe_max_tokens, logprobs=1)
        outs = self.v.llm.generate(self.v._prompts([s.prompt_ids + s.gen_ids[:c] + self.suffix
                                                    for s, c in zip(steps, cs)]), params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            chosen, _, _ = self.v._signals(list(c.token_ids), c.logprobs, 1)
            lps = [x for x in chosen if x == x]
            res.append(("\\boxed{" + c.text, sum(lps) / len(lps) if lps else float("nan")))
        dt = time.perf_counter() - t0
        self.calls.append({"kind": "probe", "batch": len(steps), "steps": DEFAULTS.probe_max_tokens, "seconds": dt})
        return res, dt

    def observe(self, steps: list[Step], cs: list[int]) -> tuple[list[tuple], float]:
        from ..traces.reencode import make_batches

        if not steps:
            return [], 0.0
        if self.enc is None:
            raise RuntimeError("this controller needs hidden states: start the vLLM backend with the observer")
        t0 = time.perf_counter()
        seqs = [s.prompt_ids + s.gen_ids[:c] for s, c in zip(steps, cs)]
        res: list = [None] * len(steps)
        for b in make_batches([len(x) for x in seqs], 8192):
            out = self.enc.run_batch([seqs[i] for i in b], [len(steps[i].prompt_ids) for i in b],
                                     [steps[i].gen_ids[:cs[i]] for i in b], [[cs[i]] for i in b])
            for i, o in zip(b, out):
                res[i] = (o["ent"], o["maxlp"], o["hidden"][0])
        self._sync()
        dt = time.perf_counter() - t0
        self.calls.append({"kind": "observe", "batch": len(steps), "tokens": sum(len(x) for x in seqs), "seconds": dt})
        return res, dt

    def text(self, s: Step) -> str:
        return self.v.decode(s.gen_ids)

    def label(self, s: Step, c: int, finished: bool):
        return None  # live: verified by the verifier after the answer is returned


def fit_timing(calls: list[dict]) -> dict:
    """Least-squares fit of the replay cost model from a real run's call log."""
    dec = [c for c in calls if c["kind"] in ("decode", "probe") and c["steps"] > 0]
    out = {}
    if len(dec) >= 3:
        A = np.asarray([[c["steps"], c["steps"] * c["batch"]] for c in dec], float)
        y = np.asarray([c["seconds"] for c in dec], float)
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        out.update({"a": float(max(a, 1e-4)), "b": float(max(b, 0.0)), "decode_calls": len(dec)})
    obs = [c for c in calls if c["kind"] == "observe"]
    if obs:
        out["observe"] = float(sum(c["seconds"] for c in obs) / max(sum(c["tokens"] for c in obs), 1))
    return out


__all__ = ["Decoding", "ReplayBackend", "Step", "StepOut", "Timing", "VLLMBackend", "fit_timing"]
