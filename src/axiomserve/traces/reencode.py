"""Phase 4a: one teacher-forced pass over every recorded answer (GPU, Colab).

"Teacher forcing" = feed the model the prompt plus the answer it ALREADY wrote, in one
forward pass, instead of generating again. Because a transformer is causal, the state at
position t only depends on tokens <= t, so this reproduces exactly what the model "was
thinking" at every step of the original generation, but in a fraction of the time and with
no randomness.

From that pass we keep:
  hidden states  - the model's internal vectors (1,536 numbers each for Qwen2.5-1.5B) at
                   every checkpoint, for a middle layer and the last layer. Phase 4b trains a
                   probe on them.
  exact signals  - for EVERY generated token, the entropy and top-token log-probability over
                   the full 151,936-token vocabulary, computed by the Triton kernel
                   (gpu/entropy_kernel.py). Phase 2 only had a top-5 approximation.
  lp_tf          - the log-probability of the token that was actually written. Comparing it
                   with what vLLM reported during generation is a built-in correctness check
                   of this whole pass.

Output: <out>/<shard>.npz per trace shard (resumable) and <out>/reencode.json (summary).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..data import store

COLUMNS = ["uid", "dataset", "split", "task", "sample_idx", "token_ids", "chosen_logprobs",
           "n_tokens", "probe_positions", "prompt_n_tokens"]


def checkpoints_for(row: dict) -> list[int]:
    """Same checkpoints the controller uses (controller/features.py)."""
    return [int(c) for c in row["probe_positions"]] if row["task"] == "math" else [int(row["n_tokens"])]


def resolve_layers(spec: str, n_layers: int) -> list[int]:
    """'mid,last' or '14,28' -> hidden_states indices (0 = embeddings, n_layers = last layer)."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        out.append(n_layers // 2 if part == "mid" else n_layers if part == "last" else int(part))
    if any(not 0 <= x <= n_layers for x in out):
        raise SystemExit(f"layers must be within 0..{n_layers}")
    return out


def make_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Group sequences of similar length (sorted) so that batch_size * longest <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * max(lengths[j] for j in cur + [i]) > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


class Reencoder:
    def __init__(self, model_name: str, layers: str = "mid,last", device: str | None = None,
                 stats_backend: str = "auto", lm_head_chunk: int = 2048):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # older transformers call it torch_dtype
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        n_layers = self.model.config.num_hidden_layers
        self.layers = resolve_layers(layers, n_layers)
        self.decoder = self.model.get_decoder()
        self.lm_head = self.model.get_output_embeddings()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.stats_backend = stats_backend
        self.chunk = lm_head_chunk
        self.model_name = model_name
        self.info = {"model": model_name, "device": self.device, "dtype": str(dtype),
                     "layers": self.layers, "num_hidden_layers": n_layers,
                     "hidden_size": self.model.config.hidden_size}

    def encode_chat(self, user_prompt: str) -> list[int]:
        text = self.tok.apply_chat_template([{"role": "user", "content": user_prompt}],
                                            tokenize=False, add_generation_prompt=True)
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def run_batch(self, seqs: list[list[int]], prompt_lens: list[int], gens: list[list[int]],
                  ckpts: list[list[int]]) -> list[dict]:
        from ..gpu.entropy_kernel import vocab_stats

        torch = self.torch
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for b, s in enumerate(seqs):  # right padding: real tokens keep positions 0..len-1
            ids[b, : len(s)] = torch.tensor(s)
            mask[b, : len(s)] = 1
        with torch.no_grad():
            out = self.decoder(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                               output_hidden_states=True)
            hs = out.hidden_states
            last = out.last_hidden_state
            results = []
            for b in range(len(seqs)):
                P, n = prompt_lens[b], len(gens[b])
                idx = torch.tensor([max(0, P + c - 1) for c in ckpts[b]], device=self.device)
                hidden = torch.stack([hs[layer][b, idx] for layer in self.layers], dim=1)  # (ck, L, d)
                ent, maxlp, lp, margin, topk = [], [], [], [], []
                if n:
                    rows = last[b, P - 1: P + n - 1]               # state that PREDICTS each written token
                    tgt = torch.tensor(gens[b], device=self.device)
                    for i in range(0, n, self.chunk):
                        logits = self.lm_head(rows[i: i + self.chunk]).contiguous()
                        st = vocab_stats(logits, self.stats_backend)
                        # gather first, THEN convert: avoids a float32 copy of the whole logits chunk
                        chosen = logits.gather(1, tgt[i: i + self.chunk, None]).squeeze(1).float()
                        ent.append(st["entropy"])
                        maxlp.append(st["max_logprob"])
                        margin.append(st["margin"])
                        topk.append(st["topk_mass"])
                        lp.append(chosen - st["lse"])
                cat = (lambda xs: torch.cat(xs).float().cpu().numpy()) if n else (lambda xs: np.zeros(0, np.float32))
                results.append({"hidden": hidden.to(torch.float16).cpu().numpy(),
                                "ent": cat(ent), "maxlp": cat(maxlp), "lp_tf": cat(lp),
                                "margin": cat(margin), "top5": cat(topk)})
        return results


def reencode_run(run_dir: Path, data_dir: Path, out_dir: Path, enc: Reencoder, max_batch_tokens: int = 8192,
                 limit_shards: int | None = None, log=print) -> dict:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = {}
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    for ds, splits in manifest["datasets"].items():
        for split in splits:
            for p in store.load_split(data_dir, ds, split):
                problems[p.uid] = p
    prompt_cache: dict[str, list[int]] = {}
    summary_path = out_dir / "reencode.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"shards": {}}
    summary["encoder"] = enc.info

    shards = sorted((run_dir / "shards").glob("*.parquet"))
    if limit_shards:
        shards = shards[:limit_shards]  # quick smoke test
    for si, path in enumerate(shards, 1):
        target = out_dir / f"{path.stem}.npz"
        if target.exists():
            continue
        t0 = time.perf_counter()
        rows = pq.read_table(path, columns=COLUMNS).to_pylist()
        seqs, plens, gens, ckpts, mism = [], [], [], [], 0
        for r in rows:
            if r["uid"] not in prompt_cache:
                prompt_cache[r["uid"]] = enc.encode_chat(problems[r["uid"]].prompt)
            p = prompt_cache[r["uid"]]
            mism += len(p) != r["prompt_n_tokens"]
            seqs.append(p + list(r["token_ids"]))
            plens.append(len(p))
            gens.append(list(r["token_ids"]))
            ckpts.append(checkpoints_for(r))
        res: list[dict | None] = [None] * len(rows)
        for batch in make_batches([len(s) for s in seqs], max_batch_tokens):
            outs = enc.run_batch([seqs[i] for i in batch], [plens[i] for i in batch],
                                 [gens[i] for i in batch], [ckpts[i] for i in batch])
            for i, o in zip(batch, outs):
                res[i] = o
        tok_off = np.cumsum([0] + [len(g) for g in gens]).astype(np.int64)
        ck_off = np.cumsum([0] + [len(c) for c in ckpts]).astype(np.int64)
        arrays = {
            "uid": np.asarray([r["uid"] for r in rows]),
            "sample_idx": np.asarray([r["sample_idx"] for r in rows], np.int32),
            "ck_offsets": ck_off, "positions": np.asarray([c for cs in ckpts for c in cs], np.int32),
            "hidden": np.concatenate([o["hidden"] for o in res]).astype(np.float16),
            "tok_offsets": tok_off,
            "ent": np.concatenate([o["ent"] for o in res]).astype(np.float32),
            "maxlp": np.concatenate([o["maxlp"] for o in res]).astype(np.float32),
            "lp_tf": np.concatenate([o["lp_tf"] for o in res]).astype(np.float32),
            "margin": np.concatenate([o["margin"] for o in res]).astype(np.float32),   # exact top-1 - top-2
            "top5": np.concatenate([o["top5"] for o in res]).astype(np.float32),       # exact top-5 mass
            "lp_vllm": np.asarray([x for r in rows for x in r["chosen_logprobs"]], np.float32),
        }
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, target)  # atomic: a shard file is complete or absent
        d = np.abs(arrays["lp_tf"] - arrays["lp_vllm"])
        secs = time.perf_counter() - t0
        summary["shards"][path.stem] = {
            "candidates": len(rows), "tokens": int(tok_off[-1]), "checkpoints": int(ck_off[-1]),
            "prompt_len_mismatches": mism, "seconds": round(secs, 2),
            "lp_abs_diff_median": round(float(np.median(d)), 5) if len(d) else None,
            "lp_abs_diff_p99": round(float(np.percentile(d, 99)), 5) if len(d) else None,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        log(f"[{si}/{len(shards)}] {path.stem}: {len(rows)} answers, {int(tok_off[-1])} tokens in {secs:.1f}s, "
            f"|lp_tf - lp_vllm| median {summary['shards'][path.stem]['lp_abs_diff_median']}")

    s = summary["shards"].values()
    tok = sum(x["tokens"] for x in s)
    sec = sum(x["seconds"] for x in s)
    meds = [x["lp_abs_diff_median"] for x in s if x["lp_abs_diff_median"] is not None]
    summary["totals"] = {
        "shards": len(summary["shards"]), "shards_expected": len(shards), "tokens": tok,
        "seconds": round(sec, 1), "tokens_per_s": round(tok / max(sec, 1e-9), 1),
        "prompt_len_mismatches": sum(x["prompt_len_mismatches"] for x in s),
        "lp_abs_diff_median_of_shards": round(float(np.median(meds)), 5) if meds else None,
    }
    summary["acceptance"] = {
        "all_shards_done": summary["totals"]["shards"] == len(shards),
        "prompts_match_generation": summary["totals"]["prompt_len_mismatches"] == 0,
        # teacher forcing must reproduce what vLLM saw (small fp16 numeric differences allowed)
        "logprobs_match_generation": meds != [] and float(np.median(meds)) <= 0.05,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary
