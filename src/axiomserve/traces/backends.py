"""Generation backends: the code that actually runs the (frozen) LLM.

All three backends offer the same small interface, so the collector does not care which
one is running:

    encode_chat(user_prompt) -> token ids of the full chat prompt
    encode(text) / decode(ids)
    sample(prompt_ids, n, ...) -> for each prompt, n sampled answers with per-token signals
    greedy(prompt_ids, max_tokens) -> one short deterministic continuation per prompt

* `VLLMBackend`  - fast GPU serving engine (continuous batching, prefix caching). Colab.
* `HFBackend`    - plain Hugging Face transformers. Slower, but works on any GPU/CPU.
                   It is the fallback if vLLM cannot be installed.
* `FakeBackend`  - no model at all. Produces scripted answers so the whole pipeline can be
                   tested on a laptop in seconds (used by the unit tests).

The per-token "signals" we record for every generated token t:
  chosen_logprob[t]  log-probability the model gave to the token it actually produced
  chosen_rank[t]     1 = it was the model's top choice, 2 = second choice, ...
  topk_logprobs[t]   the k highest log-probabilities at that step (sorted, highest first)
These are the raw material for the controller's features in Phase 3.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Sample:
    token_ids: list[int]
    text: str
    chosen_logprobs: list[float]
    chosen_ranks: list[int]
    topk_logprobs: list[list[float]]
    finish_reason: str  # "stop" (model finished) or "length" (hit the token budget)


@dataclass
class ProbeOut:
    text: str
    token_logprobs: list[float] = field(default_factory=list)


def stable_seed(*parts: Any) -> int:
    """Turn any values into a fixed 31-bit seed (same on every machine)."""
    h = hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# vLLM
# --------------------------------------------------------------------------- #

class VLLMBackend:
    name = "vllm"

    def __init__(self, model: str, seed: int = 1234, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.85, dtype: str | None = None,
                 enforce_eager: bool = False):
        import torch
        import vllm
        from vllm import LLM

        if dtype is None:
            # bfloat16 needs an Ampere-or-newer GPU (A100, L4). Older GPUs (T4) use float16.
            major, _ = torch.cuda.get_device_capability()
            dtype = "bfloat16" if major >= 8 else "half"
        self.llm = LLM(model=model, dtype=dtype, seed=seed, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True,
                       enforce_eager=enforce_eager)
        self.tok = self.llm.get_tokenizer()
        self.model_id = model
        self.info = {"backend": "vllm", "vllm": vllm.__version__, "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name(0), "dtype": dtype,
                     "max_model_len": max_model_len, "enforce_eager": enforce_eager}

    # tokenization -----------------------------------------------------------
    def encode_chat(self, user_prompt: str) -> list[int]:
        text = self.tok.apply_chat_template([{"role": "user", "content": user_prompt}],
                                            tokenize=False, add_generation_prompt=True)
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # generation -------------------------------------------------------------
    @staticmethod
    def _prompts(prompt_ids: list[list[int]]):
        try:
            from vllm.inputs import TokensPrompt
            return [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
        except ImportError:  # older vLLM
            return [{"prompt_token_ids": ids} for ids in prompt_ids]

    @staticmethod
    def _signals(token_ids, logprobs, k: int):
        chosen, ranks, topk = [], [], []
        for pos, tid in enumerate(token_ids):
            d = logprobs[pos] if logprobs is not None and pos < len(logprobs) else None
            if not d:
                chosen.append(float("nan"))
                ranks.append(-1)
                topk.append([])
                continue
            entry = d.get(tid)
            chosen.append(float(entry.logprob) if entry is not None else float("nan"))
            rank = getattr(entry, "rank", None) if entry is not None else None
            ranks.append(int(rank) if rank is not None else -1)
            # the dict holds the top-k tokens PLUS the chosen token if it was outside the top-k
            vals = [(getattr(v, "rank", None), float(v.logprob)) for v in d.values()]
            ranked = [lp for r, lp in vals if r is not None and r <= k]
            if len(ranked) < min(k, len(vals)):
                ranked = [lp for _, lp in vals]
            topk.append(sorted(ranked, reverse=True)[:k])
        return chosen, ranks, topk

    def sample(self, prompt_ids, n, max_tokens, temperature, top_p, logprobs, seeds):
        from vllm import SamplingParams

        params = [SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                                 logprobs=logprobs, seed=s) for s in seeds]
        outs = self.llm.generate(self._prompts(prompt_ids), params, use_tqdm=True)
        results = []
        for o in outs:
            samples = []
            for c in o.outputs:
                ids = list(c.token_ids)
                chosen, ranks, topk = self._signals(ids, c.logprobs, logprobs)
                samples.append(Sample(ids, c.text, chosen, ranks, topk, c.finish_reason or "stop"))
            results.append(samples)
        return results

    def greedy(self, prompt_ids, max_tokens):
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=1)
        outs = self.llm.generate(self._prompts(prompt_ids), params, use_tqdm=True)
        res = []
        for o in outs:
            c = o.outputs[0]
            chosen, _, _ = self._signals(list(c.token_ids), c.logprobs, 1)
            res.append(ProbeOut(c.text, chosen))
        return res


# --------------------------------------------------------------------------- #
# Hugging Face transformers (fallback)
# --------------------------------------------------------------------------- #

class HFBackend:
    name = "hf"

    def __init__(self, model: str, seed: int = 1234, dtype: str | None = None,
                 device: str | None = None, probe_batch_size: int = 16):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            if self.device == "cuda":
                major, _ = torch.cuda.get_device_capability()
                dtype = "bfloat16" if major >= 8 else "float16"
            else:
                dtype = "float32"
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval()
        self.model_id = model
        self.probe_batch_size = probe_batch_size
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        self.eos_ids = {e for e in eos + [self.tok.eos_token_id] if e is not None}
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else next(iter(self.eos_ids))
        torch.manual_seed(seed)
        self.info = {"backend": "hf", "transformers": transformers.__version__,
                     "torch": torch.__version__, "device": self.device, "dtype": dtype,
                     "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None}

    def encode_chat(self, user_prompt: str) -> list[int]:
        text = self.tok.apply_chat_template([{"role": "user", "content": user_prompt}],
                                            tokenize=False, add_generation_prompt=True)
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def _cut(self, seq: list[int]) -> tuple[list[int], str]:
        """Keep tokens up to and including the first end-of-sequence token."""
        for i, t in enumerate(seq):
            if t in self.eos_ids:
                return seq[: i + 1], "stop"
        return seq, "length"

    def sample(self, prompt_ids, n, max_tokens, temperature, top_p, logprobs, seeds):
        torch = self.torch
        results = []
        for ids, seed in zip(prompt_ids, seeds):
            torch.manual_seed(seed)
            inp = torch.tensor([ids], device=self.device)
            with torch.no_grad():
                out = self.model.generate(
                    inp, attention_mask=torch.ones_like(inp), do_sample=True, temperature=temperature,
                    top_p=top_p, top_k=0, max_new_tokens=max_tokens, num_return_sequences=n,
                    return_dict_in_generate=True, output_logits=True, pad_token_id=self.pad_id)
            gen = out.sequences[:, len(ids):].tolist()
            steps = len(out.logits)
            per = [([], [], []) for _ in range(n)]
            for t in range(steps):
                lp = torch.log_softmax(out.logits[t].float(), dim=-1)          # (n, vocab), RAW logits
                top_v, _ = lp.topk(logprobs, dim=-1)
                for i in range(n):
                    if t >= len(gen[i]):
                        continue
                    tid = gen[i][t]
                    c = lp[i, tid]
                    per[i][0].append(float(c))
                    per[i][1].append(int((lp[i] > c).sum()) + 1)
                    per[i][2].append([float(x) for x in top_v[i]])
            samples = []
            for i in range(n):
                toks, reason = self._cut(gen[i])
                L = len(toks)
                samples.append(Sample(toks, self.decode(toks), per[i][0][:L], per[i][1][:L],
                                      per[i][2][:L], reason))
            results.append(samples)
        return results

    def greedy(self, prompt_ids, max_tokens):
        torch = self.torch
        res: list[ProbeOut] = []
        for b in range(0, len(prompt_ids), self.probe_batch_size):
            batch = prompt_ids[b: b + self.probe_batch_size]
            width = max(len(x) for x in batch)
            inp = torch.tensor([[self.pad_id] * (width - len(x)) + x for x in batch], device=self.device)
            mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch], device=self.device)
            with torch.no_grad():
                out = self.model.generate(inp, attention_mask=mask, do_sample=False,
                                          max_new_tokens=max_tokens, return_dict_in_generate=True,
                                          output_logits=True, pad_token_id=self.pad_id)
            gen = out.sequences[:, width:].tolist()
            for i, seq in enumerate(gen):
                toks, _ = self._cut(seq)
                lps = [float(torch.log_softmax(out.logits[t][i].float(), -1)[tok])
                       for t, tok in enumerate(toks)]
                res.append(ProbeOut(self.decode(toks), lps))
        return res


# --------------------------------------------------------------------------- #
# Fake (for tests and dry runs)
# --------------------------------------------------------------------------- #

class FakeBackend:
    """A pretend model. Tokens are bytes. For each registered problem it writes the gold
    answer with probability `skill`, otherwise a wrong one. Correct answers get higher
    log-probabilities, so the pipeline's statistics have something to find."""

    name = "fake"

    def __init__(self, skill: float = 0.6, seed: int = 1234):
        self.skill = skill
        self.seed = seed
        self.model_id = "fake/model"
        self.info = {"backend": "fake"}
        self._problems: dict[str, Any] = {}

    def register_problems(self, problems) -> None:
        for p in problems:
            self._problems[p.prompt] = p

    def encode_chat(self, user_prompt: str) -> list[int]:
        return list(f"<user>{user_prompt}<assistant>".encode())

    def encode(self, text: str) -> list[int]:
        return list(text.encode())

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", "replace")

    def _problem_for(self, ids):
        text = self.decode(ids)
        user = text.split("<user>", 1)[-1].split("<assistant>", 1)[0]
        return self._problems.get(user)

    def sample(self, prompt_ids, n, max_tokens, temperature, top_p, logprobs, seeds):
        results = []
        for ids, seed in zip(prompt_ids, seeds):
            p = self._problem_for(ids)
            out = []
            for j in range(n):
                rng = random.Random(seed * 1000 + j)
                good = rng.random() < self.skill
                if p is not None and p.task == "code":
                    body = p.reference_solution if good else "def broken():\n    return None"
                    text = f"Here is the code.\n```python\n{body}\n```"
                else:
                    ref = p.reference_answer if p is not None else "0"
                    ans = ref if good else f"{ref}+1"
                    text = "Let me think step by step. " * rng.randint(2, 6) + f"So \\boxed{{{ans}}}."
                toks = self.encode(text)
                reason = "stop"
                if len(toks) > max_tokens:
                    toks, reason = toks[:max_tokens], "length"
                base = -0.2 if good else -0.9
                chosen = [min(0.0, base + rng.gauss(0, 0.3)) for _ in toks]
                topk = [sorted([0.0 if c == 0 else c] + [c - 1 - i for i in range(logprobs - 1)],
                               reverse=True) for c in chosen]
                ranks = [1 if c > -0.5 else 2 for c in chosen]
                out.append(Sample(toks, self.decode(toks), chosen, ranks, topk, reason))
            results.append(out)
        return results

    def greedy(self, prompt_ids, max_tokens):
        res = []
        for ids in prompt_ids:
            text = self.decode(ids)
            p = self._problem_for(ids)
            ref = p.reference_answer if p is not None and p.reference_answer else "0"
            from ..verify.math_extract import extract_boxed

            written = text.split("<assistant>", 1)[-1].rsplit("\n\nI have to stop here", 1)[0]
            already = extract_boxed(written)
            # pretend: the longer the model has reasoned, the more likely the forced answer is right
            frac = min(1.0, text.count("step by step") / 4)
            rng = random.Random(stable_seed(text))
            if already is not None:
                ans = already  # like a real model: repeat the answer it already wrote
            else:
                ans = ref if rng.random() < 0.3 + 0.6 * frac else "7"
            res.append(ProbeOut(f"{ans}}}.", [-0.1 - (1 - frac) * math.e / 10]))
        return res


def make_backend(name: str, model: str | None = None, seed: int = 1234, **kw):
    if name == "vllm":
        return VLLMBackend(model, seed=seed, **kw)
    if name == "hf":
        return HFBackend(model, seed=seed, **kw)
    if name == "fake":
        return FakeBackend(seed=seed, **kw)
    raise ValueError(f"unknown backend {name}")
