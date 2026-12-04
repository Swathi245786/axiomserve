# Phase 2: collecting traces (what the LLM did, token by token)

## Why this phase exists

The controller (Phase 3) has to learn one skill: *look at the LLM while it is generating and
predict whether more compute will help.* To learn that, it needs examples, lots of them:

> "Here is everything the model did on this problem. Here is whether its answer turned
> out correct. Here is what it would have answered if we had stopped it earlier."

Phase 2 produces exactly those examples. It is split in two, on purpose:

| Part | Where | Why there |
|---|---|---|
| **2a collect** (`axiom collect`) | Colab GPU | running the LLM needs a GPU |
| **2b label** (`axiom label`) | your Mac | code answers must be *executed*, and the Docker sandbox from Phase 1 is the safe place to do it |

The LLM itself is **frozen**. We never change its weights. Everything we train later is our own model.

## Key ideas

**Candidates (K samples per problem).** For each problem we sample K = 4 answers with
temperature 0.7, so they differ. This lets us measure pass@1 (one try), pass@4 (any of four
tries) and maj@4 (majority vote). These are the fixed-budget baselines the controller must beat.

**Per-token signals.** For every generated token we save:
- `chosen_logprobs`: how confident the model was in the token it picked
- `chosen_ranks`: whether it picked its top choice (1) or a lower one
- `topk_logprobs`: the 5 most likely options at that step

From these we can compute entropy ("how unsure was it?") and many other features.

**Probes (forced early answers).** For math, at checkpoints of 32, 64, 128, … tokens we take the
answer *so far*, append *"I have to stop here. My final answer is \boxed{"* and let the model
finish greedily. This answers the key question: **would stopping here have been safe?**
These become the labels for the controller's STOP / CONTINUE decision.

**Raw vs processed probabilities.** Signals come from the model's *raw* distribution (before
temperature / top-p), so they describe the model and not our sampling settings.

**Determinism.** Every problem gets a fixed seed (`sha256(seed, uid)`), and problem selection
uses a fixed hash order. Asking for more problems later only *adds* problems.

**Resumable shards.** Results are saved in shards of 50 problems. Each shard is written to a
temporary file and then renamed, so a shard is either complete or absent. If Colab disconnects,
run the same command again and finished shards are skipped.

## Three interchangeable backends

| Backend | What it is | Used for |
|---|---|---|
| `vllm` | high-throughput GPU serving engine (continuous batching, prefix caching) | the real runs |
| `hf` | plain Hugging Face transformers | fallback if vLLM will not install |
| `fake` | a pretend model with scripted answers | tests and dry runs on a laptop |

Prefix caching matters for probes: each probe shares a long prefix with its candidate, so
vLLM reuses the already-computed attention state instead of recomputing it.

## The trace file (one row per candidate)

`uid, dataset, split, task, sample_idx, model, prompt_n_tokens, token_ids, text, finish_reason,
n_tokens, chosen_logprobs, chosen_ranks, topk_logprobs, probe_positions, probe_texts,
probe_mean_logprobs` (see `traces/schema.py`). Labeling adds `correct, status, extracted,
extract_method, probe_correct, probe_answers`.

## What the report tells us (`runs/<name>/phase2_report.json`)

- **pass@1 / pass@K / maj@K**: how good the fixed-budget strategies are
- **truncated_rate**: how often answers hit the token budget (too high means the budget is too small)
- **format_follow_rate**: how often the model used `\boxed{}` / a code block as asked
- **untrained_signal_auroc**: how well single raw signals (average confidence, entropy, …)
  already separate right from wrong answers. 0.5 = useless, 1.0 = perfect. If these are
  above 0.5, a learned controller has something to work with.
- **probe_curve**: accuracy of the forced answer after 32, 64, 128, … tokens
- **oracle_early_stop**: if a perfect controller stopped each correct answer at the earliest
  safe checkpoint, how many tokens would it save? This is the **upper bound** on what
  AxiomServe can gain from early stopping.

## Acceptance criteria

| Check | Requirement |
|---|---|
| Unit tests | all pass (`uv run pytest`) |
| Reproducibility | Colab-built datasets are byte-identical to the Mac-built ones |
| Collection | pilot run finishes; throughput (tokens/s) recorded |
| Schema | 0 schema errors (lengths match, log-probs ≤ 0, top-k sorted, probes end at the answer) |
| Labels | 0 verifier errors; pass@K ≥ pass@1 |
| Probe sanity | forced answer at the very end matches the natural answer ≥ 80% of the time |
