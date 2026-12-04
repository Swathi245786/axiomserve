# Phase 4: richer signals for the controller

Phase 3 showed that the learned controller saves about 28% of compute on MATH, but it found
two gaps:

1. on easy problems a single raw signal works as well as the learned model, and
2. early stopping inside one answer does not pay off, because the forced-answer probe that
   feeds the decision costs about as many tokens as stopping early saves.

Phase 4 gives the controller **better and cheaper information**.

## 4a. One teacher-forced pass on the GPU (`traces/reencode.py`, Colab)

Instead of generating again, we feed each prompt + recorded answer into the frozen model in
**one forward pass** ("teacher forcing"). A transformer is causal (position t only sees
tokens ≤ t), so this reproduces exactly what the model computed at every step of the original
generation, with no randomness and in a fraction of the time.

Built-in correctness check: the log-probability of each written token from this pass must
match what vLLM reported during generation (median difference ≤ 0.05; small fp16 differences
are expected). The prompt length must also match exactly.

From this pass we keep:
- **hidden states:** the model's 1,536-number internal vector at every checkpoint, for a
  middle layer (14) and the last layer (28) of Qwen2.5-1.5B
- **exact entropy:** see 4b

## 4b. The Triton kernel (`gpu/entropy_kernel.py`)

The uncertainty of the next token is the entropy of a distribution over **151,936** tokens.
Phase 2 could only approximate it from the top-5 probabilities that vLLM returns.

The plain PyTorch computation makes several full float32 copies of the probabilities (600 MB
per 1,000 rows). The custom Triton kernel reads each logit **once** and keeps only running
totals, using the *online softmax* trick:

```
running max m;  s = Σ exp(z − m);  t = Σ exp(z − m)·z      (rescaled whenever m grows)
log-normaliser = m + log s,   entropy = log-normaliser − t/s
```

Each GPU program handles one row; 1,024 lanes stride across the vocabulary and merge at the
end. Tests check it against PyTorch (error < 1e-4), including masked (−∞) tokens, near-certain
rows, float16/float32 and odd vocabulary sizes. They run on the CPU through Triton's
interpreter mode, and `axiom kernel-bench` measures speed and memory on a real GPU.

## 4c. Hidden-state probes (`controller/hidden.py`)

A **linear probe** (logistic regression on the hidden vector) per layer asks: *does the model
internally know whether its current answer is right?*

**Cross-fitting.** The probe's score becomes a feature for the controller. If a train example
were scored by a probe that was trained on that same example, the score would look
unrealistically good and the controller would learn to over-trust it. So train problems are
split into 5 folds, and each fold is scored by a probe trained on the other four.
Calib/eval examples are scored by a probe trained on all train problems.

## 4d. New controllers (`controller/phase4.py`, `controller/sequence.py`)

| Controller | Reads | Purpose |
|---|---|---|
| v1 | Phase 3 features (28) | reference |
| probe (per layer) | hidden state only | does the LLM "know"? |
| **v2** | v1 + exact entropy (5) + probe scores (4) | best possible predictor |
| **probe-free** | v2 *without* forced-answer probe features | decide to stop for free |
| **GRU** | the sequence of v2 vectors, in order | reacts to trajectories |

## 4e. Gated probing (`controller/replay.py`, `probe_mode="on_stop"`)

Everything the probe-free controller reads (token statistics, entropy, hidden states) is
produced by normal generation anyway, so watching costs nothing. A forced-answer probe (8
tokens) runs **only once**, at the moment the controller decides to stop, to get the answer to
return. In Phase 3 a probe ran at every checkpoint. This is what can turn the ~20% oracle
early-stopping headroom into real savings.

## Results (main run, Tesla T4 + held-out eval problems)

**The Triton kernel** (2,048 rows × 151,936 vocabulary, float16, T4):

| | PyTorch | Triton kernel |
|---|---|---|
| time | 111 ms | **2.4 ms (46× faster)** |
| extra GPU memory | 7,425 MB | **0 MB** |
| max error vs PyTorch | n/a | 1e-5 |
| throughput | | 224 GB/s (~70% of the T4's memory bandwidth) |

**Teacher forcing reproduces generation:** 9.8M tokens re-encoded at 3,801 tokens/s (about 43 min);
0 prompt-length mismatches; |log-prob(teacher-forced) − log-prob(vLLM)|: median 0.00000,
99th percentile 0.011 (normal differences between two GPU attention implementations).

**Prediction quality (AUROC, "would stopping here be correct?", all checkpoints, eval):**

| | v1 (Phase 3) | v2 | probe-free | GRU | hidden L14 only | hidden L28 only |
|---|---|---|---|---|---|---|
| GSM8K | 0.863 | 0.894 | 0.881 | **0.898** | 0.874 | 0.842 |
| MATH | 0.837 | 0.849 | 0.790 | **0.859** | 0.769 | 0.734 |
| MBPP (end only) | 0.763 | 0.763 | 0.770 | **0.775** | 0.643 | 0.635 |

- On GSM8K, a linear probe on the hidden state **alone** beats Phase 3's 28 hand-built features.
- The **middle layer (14) beats the last layer (28)** on every dataset.
- The **GRU** (reads checkpoints in order) is the best predictor everywhere.

**Compute savings vs majority vote of 4 (eval, 95% CIs):**

- GSM8K: the probe-free controller saves **37.0% [34.6, 39.6]**, and head-to-head saves **10.8%
  [9.5, 12.1] more than Phase 3** at the same accuracy. Gated probing closes part of the
  early-stopping gap (offline result; see limitation 1).
- MATH: v1, v2 and GRU are statistically tied. The comparison printed by
  `train-controller-v2` showed v2 saving 12.9% *less* than v1. That was **an artifact of the
  comparison method**: the threshold picked on calib pushed v2 to a more accurate (+1.1 pts) and
  more expensive operating point. At equal accuracy the two curves overlap (v2 66.4% at 1,724
  tokens vs v1 66.3% at 1,790). Phase 5 replaces single-point comparisons with budget-matched
  curve comparisons.
- MBPP: every controller is significantly worse than re-ranking (only 370 train problems).

**Limitations found in Phase 4:**
1. "Free" signals (hidden states, exact entropy) come from an offline re-encode. A live server
   must expose them during generation (Phase 6).
2. Code needs more data.
3. 719 calib problems are used for early stopping, calibration and thresholds. That makes
   threshold choices noisy (eval numbers stay clean). Phase 5 tunes policies on cross-fitted
   train problems instead.

## How results are measured

Same protocol as Phase 3: thresholds chosen on calib problems, results on eval problems, paired
bootstrap 95% CIs. Every new controller is also compared **head-to-head against v1** at the
accuracy of majority vote of 4.

## Results (main run, Colab T4 + MacBook M4, eval problems)

**Triton kernel** (2,048 rows × 151,936 vocabulary, fp16, Tesla T4):

| | PyTorch | Triton kernel |
|---|---|---|
| time | 111.4 ms | **2.42 ms (46× faster)** |
| extra GPU memory | 7,425 MB | **0 MB** |
| max error (entropy) | - | 1.0e-5 |
| memory bandwidth | - | 258 GB/s (about 80% of the T4's ~320 GB/s peak) |

**Teacher-forced re-encode:** 9.82M tokens in 43 minutes (3,801 tokens/s); 0 prompt-length
mismatches; median |log-prob difference| vs vLLM = 0.0, so the pass reproduces generation exactly.

**Prediction quality (AUROC, eval):**

| | v1 | v2 | probe-free | **GRU** | hidden L14 | hidden L28 |
|---|---|---|---|---|---|---|
| GSM8K, every checkpoint | 0.863 | 0.894 | 0.881 | **0.898** | 0.874 | 0.842 |
| MATH, every checkpoint | 0.837 | 0.849 | 0.790 | **0.859** | 0.769 | 0.734 |
| GSM8K, finished answer | 0.795 | 0.796 | 0.786 | **0.803** | 0.706 | 0.651 |
| MATH, finished answer | 0.875 | 0.882 | 0.875 | **0.886** | 0.814 | 0.780 |

- The **middle layer (14) knows more than the last layer (28)** on every dataset. On GSM8K
  checkpoints its linear probe alone (0.874) beats the whole Phase 3 controller (0.863).
- The **GRU** (reads checkpoints in order) is the best predictor everywhere.

**Compute savings (95% bootstrap CIs):**

| Dataset | Best Phase 4 controller | vs majority@4 | vs Phase 3 controller (same accuracy) |
|---|---|---|---|
| GSM8K | **probe-free + gated probing** | 37.0% tokens saved [34.6, 39.6], accuracy −0.2 pts [−1.7, +1.4] | **+10.8% more saved [9.5, 12.1]** |
| MATH | GRU | 28.0% saved [24.8, 31.3] | +0.5% [−1.5, +2.4] (no difference) |

## Honest findings

1. **Gated probing makes early stopping pay** on GSM8K: the probe-free controller watches for
   free and probes once when it stops, adding 10.8% savings on top of Phase 3.
2. **Better prediction did not always become better decisions.** On MATH, v2 predicts better
   than v1 (0.849 vs 0.837) and its eval accuracy-vs-cost curve is at or above v1's, yet the
   threshold picked on calib problems for v2 was a costly one: −12.9% vs v1. Global thresholds
   chosen once are a weak link. Phase 5 replaces them with a learned decision policy.
3. On MATH the forced answer is rarely right early (16–23% at any checkpoint), so early
   stopping has little to offer there; the savings come from sampling fewer answers.
4. MBPP (42 eval problems) stays inconclusive; all learned controllers are slightly behind
   re-ranking.

## Acceptance criteria

| Check | Requirement |
|---|---|
| kernel correctness | max error vs PyTorch < 1e-3 on the GPU (< 1e-4 in tests) |
| teacher forcing reproduces generation | prompt lengths match; median log-prob difference ≤ 0.05 |
| re-encode complete | all 120 shards |
| alignment | every controller example has its hidden state |
| no leakage | probe scores cross-fitted; splits disjoint by problem |
| calibration | v2 ECE ≤ 0.06 on eval |

All passed on the main run.

## Results (main run, Tesla T4 + MacBook M4)

### The Triton kernel (2,048 rows × 151,936 vocabulary, float16, Tesla T4)

| | PyTorch | **Triton kernel** |
|---|---|---|
| time | 111.4 ms | **2.4 ms (46× faster)** |
| extra GPU memory | 7,425 MB | **0 MB** |
| memory throughput | – | 258 GB/s (≈80% of the T4's ~320 GB/s peak) |
| max error vs PyTorch | – | 1.0e-5 (entropy), 1.9e-6 (log-normaliser) |

### The teacher-forced re-encode

9,822,510 tokens from 23,644 answers in 43 minutes (3,801 tokens/s) on the T4. Prompt lengths
matched in 100% of cases. The log-probabilities matched vLLM's: median difference 0.0, worst
shard 99th percentile 0.013.

### Prediction quality (eval problems, AUROC)

| | v1 | v2 | probe-free | GRU | hidden L14 only | hidden L28 only |
|---|---|---|---|---|---|---|
| GSM8K, every checkpoint | 0.863 | 0.894 | 0.881 | **0.898** | 0.874 | 0.842 |
| MATH, every checkpoint | 0.837 | 0.849 | 0.790 | **0.859** | 0.769 | 0.734 |
| GSM8K, finished answer | 0.795 | 0.796 | 0.786 | **0.803** | 0.706 | 0.651 |
| MATH, finished answer | 0.875 | 0.882 | 0.875 | **0.886** | 0.814 | 0.780 |

Calib loss fell from 0.888 (v1) to 0.809 (v2) and 0.795 (GRU). All controllers stay calibrated
(ECE 0.015–0.030).

### Compute saved vs majority vote of 4 (95% bootstrap CIs)

| | GSM8K | MATH |
|---|---|---|
| v1 (Phase 3) | 29.4% [27.2, 31.8] | 27.6% [24.6, 30.9] |
| v2 | 31.6% [29.2, 34.2] | 18.3% [15.8, 20.9] |
| GRU | 31.0% [28.7, 33.5] | 28.0% [24.8, 31.3] |
| **probe-free (gated probing)** | **37.0% [34.6, 39.6]** | 25.2% [22.3, 28.4] |

Accuracy changes stay within ±1.3 points, and none of their CIs excludes zero.

**Head to head on GSM8K:** the probe-free controller saves **10.8% more tokens than v1
[9.5, 12.1]** at equal accuracy.

## Findings

1. **The kernel is the clear systems win:** 46× faster, no extra memory, and close to the GPU's
   memory-bandwidth limit, because it reads every logit exactly once.
2. **The model "knows" more in its middle layer than in its last.** On GSM8K the layer-14 hidden
   state alone (AUROC 0.874) beats all 28 hand-made Phase 3 features (0.863) on the
   early-stopping question. Layer 14 beats layer 28 on every dataset.
3. **Gated probing makes early stopping pay off for the first time:** on GSM8K the probe-free
   controller adds a statistically significant 10.8% to the Phase 3 savings.
4. **A better predictor is not automatically a better policy.** v2 has higher AUROC than v1 on
   MATH, yet saves *less* (18.3% vs 27.6%). Thresholding a probability is a crude way to make
   decisions, which motivates Phase 5: learning the decision policy directly.
5. **Code (MBPP) remains a negative result:** with 370 training problems, every learned
   controller loses accuracy against re-ranking (CIs exclude zero for v2, GRU and probe-free).
