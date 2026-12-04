# Phase 3: the learned compute controller

## What this phase builds

The AI model at the heart of AxiomServe. While the frozen LLM writes an answer, the
controller reads signals from it and predicts, at every checkpoint:

| Head | Question | Used for |
|---|---|---|
| **stop** | If we stop *now* and return the current answer, is it correct? | early stopping, voting weight |
| **final** | If we let this answer finish, will it be correct? | gain from thinking longer |
| **remain** | How many more tokens until it finishes? | cost of thinking longer |

A serving policy turns these predictions into decisions: stop this answer, keep going, or
launch another answer.

## 1. Features (`controller/features.py`)

28 numbers per checkpoint, all computable **from what has been generated so far**:

- **position / request:** tokens so far, finished?, prompt length, task type, dataset
- **token confidence:** mean / min log-probability, last 32 / 128 tokens, share of "surprising" tokens
- **uncertainty:** entropy of the next-token distribution, top-1 vs top-2 margin, probability
  mass outside the top 5
- **trends:** is confidence rising or falling lately?
- **forced-answer probe (math):** confidence of the forced answer, and whether it matches the
  previous checkpoint's answer (answer stability)

**No leakage.** A unit test rewrites every token after checkpoint c and flips the final label,
then checks that the features at c do not change. Leakage is the most common way offline ML
results turn out to be fake.

## 2. Data splits (`controller/dataset.py`)

Split **by problem**, never by row:

| Part | Source | Used for |
|---|---|---|
| train | dataset train split (4,370 problems) | fitting |
| calib | half of the val problems (719) | early stopping, calibration, choosing thresholds |
| eval | other half of the val problems (822) | **every reported number** |
| test | official test splits | untouched until Phase 7 |

## 3. The model (`controller/model.py`, `controller/train.py`)

A multi-task MLP in PyTorch: 28 inputs → 64 → 64 (GELU, dropout) → three heads, 6,211
parameters. Loss = BCE(stop) + BCE(final) + 0.2 × SmoothL1(remain), AdamW, early stopping on
calib. Then **temperature scaling** per head on calib, so the probabilities are calibrated.

A **linear model** (logistic regression on the same features) is trained alongside it as the
learned-but-simple baseline.

## 4. Offline policy evaluation (`controller/replay.py`)

Recorded traces are replayed to measure **accuracy vs tokens** for each policy, without
using the GPU again. Cost = generated tokens + 8 tokens per forced-answer probe. Every
problem is replayed from each of its 4 answers in turn (rotation averaging).

Policies compared: fixed@1, majority@N (self-consistency), rerank@N (highest average
confidence), probe-exit (untrained early stop), single-signal adaptive sampling (best raw
signal + 1-D logistic regression), learned-exit, **learned-adaptive (AxiomServe)**, and an
oracle upper bound.

**Fair comparison protocol:** for each baseline, the adaptive policy's threshold is chosen on
*calib* problems to reach the baseline's accuracy, then measured on *eval* problems. 95%
confidence intervals come from a **paired bootstrap** over eval problems (2,000 resamples).

## 5. Results (main run: 23,644 answers from Qwen2.5-1.5B-Instruct, eval problems)

**Prediction quality: "is the finished answer correct?" (AUROC, 0.5 = coin flip)**

| Dataset | MLP | Linear | Best single raw signal |
|---|---|---|---|
| GSM8K | **0.795** | 0.709 | 0.696 (mean log-prob) |
| MATH | **0.875** | 0.720 | 0.728 (min log-prob) |
| MBPP | **0.763** | 0.750 | 0.670 (mean log-prob) |

Calibration error (ECE) of the stop head: 0.017 (GSM8K), 0.025 (MATH).
The linear model barely beats one raw signal: the useful patterns are **interactions**
(e.g. confidence means different things early vs at the end), which only the MLP can model.

**Compute savings against majority-vote of 4 (self-consistency)**

| Dataset | Policy | Accuracy change [95% CI] | Tokens saved [95% CI] |
|---|---|---|---|
| MATH | **AxiomServe** | −0.9 pts [−3.2, +1.5] | **27.7% [24.6, 30.9]** |
| MATH | single signal | −1.2 pts [−3.5, +0.9] | 8.4% [7.1, 9.9] |
| GSM8K | AxiomServe | +0.4 pts [−1.4, +2.1] | 29.4% [27.2, 31.8] |
| GSM8K | single signal | +0.4 pts [−0.8, +1.8] | 40.2% [38.2, 42.3] |

## 6. Honest findings

1. **On hard problems (MATH) the learned controller matters:** it saves 3.3× more compute
   than the best single signal at statistically equal accuracy.
2. **On easy problems (GSM8K) a single calibrated signal is as good or better.** The learned
   model ranks answers better (AUROC 0.795 vs 0.696), but that does not turn into extra
   savings there.
3. **Code (MBPP) is inconclusive:** 370 training and 42 eval problems are too few; the
   learned policy is not significantly different from re-ranking.
4. **Early stopping inside one answer does not pay yet:** a probe at every checkpoint costs
   about as many tokens as stopping early saves (oracle headroom is about 20%). Phase 4 attacks
   this with cheaper signals and probes only where they are likely to pay off.

## Acceptance criteria

| Check | Result |
|---|---|
| splits disjoint by problem | PASS |
| test split untouched | PASS |
| stop head calibrated (ECE ≤ 0.06 on eval) | PASS (0.02) |
| unit tests incl. leakage test | PASS |
