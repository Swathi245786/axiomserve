# Phase 5: a learned decision policy, routing, and fair evaluation

Phase 4 left three problems:
1. policies were **hand-set thresholds** tuned on only 719 calib problems (noisy),
2. comparisons used **one operating point per policy**, which produced a misleading MATH
   result, and
3. the controller's "remaining tokens" head was never used.

Phase 5 fixes all three.

## 5a. Cross-fitted predictions for every problem (`controller/crossfit.py`)

The 4,370 train problems are split into 5 folds (by problem). Each fold is predicted by a
controller trained on the other four, and calib/eval problems by a controller trained on all
train problems. Every prediction therefore comes from a model that never saw that problem, so
policies can be tuned on **6× more data** than before without leaking.

## 5b. The value-of-compute (VOC) policy (`controller/policy.py`)

One knob, **λ = the price of one token** (in units of "probability of a correct answer"):

| Decision | Rule |
|---|---|
| **stop** this answer? | stop when `P(correct if finished) − P(correct if stopped now) + margin ≤ λ × predicted remaining tokens`. This uses all three controller heads. |
| **draw** another answer? | draw when the **gain model** predicts a bigger improvement than `λ × average tokens per answer so far`. At λ = 0 (compute is free) it always draws. |
| **answer** | the answer with the highest combined (noisy-OR) confidence |

The **gain model** is a small neural network (12 → 32 → 1) trained as a **contextual bandit**
from replayed experience. In each recorded state ("2 answers so far, they disagree, best
confidence 0.6, ...") we observe what actually happened when one more answer was drawn
(wrong → right, right → wrong, or no change) and learn to predict it. There is one gain model
per controller and dataset, trained only on cross-fitted train problems.

Turning λ from 0 to large values traces the whole accuracy-vs-compute curve. This is the
"price per token" dial the scheduler can turn in Phase 6. The `margin` setting (never / 0.05 / 0)
controls how willing the policy is to cut an answer short, because the gain estimate is noisy.

## 5c. Routing (per request type)

Every policy family (fixed baselines, Phase 3/4 threshold controllers, VOC + each controller)
is a candidate. For each request type (dataset), the family with the largest **area under its
accuracy-vs-tokens curve on cross-fitted TRAIN problems** is chosen. Its operating point
(λ, margin) is also chosen on TRAIN: the cheapest setting that reaches majority-of-4's TRAIN
accuracy. Eval problems play no part in any choice.

## 5d. Budget-matched evaluation (`controller/budget.py`)

Each family is a **curve**, not a point. Curves are compared through their upper concave hull
(any point between two settings is reachable by mixing them):
- **accuracy at the same budget** (the tokens majority-of-4 spends)
- **tokens needed** to reach majority-of-4's accuracy
- **curve area**: average accuracy over budgets 0 … majority-of-4's cost (most robust summary)

95% CIs come from a paired bootstrap over eval problems (1,000 resamples) that recomputes the
whole curve each time. The "tokens to reach" CI is *conditional* on reaching the target in a
resample (the printout says so). Curve area and the train-chosen operating point are the most
trustworthy numbers.

## Results (eval problems; nothing below was tuned on them)

**Curve area vs Phase 3 (95% CI):**

| | GSM8K | MATH |
|---|---|---|
| Phase 4 v2 thresholds | [−0.007, +0.004] (tie) | [−0.006, +0.008] (tie) |
| Phase 5 VOC + v1 | [−0.001, +0.005] | **[+0.024, +0.041]** |
| Phase 5 VOC + v2 | [−0.004, +0.010] | **[+0.035, +0.058]** |
| Phase 5 VOC + GRU | [−0.002, +0.011] | **[+0.032, +0.054]** |
| **Phase 5 VOC + probe-free (routed)** | **[+0.009, +0.025]** | **[+0.048, +0.072]** |

- The **Phase 4 MATH "regression" was a comparison artifact**: under budget-matched comparison,
  v2 and Phase 3 are tied.
- On MATH, the VOC policy improves on Phase 3 with **every** controller. The policy, not just
  the predictor, was the bottleneck.
- Routing chose **VOC + probe-free** for both GSM8K and MATH, using TRAIN problems only.

**The deployed system at its TRAIN-chosen operating point (λ = 3.2e-5, margin 0):**

| | AxiomServe accuracy | majority-of-4 accuracy | tokens saved [95% CI] | accuracy change [95% CI] |
|---|---|---|---|---|
| GSM8K | 91.0% | 91.3% | **37.2% [35.6, 38.9]** | −0.3 pts [−1.5, +1.1] |
| MATH | 68.2% | 66.5% | **38.5% [36.1, 41.0]** | +1.7 pts [−0.4, +3.7] |

**MBPP (code, 42 eval problems):** routing chose VOC + v1 on train, but on eval it is not
better than re-ranking (−3.0 pts [−10.7, +4.2], 14.8% fewer tokens). Code remains the weak spot
and needs more data.

## Acceptance criteria

| Check | Result |
|---|---|
| cross-fit folds disjoint by problem; every train row predicted out-of-fold | PASS |
| policy, routing and operating point chosen without eval problems | PASS |
| turning the λ dial up makes every VOC policy cheaper | PASS |
| unit tests (curve math, policy rules, end to end) | PASS |

## Known limitations

- The probe-free controller's signals (hidden states, exact entropy) come from an offline
  re-encode. The live engine (Phase 6) must expose them during generation.
- Cross-fitting the controller on top of cross-fitted probe scores reuses the same folds
  (standard "stacking"). This carries a small second-order optimism on train predictions only;
  eval numbers are unaffected.
- One gain model per controller and dataset is pooled across λ settings. A model conditioned on λ
  could do slightly better.
