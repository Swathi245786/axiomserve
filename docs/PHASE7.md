# Phase 7 – Final experiments on the untouched test split

**Goal:** measure everything once, honestly, on problems that nothing in Phases 3–6 ever saw. No model,
threshold, lambda or scheduler knob is chosen here; Phase 7 only *reads* the test traces.

## Data

The frozen Qwen2.5-1.5B-Instruct answered every test problem once (`notebooks/phase7_test_collect_colab.ipynb`,
T4). The settings are identical to the training runs: 4 answers per problem, T=0.7, top-p 0.95, seed 1234,
the same token budgets and the same forced-answer checkpoints. Data splits are checked byte-identical to the
Mac before collecting.

| run | test problems | settings as |
|---|---|---|
| `runs/test_main` | GSM8K 1,319 · MATH 500 · MBPP 497 · HumanEval 164 | `runs/main` |
| `runs/test_code` | LeetCode 227 | `runs/code` |

HumanEval has no training data at all: it is served with the **MBPP policy** (a transfer test).

## 1. Quality vs cost, no deadlines (`axiom eval-test`)

Every method answers every test problem through the **same live engine** that serves requests (Phase 6
proved engine decisions equal offline replay). Each problem is replayed from each recorded answer in turn
(4 rotations), and the results are averaged. Per dataset: accuracy and tokens per problem with 95% bootstrap
CIs over problems, plus paired differences against **majority@4 / rerank@4** and **fixed@1**.

| group | arms |
|---|---|
| classic test-time compute | fixed@1, majority@2..4 (math) / rerank@2..4 (code) |
| token budgets (missing before) | one answer cut at 128 / 256 / 512 / 1024 tokens |
| bound | oracle: cheapest correct checkpoint, knows the labels |
| AxiomServe | deployed policy + its lambda dial ×0.1 … ×10 (Pareto curve) |
| ablations (one change each) | −calibration (temperatures = 1) · −early-stop · −branching (1 answer) · −gain-model (threshold policy instead of the bandit) |
| feature ablation | threshold curves of each controller: **v1** (token log-probs only) · **v2** (+ hidden states) · **free** (probe-free) · **seq** (GRU) |

Matched-budget read-out: the upper hull of each family gives its accuracy at AxiomServe's cost and the
tokens it needs to match the reference. Output: `reports/phase7/eval_test.{json,md}`, `pareto.png`,
`features.png`.

*Note on the new kernel statistics:* the top-1 − top-2 margin and top-5 mass that the extended Triton kernel
computes were already available to the controllers through vLLM's exact top-5 log-probabilities, so no
separate "kernel features" ablation is needed. The kernel provides them on the observer path.

## 2. Goodput under deadlines (`axiom serve-study`)

This is the Phase 6 benchmark on test problems with the **measured T4 cost model** (`timing.json` from the
GPU run) and the scheduler knobs fixed in Phase 6 on calib problems:

* **5 workload seeds** per cell. 95% t-intervals over seeds, and differences vs `fixed1-edf` are paired by
  seed (same arrivals, same problems).
* **Longer deadlines**: SLO ×1, ×2, ×4 (math 60 / 120 / 240 s, code 40 / 80 / 160 s). This is where adaptive
  compute could still pay.
* **2×2 scheduler × adaptivity factorial**: fixed1 (neither) · fixed1-edf (scheduler) · axiom-static
  (adaptivity) · axiom (both).
* **KV-limited stress test** (32,768-token cache): preemption with AxiomServe's value rule vs vLLM's rule
  (`axiom-lifo`), same scheduler otherwise.

Output: `reports/phase7/serving/serve_study.{json,md}`.

## 3. 7B validation (`notebooks/phase7b_7b_colab.ipynb`, `scripts/compare_7b.py`)

Qwen2.5-7B-Instruct-AWQ (4-bit) on the first 300 GSM8K and 300 MATH training problems, the *same* problems
and settings (seed 1234, T = 0.7, top-p 0.95, 4 answers, same probes) as the 1.5B run, so every
comparison is paired per problem.

## Results

### Labels (Mac, Docker sandbox)

All 10,828 test answers were verified: `schema_valid`, every dataset **PASS**, 0 schema errors.

| test set | problems | pass@1 | pass@4 | majority@4 | (train/val pass@1) |
|---|---|---|---|---|---|
| GSM8K | 1,319 | 71.3% | 88.1% | 77.9% | 82.1% |
| MATH | 500 | 50.7% | 70.4% | 58.4% | 55.9% |
| MBPP | 497 | 37.7% | 55.7% | – | 44.4% |
| HumanEval | 164 | 55.0% | 75.6% | – | (no training data) |
| LeetCode | 227 | **4.2%** | 10.1% | – | 28.3% |

The LeetCode test split is far harder for this model than its train/val problems (it holds newer problems
than the rest of the dataset), so its numbers are reported but carry little information.

### 1. Quality vs cost on the test split (`axiom eval-test`, no deadlines)

Deployed policy exactly as chosen on train (no re-tuning). Each problem is replayed from each of its 4
recorded answers in turn. The numbers are mean accuracy and tokens per problem; the brackets are 95%
bootstrap CIs over problems, paired with the reference.

| dataset | reference (acc / tokens) | **AxiomServe** (acc / tokens) | accuracy vs reference | tokens saved | tokens needed to match the reference* |
|---|---|---|---|---|---|
| GSM8K | majority@4: 78.4% / 1,183 | **79.3% / 745** | **+0.9 pts** [+0.1, +1.8] | **37.1%** [35.8, 38.3] | 667 (−44%) |
| MATH | majority@4: 57.6% / 2,368 | **59.8% / 1,446** | **+2.2 pts** [+0.5, +4.0] | **38.9%** [36.4, 41.3] | 1,076 (−55%) |
| MBPP | rerank@4: 43.3% / 442 | 41.9% / 302 | −1.3 pts [−3.5, +0.8] | 31.6% [29.9, 33.4] | not reached |
| HumanEval (transfer) | rerank@4: 59.2% / 750 | 56.9% / 267 | −2.3 pts [−6.1, +1.5] | 64.4% [62.3, 66.5] | 661 (−12%) |
| LeetCode | rerank@4: 6.2% / 792 | 6.6% / 787 | +0.4 pts [−1.3, +2.6] | 0.7% | 581 (−27%) |

\* upper hull of the price-dial curve (lambda ×0.1 … ×10).

**The held-out result confirms Phase 5.** On math, the deployed policy is **more accurate than
majority-of-4 while using 37–39% fewer tokens**, and both accuracy gains are statistically significant. To
merely *match* majority-of-4 it needs 44% (GSM8K) and 55% (MATH) fewer tokens. The test-split savings match
the Phase 5 eval-split numbers (GSM8K 43.5% → 37.1%, MATH 38.9% → 38.9%, MBPP 26.6% → 31.6%), so the policy
did not overfit its train problems. On code, it saves 32–64% of tokens at an accuracy cost that is within
noise (CI includes 0) but leans negative. HumanEval, which it never trained on, behaves like MBPP.

![accuracy vs tokens on the test split](img/phase7_pareto.png)

**Baselines.**
* **Token-budget cut-offs** (one answer stopped at 128–1024 tokens) never reach the reference anywhere:
  truncating reasoning is strictly worse than deciding *how many* answers to draw.
* **Oracle** (knows the labels) reaches 91.6% on GSM8K at 174 tokens and 75.8% on MATH at 402 tokens. The
  remaining headroom lies in picking the right answer, not in the stopping rule.

**Ablations (one change each, matched budget).**

| change | effect on the test split |
|---|---|
| −branching (one answer per request) | falls to fixed@1 everywhere (GSM8K 71.6%, MATH 50.0%): **all of the gain comes from deciding when to draw another answer** |
| −gain-model (threshold policy instead of the bandit) | needs more tokens to match the reference: GSM8K 708 vs 667, **MATH 1,477 vs 1,076 (+37%)**; on HumanEval (transfer) the threshold policy is slightly *better* at AxiomServe's cost (57.5% vs 56.9%), so the gain model does not transfer to unseen code |
| −early-stop (never cut an answer short) | MATH costs 1,845 vs 1,446 tokens (+28%) for +0.7 pts; GSM8K/code nearly unchanged |
| −calibration (temperatures reset to 1) | no material effect: the fitted temperatures were already 0.94–0.97 |

**Feature ablation** (threshold policy on each controller family; tokens per problem needed to match the
reference, read from each family's measured curve):

| controller | GSM8K (match majority@4) | MATH (match majority@4) |
|---|---|---|
| v1: token log-probs only | 746 | 1,496 |
| v2: + hidden states | **690** | 1,551 |
| free: probe-free | 708 | **1,477** |
| seq: GRU over the trajectory | 766 | 1,529 |

The winner changes with the dataset (hidden states help on GSM8K, −7% tokens vs v1; on MATH they are the
worst, +4%), so hidden-state features and the GRU **do not reliably beat** the token-log-prob controller.
The probe-free controller, which avoids the forced-answer probe cost, is the most consistent.
*(Comparisons only use measured operating points. A curve whose cheapest point costs more than
AxiomServe is reported as "cannot run that cheaply", never extrapolated toward zero tokens. The threshold
curves were extended with two cheaper settings (accept 0.2 and 0.35) so every family is measured at
AxiomServe's cost on all datasets.)*
This is an honest negative result for the extra model complexity of Phase 4.

### 2. Goodput under deadlines (`axiom serve-study`)

2,707 test problems (equal mix of GSM8K, MATH, MBPP+HumanEval, LeetCode), measured T4 cost model
(`timing.json`: a = 19.6 ms/step, b = 0.83 ms/sequence, observer 0.29 ms/token), capacity 2.31 requests/s,
scheduler knobs fixed in Phase 6. Each cell is 5 workload seeds × 600 s. Brackets are 95% t-intervals
over seeds; differences vs `fixed1-edf` are paired by seed.

**Scheduler × adaptivity (deadlines ×1: math 60 s, code 40 s)**

| load | fixed1 (neither) | fixed1-edf (scheduler) | axiom-static (adaptivity only) | **axiom (both)** | axiom vs EDF |
|---|---|---|---|---|---|
| 0.75× | 2,392 | 2,386 | 66 | 2,339 | −1.9% [−3.8, −0.1] |
| 1.5× | 613 | **3,541** | 56 | 3,475 | −1.9% [−4.6, +0.8] |

**Longer deadlines** (AxiomServe vs the same scheduler with one answer):

| deadlines | 0.75× load | 1.5× load |
|---|---|---|
| ×1 | −1.9% [−3.8, −0.1] | −1.9% [−4.6, +0.8] |
| ×2 | +1.0% [−0.5, +2.5] | −0.6% [−2.1, +1.0] |
| ×4 | **+0.6% [+0.1, +1.2]** | +0.1% [−2.1, +2.3] |

**KV-limited cache (8,192 tokens, deadlines ×1): preemption fires 110–240 times per run**

| load | fixed1-edf | axiom (value victims) | axiom-lifo (vLLM victims) | value vs LIFO, paired |
|---|---|---|---|---|
| 0.75× | 2,216 | 2,171 (−2.1% vs EDF) | 2,156 (−2.7%) | +0.7% [−1.1, +2.4] |
| 1.5× | 2,846 | 2,613 (−8.2% vs EDF) | 2,600 (−8.7%) | +0.6% [−0.5, +1.6] |

**What this shows**

1. **Deadline-aware scheduling is the robust win, now on held-out problems with real GPU costs and 5
   seeds:** EDF + shedding delivers **5.8×** the goodput of FIFO at 1.5× load (3,541 vs 613; CIs far
   apart). FIFO loses 38–83% of goodput past capacity, depending on the deadline.
2. **Fixed multi-answer serving is not viable under deadlines:** `axiom-static` keeps the highest accuracy
   of answered requests (48%) but delivers 2–6% of the goodput, because it draws answers whether or not
   there is time.
3. **Adaptive compute is neutral at best under SLOs.** With tight deadlines it costs ~2% goodput
   (significant at 0.75× load). With 4× longer deadlines it turns into a small but significant +0.6%. The
   offline accuracy gain (+0.9 to +2.2 pts at 37–39% fewer tokens than majority-of-4, section 1) is real,
   but under deadlines it competes with the single cheap answer, not with majority-of-4. The Phase 6
   scheduler knobs (price ×3, switch to one answer under load) were tuned for ×1 deadlines and keep it
   frugal at ×2 / ×4 too.
4. **KV pressure hurts adaptivity most** (−8% vs EDF at 1.5× load): extra answers occupy cache slots that
   single-answer serving gives to new requests. Choosing preemption victims by value (extra draws first,
   latest deadline next) is +0.6–0.7% better than vLLM's rule, which is **not significant**.
**Re-tuning the scheduler for each deadline (`axiom serve-retune`).** Point 3 left one question open:
were the Phase 6 knobs simply wrong for longer deadlines? So the knobs were tuned again for each deadline
level, on the 948 CALIB problems with the measured T4 costs and a 6×3 price/elasticity grid plus the
fallback switch, then evaluated on the test problems (5 seeds × 600 s).

| deadlines | knobs chosen for axiom on CALIB | 0.75× load: axiom vs EDF | 1.5× load: axiom vs EDF |
|---|---|---|---|
| ×1 | price ×10, fallback at queue pressure 0 | +0.0% (2,392 = 2,392) | +0.0% (3,458 = 3,458) |
| ×2 | price ×3, fallback at 0, shed 1.5 | +0.0% (2,156 = 2,156) | +0.0% (3,349 = 3,349) |
| ×4 | price ×1, fallback at 0 | +0.0% (1,797 = 1,797) | +0.0% (3,109 = 3,109) |

At **every** deadline level, the tuner's best setting on CALIB was `switch_pressure = 0`: admit every
request as a single answer, which makes AxiomServe identical to EDF (same on-time-correct count on CALIB,
same goodput on every test seed). No price or elasticity setting beat that on held-out problems.
This is the clearest form of point 3: **with the measured T4 costs, no setting found on CALIB lets extra
answers beat EDF's goodput**. Because the T4's per-sequence cost is 2.4× the Phase 5 guess, a second
answer costs more than the accuracy it adds per GPU-second. The small +0.6% at ×4 deadlines with the
Phase 6 knobs (table above) does not survive tuning on CALIB, so it should be read as noise, not a win.
Adaptive compute is therefore a *quality knob* (section 1: higher accuracy than majority-of-4 at
~38% fewer tokens), not a *goodput knob* on this hardware.

5. *Reading note:* the goodput denominator includes a drain window of 1.25 × the largest SLO, so absolute
   goodput falls as deadlines grow. Compare modes within a row, not across rows.

### 3. 7B validation

Same 600 problems, same T4, same settings. Brackets are 95% bootstrap CIs over problems.

| | GSM8K 1.5B | GSM8K 7B | MATH 1.5B | MATH 7B |
|---|---|---|---|---|
| one answer (pass@1) | 82.5% | **94.1%** | 52.6% | **71.7%** |
| majority of 4 | 90.3% | 95.3% | 59.0% | 76.0% |
| gain from 3 extra answers | +7.8 [+5.6, +10.1] | **+1.3 [+0.4, +2.2]** | +6.4 [+4.2, +8.6] | +4.3 [+2.5, +6.4] |
| all 4 answers agree | 57% | 89% | 32% | 59% |
| tokens per answer | 285 | 304 | 615 | 623 |
| generation speed (T4, incl. probes) | 859 tok/s | 242 tok/s (3.6× slower) | | |

**Findings**

1. **The value of extra answers shrinks as the model grows.** On GSM8K the 7B model's 4 answers agree on
   89% of problems, and majority-of-4 adds only 1.3 points (vs 7.8 for 1.5B, difference −6.6
   [−8.7, −4.5]). On MATH there is still a 4.3-point gain to capture. Adaptive compute matters most
   where the model is unsure, and a bigger model is unsure less often.
2. **The controller re-trains cleanly on 7B data** (`models/controller_q7b`, 403 train / 112 eval
   problems). MATH AUROC for "is this answer right?" is 0.92 (raw signals: 0.76). On GSM8K the raw
   log-prob signals are useless (AUROC ≈ 0.50, because almost every answer is right), but the
   controller still reaches 0.70. With only 55–57 eval problems per dataset the savings
   numbers are too noisy to rank policies: GSM8K saves 73% of tokens vs majority-of-4 for
   −0.9 pts [−3.2, +0.9]; MATH saves 42% for −4.4 pts [−9.7, 0.0].
3. **At equal GPU time, the bigger model beats more samples of the smaller one.** Per problem on the T4:
   1.5B majority-of-4 costs ≈ 4 × 285 / 859 = 1.33 s on GSM8K and 2.86 s on MATH. One 7B answer costs
   304 / 242 = 1.26 s and 623 / 242 = 2.58 s, and is more accurate (94.1% vs 90.3%, 71.7% vs 59.0%).
   *Caveat:* the 7B model is 4-bit AWQ, both runs include probe overhead, and the throughput is from a
   single offline run, not a serving benchmark.

**Bottom line:** the method transfers to 7B (same pipeline, controller re-trained in seconds). But how
much adaptive compute is worth depends on how often the model is unsure. That is large for 1.5B on
both datasets, small for 7B on GSM8K, and moderate for 7B on MATH.

## Phase 7 conclusion

* **Offline (no deadlines), held-out:** the learned policy beats majority-of-4 on math in accuracy *and*
  cost (+0.9 / +2.2 pts at 37–39% fewer tokens, both significant). The value comes from deciding when to
  draw another answer, and the bandit gain model adds the most on MATH.
* **Online (deadlines, real T4 costs):** the deadline-aware scheduler is the large, robust win (5.8× FIFO).
  Adaptive compute is roughly neutral (−2% to +0.6%), because under SLOs the cheap single answer is the
  baseline to beat. Re-tuning the knobs for each deadline on CALIB problems picks "always one answer" at
  every level, so with T4 costs the learned policy is a quality knob, not a goodput knob.
* **7B check:** the pipeline and controller transfer unchanged. A larger model leaves less to gain from
  extra answers (GSM8K: +1.3 pts vs +7.8), and on the T4 one 7B answer beats 1.5B majority-of-4 at
  about the same GPU time.
* **Honest negatives:** hidden-state / GRU features do not reliably beat log-prob features. Calibration and
  the preemption victim rule make no significant difference. The LeetCode test split is out of this
  model's range.

