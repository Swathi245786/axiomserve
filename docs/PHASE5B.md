# Phase 5b: more code data (LeetCodeDataset)

## Why
Phase 5 saved 37–39% of tokens on math at equal accuracy. Code (MBPP) stayed weak:
about **42 eval problems** is too few to learn from or to measure with tight confidence intervals.
The fix is more data **and** a bigger evaluation slice, so this phase adds a new dataset
instead of just collecting more MBPP answers.

## The dataset
[`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset) (Apache-2.0):
about 2,640 train and 228 test problems. Each problem has

| field | how AxiomServe uses it |
|---|---|
| `problem_description`, `starter_code` | the prompt (`LEETCODE_TEMPLATE`: problem + starter `class Solution`) |
| `prompt` | a Python preamble (stdlib imports, `ListNode`/`TreeNode` helpers) → `setup_code` |
| `test` | `def check(candidate): assert ...` with many hidden cases |
| `entry_point` | e.g. `Solution().twoSum`; the program ends with `check(Solution().twoSum)` |
| `completion` | the reference solution (checked by `verify-gold`) |

Splits are built the same way as before. The official **test split (228 problems) is never touched** and is
kept for Phase 7. The train rows are hash-split into train/val with a **30% validation share**,
larger than the math sets' share. Half of val becomes the controller's eval slice, so code gets roughly
**400 eval problems instead of 42**. A useful property: the LeetCodeDataset test problems were
published after mid-2024, so they are newer than most of Qwen2.5's training data.

## What changed in the code
* `data/loaders.py`: `leetcode_row`, `load_leetcode`; `prepare-data` step 5/5; `LEETCODE_BROKEN` in `known_issues.py`.
* `verify/code_verifier.py`: `def_name()` (`Solution().twoSum` → `twoSum`) for code extraction, and a LeetCode
  program builder: preamble + model's class + tests + `check(...)`.
* `verify-gold --only leetcode` checks just the new dataset.
* Controller features: a new one-hot `ds_leetcode` (`FEATURE_VERSION` 2, so the feature cache rebuilds itself);
  the Phase 5 gain model now has 13 inputs.
* Every code dataset (MBPP, LeetCode) is compared against `rerank@4`. Majority vote over programs is not meaningful.
* Phases 4–5 accept **several runs and several re-encode folders**: `--run runs/main runs/code` automatically
  uses `runs/main/reencode` and `runs/code/reencode`.

## What the first gold check found (and the fixes)
The first `verify-gold --only leetcode` run failed: gold accuracy was 0.9585 (target ≥ 0.99), and the false-positive rate was 0.0108.
* **Missing library (most failures).** Some LeetCode problems use `sortedcontainers`, which LeetCode's
  own judge provides. The Docker sandbox now uses its own image, `axiomserve-sandbox:py311-v1`
  (python:3.11-slim + sortedcontainers). It is built once and still runs with no network. The memory cap is now
  1 GB, the same as the subprocess sandbox.
* **"Wrong" answers that were actually right.** The negative test borrowed another problem's solution,
  and `count-pairs-i` borrowed `count-pairs-ii`'s solution, which solves both. Partners now come from a different
  problem *family*, and the partner's method is renamed so the hidden tests really run on a wrong algorithm.
* **Leakage between versions of a problem.** Train problems with a sibling version in the test split are
  removed, and siblings always land on the same side of the train/val split.
* Reference solutions that still fail (too slow for 10 s on one CPU, for example) go into `LEETCODE_BROKEN`.

## How to run it
1. Mac: `axiom prepare-data`, then `axiom verify-gold --backend docker --only leetcode` (gold accuracy ≥ 0.99).
2. Colab: `notebooks/phase5b_code_colab.ipynb` (collect into `runs/code`, then re-encode).
3. Mac: `axiom label --run runs/code --backend docker`, then retrain Phases 3–5 on `runs/main runs/code`.

## Results (Mac, Dec 2026)

**Data.** 2,611 LeetCode train+val problems × 4 answers = 10,444 answers (2.0M tokens, 37 min on a T4).
Re-encode: 53/53 shards, 0 prompt mismatches, median |log-prob difference| 1e-5. All labels were made in the
Docker sandbox; each shard interrupted by a Docker outage was deleted and relabeled.

| LeetCode | value |
|---|---|
| pass@1 / pass@4 | 28.3% / 43.5% (much harder than MBPP: 44.4% / 64.8%) |
| best raw-signal AUROC | 0.83 (MBPP: 0.66) |
| controller AUROC (v1 / v2 / GRU) | 0.877 / 0.888 / 0.885, the best of any dataset; ECE 0.044 |
| eval problems | **352** (MBPP: 42) |

**Budget-matched evaluation (`train-policy`, 352 eval problems, reference rerank@4 = 29.5% at 771 tokens):**

| | result |
|---|---|
| routed family (chosen on TRAIN) | VOC + GRU sequence controller |
| curve area vs Phase-3 thresholds | +0.008, 95% CI [+0.0017, +0.0148]: **significant** |
| operating point (chosen on TRAIN) | **8.2% fewer tokens [6.3, 10.2] at +1.3 pts accuracy [−0.8, +3.3]** |

Adding LeetCode also changed the math datasets, which share the controller: GSM8K **43.5% [41.3, 45.7]** fewer tokens
(was 37.2%), MATH **38.9% [36.4, 41.4]** (was 38.5%), both with accuracy changes whose CI contains 0.

**Why code saves less than math, honestly.** LeetCode answers are short (193 tokens per answer versus 574 for MATH),
so stopping an answer early saves little. On code the gap that matters is *selection*: pass@4 is 43.5% but
rerank@4 is only 29.5%. Choosing which of 4 programs to submit, without running the hidden tests, is a
verifier-free ranking problem, and the controller's confidence closes only part of it. The result is
honest: statistically real and accuracy-neutral or better, but modest. MBPP (42 eval problems) stays too small to
draw conclusions from and is reported only for completeness.

**Fix found along the way.** The Phase-3 report printed "majority@k" rows for LeetCode. Majority vote over programs
is meaningless, so those rows showed a trivial 66.7% / 75% "saving". The table now uses rerank@4 for every code
dataset, as Phases 4 and 5 already did.
