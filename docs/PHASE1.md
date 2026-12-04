# Phase 1: the foundation (data + verifiers)

## Why this phase exists

Every later phase needs one ability: **given a problem and a model's answer, decide
automatically and reliably whether the answer is correct.**

- Phase 2 records thousands of LLM answers. Each one must be labeled correct or wrong.
- Phase 3 trains the controller to *predict* those labels from the LLM's signals.
- Phase 7 counts "verified answers on time per GPU-hour".

If the verifier is wrong, everything built on it is wrong too. So Phase 1 builds the
verifier and **proves** it works before any GPU is used.

> Important: the verifier is used for *training labels* and *final evaluation* only.
> When AxiomServe serves a real user, it does not know the right answer. Predicting
> correctness without the answer is exactly the controller's job.

## The four datasets

| Dataset | Task | Splits we create |
|---|---|---|
| GSM8K | grade-school word problems, numeric answers | train / val (10% of train) / test |
| MATH | competition math, LaTeX answers | train / val from MATH train; test = MATH-500 |
| MBPP | short Python functions + assert tests | official train / val / test / fewshot |
| HumanEval | Python functions + hidden `check()` tests | test only |

**Splitting by hash.** Each problem's split comes from `sha256(seed + id)`, not a random
shuffle, so the same problem lands in the same split on every computer, every time.

**Contamination check.** If a test question also appears in train, the model's test
score is inflated. `prepare-data` compares the normalized question text across splits,
removes any MATH training problem that also appears in MATH-500, and reports the overlap
count. It must be 0.

**Checksums.** `manifest.json` stores a SHA-256 fingerprint of every data file. Anyone
who runs `prepare-data` should get identical fingerprints. That is what "reproducible"
means here.

## The math verifier (`verify/math_extract.py`, `verify/math_equiv.py`)

1. **Extract** the final answer from the model's text. Try the most reliable sign first:
   the last `\boxed{...}`, then `#### 42`, then "the answer is ...", then the last number.
   We also record *which* rule worked, because later we want to know how often the
   model followed the format.
2. **Normalize** both answers: drop `$`, `\text{}`, units, `\left`, spaces, commas in
   numbers; turn `\dfrac12` into `\frac{1}{2}`.
3. **Compare**: equal strings, then piece-by-piece for tuples, intervals and matrices,
   then symbolically with SymPy (`2\sqrt{3}` = `\sqrt{12}`, `x^2+2x+1` = `(x+1)^2`).

**Security.** SymPy's parser uses Python `eval` internally, and model output is untrusted.
Before anything reaches SymPy, it must contain only digits, operators, brackets and
whitelisted names. A string like `__import__('os')...` is never parsed. Slow expressions
(such as `9^{9^{9}}`) are stopped by a time limit.

## The code verifier (`verify/code_verifier.py`, `verify/code_sandbox.py`)

1. **Extract** the code from the model's reply (from ```` ```python ```` blocks; handles
   unclosed blocks and body-only answers).
2. **Build** one test program: setup code + the model's code + the dataset's tests.
   For HumanEval, the original prompt goes first so its imports and helper functions exist.
3. **Run** it in a sandbox. Exit code 0 means every test passed.

Two sandboxes:

| Backend | Speed | Isolation | Use for |
|---|---|---|---|
| `subprocess` | ~30 ms | separate process, timeout, clean temp folder, no env vars, CPU/file limits | trusted code (gold solutions), development |
| `docker` | ~0.2–1 s | no network, read-only filesystem, memory cap, process cap, non-root user, no capabilities | **LLM-written code** (Phase 2 onward) |

## Acceptance criteria (all must pass)

| Check | Requirement | Command |
|---|---|---|
| Unit tests | all pass | `uv run pytest` |
| Gold answers verify as correct | GSM8K ≥ 99.9%, MATH ≥ 99%, MBPP ≥ 99%, HumanEval = 100% | `uv run axiom verify-gold` |
| Wrong answers rejected | false-positive rate ≤ 1% on every dataset | same |
| Test contamination | 0 overlapping questions | same |
| Sandbox containment | all 9 hostile programs contained | `uv run axiom sandbox-check --backend docker` |

The "wrong answers" test feeds each problem the gold answer of a *different* problem.
A good verifier must reject it. This catches a verifier that says "correct" too easily,
which would silently poison the controller's training labels.
