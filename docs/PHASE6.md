# Phase 6: the live engine

## Why
Phases 3–5 measured everything **offline**: the model's answers were recorded once, and policies were
compared by replaying those recordings. A real server has to make the same decisions **while the answer
is being written**, for many users at once, under deadlines, on one GPU. Phase 6 builds that server and
asks two questions:

1. **Does the live engine make exactly the decisions the offline evaluation assumed?** If not, the Phase 5
   numbers would not carry over to serving. (`serve-parity`)
2. **Under real traffic with deadlines, does it deliver more verified-correct answers on time per GPU-hour?**
   (`serve-bench`)

## How one request is served

```
request ──► queue (earliest deadline first; hopeless requests are shed) ──► batch (up to 32 answers)
                                                                              │
   every iteration, ONE batched GPU call:                                     ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────┐
   │ continue each answer by ≤ 32 tokens, never past its next checkpoint (32,64,128,…,end) │
   │ + forced-answer probes for answers that just reached a checkpoint                     │
   │   (and, speculatively, their next 32 tokens)                                          │
   └──────────────────────────────────────────────────────────────────────────────────────┘
                                                                              │
   at a checkpoint: features ─► controller (P(correct now), P(correct at end), tokens left)
                    ─► policy: keep writing │ stop this answer │ (after an answer) draw another │ reply
```

* **Continuous batching at checkpoint granularity.** Requests join the batch within 32 tokens. Each request
  writes its answers one at a time, because stopping early is only possible that way, but many requests
  share every GPU call.
* **Probes are fused into the decode call.** Decoding is memory-bound: adding a few short sequences to a
  batch is almost free, but a separate probe call would stall every request. The first version of the engine
  made separate calls, and the simulator showed the trained policy losing to `fixed@1` under load because of
  that. While a probe runs, the answer is also continued speculatively. The extra tokens are kept when the
  policy says "continue", which is the usual case, and thrown away when it says "stop" (counted as
  `wasted_tokens`).
* **One feature code path.** `TokenStats` / `ProbeTracker` / `point_features` were moved out of
  `candidate_examples`. The training table and the live engine call the same functions, and a test checks
  that the refactor changed no number.
* **Observer for hidden-state controllers.** The v2 / free / GRU controllers need exact full-vocabulary
  entropy and hidden states, which vLLM does not expose. On a GPU, the Phase 4 `Reencoder` (with the Triton
  kernel) re-reads the sequence at a checkpoint. Phase 5 now also saves the full-data hidden-state probes
  (`hidden_probes.npz`) that turn those states into features.
* **Token budgets per dataset** are read from each run's `run.json`. LeetCode was collected with 1,024 code
  tokens and MBPP with 768, and the live engine must use the same budget the controller was trained with.

## The scheduler (mode `axiom`)

On top of the trained policy:

| rule | what it does | knob |
|---|---|---|
| price of compute | λ_eff = λ × 10^(elasticity × queued / max_batch): with a queue, every running request becomes more frugal (the Phase 5 dial) | `elasticity` |
| deadline stop | math: if the predicted remaining tokens will not fit before the deadline, answer now with the forced answer | `deadline_stop` |
| draw veto | skip another answer if it cannot finish in time | – |
| admission | earliest deadline first; shed a request when even a typical answer no longer fits (a fast "no" frees the GPU for requests that can still make it) | `shed_factor` |

**The knobs are tuned on CALIB problems, never on eval problems** (`tune_scheduler`, 38 settings, simulated
traffic). They are saved to `<policy>/scheduler.json`, and the GPU benchmark reuses them. The scheduler alone
is also measured, applied to `fixed@1` (`fixed1-edf`), so the gain from the *policy* and the gain from the
*scheduler* can be separated.

## Backends

| backend | where | used for |
|---|---|---|
| `replay` | CPU (Mac) | serves the recorded Phase 2 answers + Phase 4 re-encode data; time comes from a GPU cost model `a + b·batch` per decode step. Deterministic and fast: parity proof and large load sweeps |
| `vllm` | GPU (Colab) | real generation in 32-token chunks (prefix caching makes continuing cheap), probes in the same call, optional HF observer. Writes `timing.json` (the measured cost model) so the replay simulator can be re-run with real numbers |

## Benchmark design (`serve-bench`)

* Open-loop **Poisson arrivals** at 0.5×–2× the measured `fixed@1` capacity (measured on calib problems).
  Each request is an **eval** problem with a deadline = SLO × U(0.75, 1.25). SLOs: 60 s for math, 40 s for code.
* Every mode replays **the same arrival sequence**.
* Every mode gets the same GPU window: the arrival period plus the longest possible deadline. Anything
  unfinished then is necessarily late.
* **Goodput** = verified-correct answers delivered before their deadline ÷ GPU-hours of the window. Late,
  shed and wrong answers count zero.

| mode | answers per request | scheduler |
|---|---|---|
| `fixed1` | 1, to the end | FIFO |
| `fixed1-edf` | 1, to the end | AxiomServe scheduler (tuned) – isolates the scheduler |
| `bestk` | 4: majority vote (math) / rerank (code) | FIFO |
| `axiom-static` | trained Phase 5 policy at its operating point | FIFO, fixed price – isolates the policy |
| `axiom` | trained Phase 5 policy | AxiomServe scheduler (tuned) |

## What was verified before you ran anything (CPU, fake model)

* **Parity:** for every controller family (v1, v2, free, GRU), every policy kind (VOC with each margin,
  thresholds, fixed@1, majority, rerank) and 480 (problem, rotation) cases each: **identical answer
  correctness and identical token cost** to the offline replay. Controller outputs match at every checkpoint
  (max difference ~2e-6, float32 rounding).
* **The parity test can fail:** a 5% error planted in one exact-entropy feature makes it FAIL (test).
* Scheduler rules, the CLI, the HTTP API, and the vLLM request building and output parsing (mocked vLLM)
  are covered by `tests/test_phase6.py` (20 tests). One of them runs the whole `serve-bench --backend vllm`
  path (wall clock, verifier, resume) with the fake model standing in for vLLM. Full suite: 126 passed.

## How to run it

Mac:
```bash
uv sync --extra ml --extra serve
uv run pytest
uv run axiom train-policy --run runs/main runs/code --out models/policy_v1b     # re-run: now also saves hidden_probes.npz
uv run axiom serve-parity --run runs/main runs/code --policy models/policy_v1b   # live == offline?
uv run axiom serve-bench  --run runs/main runs/code --policy models/policy_v1b   # tune on calib, bench on eval (simulated GPU)
uv run axiom serve --run runs/main runs/code --policy models/policy_v1b          # HTTP API on :8000 (replay)
```
GPU: `notebooks/phase6_serve_colab.ipynb` (real vLLM benchmark, measured cost model, HTTP demo).

HTTP:
```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/v1/solve -H 'content-type: application/json' \
     -d '{"question": "What is 17*23?", "dataset": "gsm8k", "deadline_s": 30}'     # vllm backend
curl -s localhost:8000/metrics                                                      # Prometheus format
```

## Known limits (stated up front)

* The observer re-encodes the whole sequence at each checkpoint (simple, exact, the same code as Phase 4).
  An incremental KV-cached observer would be cheaper. The benchmark charges the real cost.
* Requests write their answers one after another. This is what makes adaptive drawing possible, but it costs
  latency for requests that end up using 3–4 answers.
* The replay cost model is linear in batch size. `timing.json` from the GPU run replaces the default guesses,
  and the GPU run itself checks the simulator.

## Results

### Parity (the live engine makes the same decisions as the offline replay)

942 eval problems × 4 answer orders: every stop/draw/answer decision is identical, and the controller
outputs agree to 3.3e-06 (limit 1e-4). **PASS.**

### Goodput under load (replay backend, Mac)

942 EVAL problems, Poisson arrivals, deadlines math 60 s / code 40 s (each ×U(0.75, 1.25)), simulated T4
cost model `Timing(a=0.022, b=0.00035, prefill=4e-5, observe=1.5e-4)`. Capacity = 2.41 requests/s
(saturated fixed@1 on CALIB problems). Scheduler knobs were tuned on the 948 CALIB problems only:
axiom `price_mult 3.0, elasticity 1.0, switch_pressure 0.25`; fixed1-edf `shed_factor 1.5`.

Goodput = on-time correct answers per GPU-hour. "vs EDF" compares with the strongest baseline,
one answer per request under the same deadline scheduler.

| load | fixed1 (FIFO) | fixed1-edf | **axiom** | axiom vs EDF | axiom accuracy (answered) | axiom p90 latency | bestk | axiom-static |
|---|---|---|---|---|---|---|---|---|
| 0.5× | 2164 | 2164 | **2200** | **+1.7%** | 54.1% (EDF 52.0%) | 46.8 s (EDF 15.6 s) | 79 | 71 |
| 0.75× | 3204 | 3204 | **3239** | **+1.1%** | 52.7% (51.8%) | 42.7 s | 61 | 65 |
| 1× | 4214 | 4214 | **4249** | **+0.8%** | 51.6% (51.2%) | 37.2 s | 58 | 63 |
| 1.25× | 5332 | 5332 | 5334 | 0.0% | 51.7% (51.7%) | 36.5 s | 56 | 60 |
| 1.5× | 1006 | **5906** | 5722 | −3.1% | 50.7% (50.9%) | 59.3 s | 54 | 60 |
| 2× | 409 | **6682** | 6561 | −1.8% | 49.5% (49.4%) | 57.7 s | 52 | 56 |

### What this shows (honest reading)

1. **The deadline-aware scheduler is the big win.** Past capacity, plain FIFO collapses (every request waits
   behind a growing queue and misses its deadline). Earliest-deadline-first admission plus shedding keeps
   goodput rising: **5.9× FIFO at 1.5× load and 16× at 2× load.**
2. **Adaptive compute adds only a little under deadlines.** Below capacity, AxiomServe beats the same scheduler
   with one answer by **+0.8% to +1.7%** by spending spare GPU time on extra answers for uncertain problems
   (+2.1 accuracy points at 0.5× load). At and above capacity the tuned `switch_pressure` turns it into
   fixed@1, so it ties at 1.25× and loses 2–3% at overload (the switch reacts a little late, and the
   requests that were already drawing extra answers cost slots).
3. **Why the Phase 5 savings don't become goodput.** Phase 5 saved ~40% of tokens *against majority-of-4*.
   Under deadlines the real competitor is a single answer, which is 4× cheaper than majority-of-4 and only
   ~8 points less accurate (bestk accuracy 59.9% vs 52.0%). Early forced answers are weak (MATH probe accuracy
   ≤ 23%), so stopping early rarely beats just answering once.
4. **Fixed multi-answer policies are not deployable at these loads.** bestk (≈1146 tokens/request) and
   axiom-static (≈747) need 2.6–4× the GPU time of fixed@1, so even 0.5× load is over their capacity: queues
   grow, p90 latency reaches 10–25 minutes, and goodput is 1–4% of fixed@1. Their *accuracy* is the highest
   (58–60%), which is exactly why goodput, not accuracy, is the right metric.
5. **Cost of adaptivity:** AxiomServe's p90 latency is 2–3× higher at low load (it uses the slack before
   the deadline on purpose), still well inside the 40–60 s SLOs.

Caveats: one workload seed per load (run-to-run noise of ~1% is plausible, so the +0.8–1.7% gains are
suggestive, not proven); the GPU cost model is simulated until the Colab run replaces it with measured
`timing.json`. Phase 7 repeats this on the untouched test split with several seeds.

### Real GPU (Colab T4, vLLM 0.34, fp16)

Same engine and policy, real vLLM decoding plus the HF hidden-state observer on one T4; 600 s of Poisson
arrivals per load (~830-1770 requests), scheduler knobs from the calib tuning above.

Measured cost model: `a = 0.0196 s` per decode step, `b = 0.00083 s` per sequence in the batch,
`observe = 0.00029 s` per observed token. Capacity (saturated fixed@1): **1.94 requests/s**.

| load | fixed1 (FIFO) | fixed1-edf | axiom | axiom vs EDF | axiom-static | p90 latency EDF / axiom |
|---|---|---|---|---|---|---|
| 0.75× | 2475 | 2480 | 2448 | **−1.3%** | 43 | 24.4 s / 52.3 s |
| 1.5× | 816 | **4171** | 4064 | **−2.6%** | 43 | 44.3 s / 57.7 s |

**What the GPU run shows**

1. **The scheduler result holds on real hardware:** at 1.5× load EDF + shedding delivers **5.1×** the goodput
   of FIFO (simulator: 5.9×).
2. **The small adaptive-compute gain does not survive real costs.** On the T4, AxiomServe is 1.3% *below*
   the scheduler-only baseline under capacity (simulator: +1.1%) and 2.6% below at overload. Its answered
   accuracy is no higher (55.6% vs 56.2%), and 53 requests were force-stopped by their deadline.
3. **Why the simulator was optimistic:** the measured per-sequence cost `b` is **2.4×** the default guess
   and the observer is **2×** the guess, so every extra answer and every checkpoint costs more on a real T4
   than the simulator charged. The simulator overestimated capacity by about 24% (2.41 vs 1.94 requests/s).
   Phase 7 re-runs the replay benchmark with this measured `timing.json`, so offline and live numbers use
   the same costs.
4. **The live API works end to end:** `/v1/solve` returns answers with per-answer stop decisions and
   P(correct), and `/metrics` exposes queue length, shed count, price and seconds per decode step
   (16.7 ms on the T4).

**Phase 6 conclusion.** The deadline-aware scheduler is a robust win (5–16× goodput over FIFO past
capacity, simulated and real). Learned adaptive compute, which saves ~40% of tokens against majority-of-4
offline, gives no goodput gain against single-answer serving under 40–60 s deadlines on a T4. Under SLOs, the
cheap single answer plus good scheduling is the baseline to beat. Phase 7 tests where adaptivity can still
pay: longer deadlines, the multi-seed test split, and a 7B model whose answers are more expensive.

## Gaps closed after the first GPU run (checked against the project spec)

The spec promised three Phase 6 pieces that were missing after the first GPU run. All three are now
built and tested (131 tests pass).

**1. gRPC API** (`proto/axiomserve.proto`, `engine/grpc_server.py`). `Solve`, `SolveMany` (a bidirectional
stream: many problems in flight, replies in completion order, matched by `tag`) and `Health`. It runs in
the same process as the HTTP API (`axiom serve --grpc-port 50051`) and shares one `EngineThread`, so both
protocols build requests through the same function. A test checks that gRPC and HTTP return identical
answers and decisions for the same problem, and that bad requests map to `NOT_FOUND` / `INVALID_ARGUMENT`.
Client: `axiom ask --question "..." --deadline 30`. Stubs: `axiom gen-grpc`.

**2. Preemption under KV-cache pressure** (`SchedulerConfig.kv_tokens`, `--kv-tokens`). The engine owns
KV admission: every active answer holds prompt + written tokens + one quantum, and the total is kept under
the cache size vLLM reports (139,264 tokens on the T4 run). When it would overflow, answers are preempted
by recompute, as vLLM does. Victims:
* AxiomServe: answers of requests that **already have an answer** first (an extra draw has the lowest
  marginal value), then the latest deadline.
* FIFO baseline: the most recently admitted answer (vLLM's rule).

Paused answers resume before new requests are admitted and pay a recompute prefill. Tests show that with a
tiny cache the answers and token costs are **identical** to an unlimited cache (only time is lost), that
the cache limit holds at every decode call, and that each rule picks the expected victim. `/metrics` adds
`axiom_kv_tokens_used`, `axiom_paused_answers` and `axiom_preemptions_total`.
*Honest note:* on the T4 with a 1.5B model and 32 answers per batch, the worst case (~80k tokens: 32 × (prompt + 2,048)) fits in
the 139k-token cache, so preemption never fires there. It matters for bigger batches and for the 7B model
(smaller cache), which Phase 7 runs.

**3. Fuller Triton kernel** (`gpu/entropy_kernel.py`). The same single pass over the 151,936 logits now
also returns the **top-1 − top-2 margin** and the **top-5 probability mass**. Each lane keeps its own
top-5 by a 5-step sorted insertion, and the global top-5 is merged at the end with ties counted exactly.
There is still no sort and no float32 copy of the vocabulary. In Triton's interpreter it matches PyTorch to
2e-6 on all five statistics, including tie cases (equal logits within one lane, across lanes, and only two
finite tokens). The re-encoder now saves `margin` and `top5` per token for the Phase 7 feature ablation. GPU
speed, re-measured on the T4 (`axiom kernel-bench`, Phase 7 Colab run): **4.4 ms vs 140 ms for PyTorch
(32× faster), 0.1 MB vs 7.4 GB of extra memory**. Computing the margin and top-5 too costs about 2 ms over
the entropy-only kernel (2.4 ms, 46×).

