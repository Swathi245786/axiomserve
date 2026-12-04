# AxiomServe

**An adaptive LLM inference engine with a learned compute controller and a deadline-aware scheduler.**

A frozen open-weight LLM (Qwen2.5-1.5B-Instruct, served with vLLM) answers math and coding requests. A
small model that I trained, the *controller*, watches the LLM while it generates: token probabilities,
entropy, agreement between answers, hidden states. For each request it decides whether to **return now**,
**keep reasoning**, or **draw another answer**. A deadline-aware scheduler shares the GPU across users,
and the whole system runs as a containerized, autoscaled, monitored service.

**Main question:** does a learned controller deliver more *verified-correct answers, on time, per
GPU-hour* (goodput) than serving every request with a fixed budget (one answer, best-of-N, majority vote,
token caps, entropy thresholds)?

```mermaid
flowchart LR
    C[Clients<br/>HTTP / gRPC] --> S[Deadline-aware scheduler<br/>EDF, shedding, KV preemption]
    S --> E[Engine: continuous batching<br/>32-token steps]
    E --> L[LLM on GPU<br/>vLLM]
    L -- logprobs, entropy,<br/>hidden states --> K[Triton kernel +<br/>feature extractor]
    K --> P[Learned controller<br/>stop / continue / branch]
    P --> E
    E --> V[Verifiers<br/>math equivalence, code sandbox]
    E -. metrics .-> M[Prometheus → Grafana<br/>KEDA autoscaling on queue depth]
```

## Headline results (held-out test split, 95% CIs)

Everything below was measured once, on problems that no training, tuning or design decision ever touched.

**1. Quality per token (no deadlines).** The deployed policy vs majority vote of 4 answers:

| Dataset | Accuracy | Tokens per problem | vs majority-of-4 |
|---|---|---|---|
| GSM8K (1,319) | **79.3%** vs 78.4% | 745 vs 1,183 | **+0.9 pts [+0.1, +1.8], 37% fewer tokens** |
| MATH-500 | **59.8%** vs 57.6% | 1,446 vs 2,368 | **+2.2 pts [+0.5, +4.0], 39% fewer tokens** |
| MBPP (497) | 41.9% vs 43.3% (re-rank of 4) | 302 vs 442 | −1.3 pts [−3.5, +0.8], 32% fewer |
| HumanEval (164, never trained on) | 56.9% vs 59.2% | 267 vs 750 | −2.3 pts [−6.1, +1.5], 64% fewer |

On math it is **more accurate and cheaper at the same time**. Ablations show where the gain comes from:
deciding *when to draw another answer* (removing branching falls back to single-answer accuracy) and
the learned gain model (without it, MATH needs 37% more tokens to match the reference).

**2. Serving under deadlines (real T4 cost model, 5 seeds).** The **deadline-aware scheduler is the big
win: 5.8× the goodput of first-come-first-served at 1.5× load** (3,541 vs 613 on-time-and-correct per
GPU-hour). Adaptive compute does *not* add goodput on a T4: re-tuning on calibration problems chooses
"one answer per request" at every deadline level (−1.9% to +0.6% otherwise). That is because a second
answer costs more GPU time than the accuracy it adds. The controller is a *quality* knob, not a *goodput*
knob, on this hardware.

**3. Does it hold at 7B?** On the same 600 problems, Qwen2.5-7B (AWQ) gains only +1.3 pts from
majority-of-4 on GSM8K (1.5B: +7.8), and its 4 answers agree 89% of the time. On MATH it still gains
+4.3 pts. The pipeline and controller transfer unchanged (MATH correctness AUROC 0.92). And at equal T4
time, **one 7B answer beats four 1.5B answers** (MATH 71.7% vs 59.0%).

**4. Systems pieces**
* **Triton kernel:** exact full-vocabulary entropy + top-1/top-2 margin + top-5 mass for a 151,936-token
  vocabulary in one pass. **32× faster than PyTorch (4.4 ms vs 140 ms), 0.1 MB vs 7.4 GB extra memory**
  on a T4 (entropy only: 46×).
* **Parity:** the live engine reproduces the offline evaluation exactly (942 problems × 4 orders,
  controller outputs within 3.3e-06).
* **Production layer:** Docker image, Kubernetes with probes and a GPU-node overlay, **KEDA autoscaling on
  queue depth**, Prometheus metrics and a 14-panel Grafana dashboard, plus an HTTP load generator. On a
  local kind cluster, 1 → 4 replicas gave ~3.9× the on-time correct answers per minute with nothing shed.

**Honest negatives:** hidden-state probes and a GRU over the trajectory do not reliably beat simple
log-prob features. Calibration and the preemption victim rule make no significant difference. The
gain model does not transfer to unseen code (HumanEval). The LeetCode test split is beyond this model
(4% solved).

Full write-ups, one per phase: [PHASE1](docs/PHASE1.md) · [2](docs/PHASE2.md) · [3](docs/PHASE3.md) ·
[4](docs/PHASE4.md) · [5](docs/PHASE5.md) · [5B](docs/PHASE5B.md) · [6](docs/PHASE6.md) ·
[7](docs/PHASE7.md) · [8](docs/PHASE8.md).

## Phases

| Phase | What | Status |
|---|---|---|
| 1 | Datasets, leakage-free splits, math + code verifiers, Docker sandbox, CI | done |
| 2 | Trace collection with vLLM (Colab T4) + labeling on the laptop | done |
| 3 | Controller v1: features, multi-task predictor, calibration, offline policy evaluation | done |
| 4 | Triton entropy kernel, hidden-state probes, controller v2, probe-free + GRU controllers | done |
| 5 / 5b | Value-of-compute policy (contextual-bandit gain model, price dial), routing; LeetCode data | done |
| 6 | Live engine: continuous batching, deadline-aware scheduler, KV preemption, HTTP + gRPC, parity | done |
| 7 | Test-split evaluation, baselines, ablations, multi-seed serving study, re-tuning, 7B check | done |
| 8 | Docker, Kubernetes (GPU node, probes, KEDA autoscaling), Prometheus/Grafana | done |

## Quickstart

```bash
# install uv once: https://docs.astral.sh/uv/
uv sync --extra ml --extra serve --extra report
uv run pytest                                  # unit tests, offline, CPU only
uv run axiom prepare-data && uv run axiom verify-gold

# Phases 2-5: collect traces on a GPU (notebooks/), label, train
uv run axiom label --run runs/main
uv run axiom train-policy --run runs/main runs/code --out models/policy_v1b

# Phase 6: live engine
uv run axiom serve                             # HTTP :8000 (/v1/solve, /health, /ready, /metrics) + gRPC :50051
uv run axiom ask --uid <problem-id> --dataset gsm8k

# Phase 7: test-split experiments
uv run axiom eval-test                         # every method + ablations, bootstrap CIs, Pareto plots
uv run axiom serve-study                       # goodput: 5 seeds, longer deadlines, KV limit
uv run axiom serve-retune                      # re-tune the scheduler per deadline
uv run python scripts/compare_7b.py            # 1.5B vs 7B on the same problems

# Phase 8: production stack (see docs/PHASE8.md for Kubernetes + autoscaling)
uv run axiom export-demo
docker compose -f deploy/docker-compose.yml up --build -d    # API :8000, Prometheus :9090, Grafana :3000
uv run axiom loadtest --rps 0.5,2,4 --step-seconds 120 --deadline 60
```

## Layout

```
src/axiomserve/
  data/          dataset loaders, prompt templates, hash-based splits
  verify/        math answer extraction + equivalence, code verifier, sandboxes (subprocess / Docker)
  traces/        Phase 2: vLLM collector, labeler, statistics, GPU re-encoder
  controller/    Phases 3-5: features, controllers (MLP, probe-free, GRU), probes, value-of-compute policy
  gpu/           Phase 4: Triton kernel (entropy, margin, top-5 mass in one pass)
  engine/        Phases 6-8: live engine, scheduler, replay/vLLM backends, HTTP + gRPC APIs, benchmarks,
                 test-split evaluation, export bundle + load generator
deploy/          Phase 8: Dockerfiles, docker-compose, Prometheus, Grafana dashboard, Kubernetes (+ GPU overlay)
notebooks/       Colab notebooks for every GPU run
scripts/         one-off analyses (1.5B vs 7B)
tests/           unit + integration tests (offline, CPU)
docs/            PHASE1-8.md: how each phase works and what it found
```

Data from Hugging Face: `openai/gsm8k`, `EleutherAI/hendrycks_math`, `HuggingFaceH4/MATH-500`,
`google-research-datasets/mbpp`, `openai/openai_humaneval`, `newfacade/LeetCodeDataset`.
