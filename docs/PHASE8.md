# Phase 8 – Production layer: Docker, Kubernetes, Prometheus/Grafana

**Goal:** run AxiomServe like a production service: a container image, a Kubernetes deployment with health
checks and a GPU node variant, autoscaling on queue depth, and live dashboards. All of it can be tried on a
laptop (no GPU needed). The same files move to a GPU cluster by switching one overlay.

## What was built

| Piece | File(s) | What it does |
|---|---|---|
| Serving bundle | `axiom export-demo` → `deploy/bundle/` | Policy + recorded answers of 50 EVAL problems per dataset + the measured T4 cost model, in one small folder. The container does not need the multi-GB `runs/`. |
| CPU image | `deploy/docker/Dockerfile` | Two-stage build: CPU-only PyTorch, non-root user, `HEALTHCHECK` on `/ready`, ports 8000 (HTTP) + 50051 (gRPC). Replay backend: the full scheduler + controller run on recorded answers and sleep for the modeled GPU time, so one pod behaves like one T4. |
| GPU image | `deploy/docker/Dockerfile.gpu` | Built on the vLLM image (same vLLM version as the trace collection); `AXIOM_BACKEND=vllm` serves the live model. |
| Entrypoint | `deploy/docker/entrypoint.sh` | Builds the `axiom serve` command from environment variables (`AXIOM_BACKEND`, `AXIOM_MAX_BATCH`, `AXIOM_SCHEDULER`, ...). |
| Health checks | `GET /health`, `GET /ready` | Liveness (HTTP server answers) and readiness (engine thread running). |
| Metrics | `GET /metrics` | Queue length, batch occupancy, price multiplier, KV use, preemptions, request/answer/token/shed counters, **on-time-and-correct counter (goodput)**, latency histogram. |
| Local stack | `deploy/docker-compose.yml` | AxiomServe + Prometheus (5 s scrape) + Grafana with the dashboard pre-loaded. |
| Dashboard | `deploy/grafana/make_dashboard.py` → `dashboards/axiomserve.json` | 14 panels: goodput per GPU-hour, requests/s, accuracy, p50/p90/p99 latency, queue per pod, batch occupancy, answers drawn per request (adaptive compute at work), price multiplier, tokens/s, KV and preemptions. |
| Kubernetes | `deploy/k8s/` (kustomize) | Namespace, Deployment (startup/readiness/liveness probes, non-root, read-only root filesystem, resource requests), Service, in-cluster Prometheus (pod discovery) and Grafana. |
| Autoscaling | `deploy/k8s/keda-scaledobject.yaml` | KEDA scales on `sum(axiom_queue_length)`: one replica per 8 queued requests, 1–4 replicas, fast scale-up, slow scale-down. |
| GPU variant | `deploy/k8s/gpu/` | Patch: `nvidia.com/gpu: 1`, node selector + toleration for GPU nodes, `/dev/shm`, model cache volume, 10-minute startup probe for vLLM. |
| Load generator | `axiom loadtest`, `deploy/k8s/loadtest-job.yaml` | Poisson traffic in steps (e.g. 0.5 → 3 → 6 req/s), per-step table of goodput and latency; in-cluster Job with a fresh connection per request so every replica gets traffic. |

**Why autoscale on queue depth, not CPU?** The engine's work happens on the GPU and in one engine thread;
CPU use says little about load. The queue (requests waiting for a batch slot) is the direct signal that
deadlines are at risk. It is also the signal the scheduler itself reacts to: the price of extra compute
rises with the queue.

**Why KEDA?** A standard HPA can only use custom metrics through a metrics adapter. KEDA reads Prometheus
directly and creates the HPA itself, so there is one small file instead of an adapter plus rules.

## How it was checked

* `tests/test_phase8.py` (4 tests): the bundle is self-contained, and its replay data is identical
  answer-for-answer (including hidden states and entropies) to the full runs. Scheduler-knob files load.
  The load generator drives a live uvicorn server with no errors. The **exact container command line**
  (`entrypoint.sh`) serves the bundle and answers `/ready`, `/v1/examples`, `/v1/solve`, `/metrics`.
* `tests/test_phase6.py`: `/ready`, `/v1/examples`, the latency histogram and the new counters.
* All 19 dashboard PromQL queries parse. All Kubernetes objects (base and GPU overlay, rendered the way
  kustomize does) pass the Kubernetes 1.33 API schemas in strict mode.
* Building the image and running the cluster happen on the Mac (instructions below). The cloud workspace
  used for development has no access to Docker Hub.

## First run on the Mac (Docker Compose, one CPU replica = one modeled T4)

Bundle: 192 held-out problems (GSM8K, MATH, MBPP, LeetCode), 35.6 MB. Image built in 65 s. Load test
`axiom loadtest --rps 0.5,2,4 --step-seconds 120 --deadline 60`:

| rate (req/s) | sent | answered | shed | on time & correct | answers per request | p50 / p90 latency (s) |
|---|---|---|---|---|---|---|
| 0.5 | 54 | 54 | 0 | 22 (41%) | **2.57** | 32.7 / 56.0 |
| 2 | 245 | 245 | 0 | 91 (37%) | **1.09** | 45.8 / 60.0 |
| 4 | 484 | 441 | 43 | 69 (14%) | 1.33 | 58.7 / 65.0 |

* **Adaptive compute follows the load.** With spare capacity the controller buys about 2.6 answers per
  request. Near capacity, the load-dependent price cuts that to about 1.1, close to single-answer serving.
* **One replica saturates near 2 req/s.** At 4 req/s (≈ 1.7× one T4's single-answer capacity) the
  scheduler sheds 9% of requests and most of the rest finish just past the 60 s deadline. Goodput falls
  from 91 to 69. This is the case autoscaling on queue depth (section B) is for: a second replica
  restores capacity instead of letting latency run into the deadline.
* Accuracy here (≈ 40%) reflects the demo mix, which includes LeetCode (hard for a 1.5B model); it is not
  comparable to the per-dataset tables in Phase 7.

---

## Autoscaling run on the Mac (kind + KEDA, CPU replay replicas)

The load-test Job (`deploy/k8s/loadtest-job.yaml`) sent Poisson traffic at 0.5, 3 and 6 requests/s for
3 minutes each, 60 s deadline, opening a fresh connection per request so new replicas get traffic.

| rate (req/s) | sent | answered | shed | errors | on time & correct | answers / request | p50 / p90 latency |
|---|---|---|---|---|---|---|---|
| 0.5 | 89 | 89 | 0 | 0 | 48 | 2.40 | 33.3 / 54.1 s |
| 3 | 529 | 525 | 0 | 4 | 232 | 1.95 | 44.5 / 62.3 s |
| 6 | 1088 | 1088 | 0 | 0 | 399 | 1.34 | 45.1 / 59.9 s |

Scaling events (HPA created by KEDA, target 8 queued requests per replica): 1 → 3 → 4 replicas as the
queue built at 3 requests/s, a brief 4 → 3 → 4, and then 3 → 2 → 1 after the load ended.

What it shows:

* **Scaling is close to linear.** At 6 requests/s with up to 4 replicas the cluster delivered about
  **133 on-time correct answers per minute**, against 34.5 per minute for one replica at 4 requests/s in the
  Compose run: about 3.9× the goodput with 4× the replicas, and **nothing was shed** where one replica shed 9%.
* **Extra capacity becomes extra answers.** With spare replicas at 3 requests/s the controller still drew
  1.95 answers per request; at 6 requests/s it fell back to 1.34 to stay inside the deadline.
* The first `FailedGetExternalMetric` events came from Prometheus still starting; they stopped once it was up.

**One bug found and fixed.** During the brief 4 → 3 scale-down one pod ended in `Error` and the 3 requests/s
step lost 4 requests. Kubernetes sent SIGTERM and force-killed the pod after the default 30 s, while it
still had requests in flight that can run up to 60 s. Fixes:

* the server now drains in-flight requests for up to `--drain-seconds` (default 90 s) on shutdown;
* the pod gets `terminationGracePeriodSeconds: 120` and a `preStop` sleep of 10 s, so the Service stops
  sending it new requests before it stops listening;
* scale-down waits for a 180 s window (a full load step) to avoid the down-then-up flapping seen here;
* Compose gets `stop_grace_period: 120s` for the same reason. The unused KEDA `pollingInterval` /
  `cooldownPeriod` (they only apply to scale-to-zero) were removed, which also clears KEDA's warnings.

**Re-run after the fix** (same Job, rebuilt image):

| rate (req/s) | sent | answered | shed | errors | on time & correct | answers / request | p50 / p90 latency |
|---|---|---|---|---|---|---|---|
| 0.5 | 89 | 88 | 0 | 1 | 46 | 2.41 | 31.8 / 53.6 s |
| 3 | 529 | 529 | 0 | 0 | 225 | 1.98 | 47.1 / 62.4 s |
| 6 | 1095 | 1095 | 0 | 0 | 404 | 1.35 | 45.6 / 59.6 s |

The scale-up and scale-down steps now lose nothing (0 errors at 3 and 6 requests/s), and the results
otherwise repeat the first run within noise (about 135 on-time correct answers per minute at 6 requests/s).
The single error in the first step came at the very start: the Job was started right after
`kubectl rollout restart`, while the old pod was still being replaced. Waiting for
`kubectl -n axiomserve rollout status deployment/axiomserve` before starting load avoids it.

## Run it: A) Docker Compose (simplest)

From the repository root, with Docker Desktop running:

```bash
uv run axiom export-demo                                  # writes deploy/bundle (once)
docker compose -f deploy/docker-compose.yml up --build -d # first build downloads PyTorch: ~5 min
curl localhost:8000/ready                                 # {"ready": true}
uv run axiom loadtest --rps 0.5,2,4 --step-seconds 120 --deadline 60
```

Open Grafana at <http://localhost:3000> (the AxiomServe dashboard is the home page) and Prometheus at
<http://localhost:9090>. Stop with `docker compose -f deploy/docker-compose.yml down`.

## Run it: B) Kubernetes on the laptop with autoscaling (kind)

```bash
brew install kind kubectl
kind create cluster --name axiom
docker build -f deploy/docker/Dockerfile -t axiomserve:cpu .
kind load docker-image axiomserve:cpu --name axiom
kubectl apply --server-side -f https://github.com/kedacore/keda/releases/download/v2.20.2/keda-2.20.2.yaml
kubectl -n keda wait --for=condition=Available deployment --all --timeout=180s
kubectl apply -k deploy/k8s
kubectl -n axiomserve get pods -w                         # wait for axiomserve, prometheus, grafana: Running
```

Watch it scale:

```bash
kubectl -n axiomserve port-forward svc/grafana 3000:3000 &     # dashboard at localhost:3000
kubectl apply -f deploy/k8s/loadtest-job.yaml                  # 0.5 → 3 → 6 requests/s, 3 min each
kubectl -n axiomserve get hpa,pods -w                          # replicas grow as the queue builds
kubectl -n axiomserve logs -f job/axiom-loadtest               # per-step table at the end
```

Clean up: `kind delete cluster --name axiom`.

## Run it: C) A real GPU cluster

1. Build and push the GPU image: `docker build -f deploy/docker/Dockerfile.gpu -t <registry>/axiomserve:gpu .`
   and `docker push ...`; add `newName: <registry>/axiomserve` in `deploy/k8s/gpu/kustomization.yaml`.
2. The cluster needs the NVIDIA device plugin or GPU operator, so nodes advertise `nvidia.com/gpu`.
   Then install KEDA as above.
3. `kubectl apply -k deploy/k8s/gpu`. Each replica takes one GPU. Replace the `models` emptyDir with a
   PersistentVolumeClaim so weights are not downloaded again on every scale-up.

## Production notes and limits

* **Configuration matters more than the controller under SLOs.** Phase 7 showed that on a T4 the scheduler
  should serve one answer per request under 1–4× deadlines (`switch_pressure = 0`). Pass a tuned file with
  `AXIOM_SCHEDULER=/app/bundle/<tuned>.json` to deploy that, and keep adaptive compute for traffic
  without deadlines or on hardware where extra answers are cheaper.
* **One engine per GPU.** The engine thread owns the GPU, so scaling is horizontal (more pods), never more
  workers per pod.
* **Grafana runs with anonymous admin** for local use only. Put it behind authentication in a shared cluster.
* **Cold starts:** a replay pod is ready in seconds. A vLLM pod needs minutes (weights + CUDA graphs).
  That is why scale-down is slow (one pod per minute after a 3-minute window).
