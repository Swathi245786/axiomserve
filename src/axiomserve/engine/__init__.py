"""Phase 6: the live AxiomServe engine.

bundle.py      load what Phase 5 trained (policy.json, controllers, gain models, hidden probes)
featurizer.py  controller features computed LIVE, with the same code as offline
policy.py      the per-request decision state machine (stop an answer? draw another? which answer?)
backends.py    where tokens come from: recorded traces (replay, CPU) or vLLM (+ HF observer) on a GPU
core.py        the engine loop: continuous batching at checkpoint granularity + deadline-aware scheduler
loadgen.py     Poisson workloads, the serving benchmark and its metrics
parity.py      proof that live decisions equal the offline replay decisions
server.py      an HTTP API (FastAPI)
"""
