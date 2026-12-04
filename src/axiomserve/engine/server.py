"""HTTP API for the live engine (FastAPI).

    POST /v1/solve     {"question": "...", "dataset": "gsm8k", "deadline_s": 30}
                       or {"uid": "gsm8k/..."} to ask a recorded problem (replay backend)
                       -> {"answer", "status", "answers_used", "tokens", "latency_s", "on_time", "decisions"}
    GET  /health       liveness + what is loaded (Kubernetes livenessProbe)
    GET  /ready        200 once the engine thread runs, else 503 (Kubernetes readinessProbe)
    GET  /metrics      Prometheus text format: queue, batch, totals, latency histogram, price multiplier
    GET  /v1/examples  recorded problems this server can answer (replay backend; used by `axiom loadtest`)

The engine runs in ONE background thread (it owns the GPU); HTTP handlers only put requests into an
inbox and wait for the answer, so many clients can be served concurrently.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time

from pydantic import BaseModel

from ..data.prompts import MATH_TEMPLATE
from .core import Engine, SchedulerConfig, WallClock

MATH_DATASETS = ("gsm8k", "math")
LATENCY_BUCKETS = (0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 300.0)


class SolveIn(BaseModel):
    question: str | None = None
    dataset: str = "gsm8k"
    uid: str | None = None
    deadline_s: float | None = None


class BadRequest(ValueError):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


def request_args(et, encode, question: str | None, dataset: str, uid: str | None,
                 deadline_s: float | None) -> dict:
    """Turn an API request (HTTP or gRPC) into Engine.submit arguments; raises BadRequest."""
    if dataset not in et.engine.bundle.policies:
        raise BadRequest(400, f"dataset must be one of {sorted(et.engine.bundle.policies)}")
    task = "math" if dataset in MATH_DATASETS else "code"
    if uid:
        if uid not in et.problems:
            raise BadRequest(404, "unknown uid")
        p = et.problems[uid]
        args = {"uid": uid, "dataset": p["dataset"], "task": p["task"], "prompt_ids": p.get("prompt_ids", [])}
    else:
        if not question or encode is None:
            raise BadRequest(400, "send `question` (live backend) or `uid` (replay backend)")
        if task != "math":
            raise BadRequest(400, "free-text questions are supported for math datasets; "
                                  "code problems need their full LeetCode/MBPP prompt (send a uid)")
        prompt = MATH_TEMPLATE.format(question=question)
        args = {"uid": f"live/{et.totals['requests']}", "dataset": dataset, "task": task,
                "prompt_ids": encode(prompt)}
    args["deadline_s"] = deadline_s
    return args


def reply_dict(req) -> dict:
    s = req.summary()
    return {"answer": req.answer, "status": req.status, "answers_used": s["answers"], "tokens": s["tokens"],
            "latency_s": s["latency_s"], "on_time": s["on_time"], "correct_if_known": req.correct,
            "decisions": req.policy.decisions}


def health_dict(et) -> dict:
    b = et.engine.bundle
    return {"ok": et.thread.is_alive(), "backend": getattr(et.engine.backend, "name", "?"),
            "policies": {d: p.describe() for d, p in b.policies.items()}, "max_batch": et.engine.cfg.max_batch}


class EngineThread:
    def __init__(self, backend, bundle, sched: SchedulerConfig | None = None, problems: dict | None = None):
        self.engine = Engine(backend, bundle, sched or SchedulerConfig(), WallClock(), on_done=self._done)
        self.problems = problems or {}
        self.inbox: queue.Queue = queue.Queue()
        self.waiters: dict[int, tuple] = {}
        self.totals = {"requests": 0, "answered": 0, "shed": 0, "on_time": 0, "on_time_correct": 0, "correct": 0,
                       "graded": 0,
                       "tokens": 0, "answers": 0}
        self.latency_counts = [0] * (len(LATENCY_BUCKETS) + 1)   # last slot: +Inf
        self.latency_sum = 0.0
        self.started_at = time.time()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="axiom-engine")

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=5)

    def _done(self, req):
        s = req.summary()
        self.totals["answered" if req.status == "done" else "shed"] += 1
        self.totals["on_time"] += int(s["on_time"])
        self.totals["tokens"] += int(s["tokens"] or 0)
        self.totals["answers"] += int(s["answers"] or 0)
        if req.correct is not None:
            self.totals["graded"] += 1
            self.totals["correct"] += int(bool(req.correct))
            self.totals["on_time_correct"] += int(bool(req.correct) and s["on_time"])
        if s["latency_s"] is not None:
            lat = float(s["latency_s"])
            self.latency_sum += lat
            i = next((k for k, b in enumerate(LATENCY_BUCKETS) if lat <= b), len(LATENCY_BUCKETS))
            self.latency_counts[i] += 1
        w = self.waiters.pop(req.rid, None)
        if w is not None:
            loop, fut = w
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(req))

    def _loop(self):
        eng = self.engine
        while not self._stop.is_set():
            try:
                while True:
                    args, loop, fut = self.inbox.get_nowait()
                    req = eng.submit(**args)
                    self.waiters[req.rid] = (loop, fut)
                    self.totals["requests"] += 1
            except queue.Empty:
                pass
            if eng.busy():
                eng.step()
            else:
                time.sleep(0.002)

    async def submit(self, **args):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.inbox.put((args, loop, fut))
        return await fut


def build_app(et: EngineThread, encode=None):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="AxiomServe", version="0.6")

    @app.get("/health")
    def health():
        return health_dict(et)

    @app.get("/ready")
    def ready():
        from fastapi.responses import JSONResponse

        ok = et.thread.is_alive()
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/v1/examples")
    def examples(limit: int = 1000, dataset: str | None = None):
        items = [{"uid": u, "dataset": p["dataset"]} for u, p in et.problems.items()
                 if dataset is None or p["dataset"] == dataset]
        return {"examples": items[:max(limit, 0)], "total": len(items)}

    @app.get("/metrics")
    def metrics():
        from fastapi.responses import PlainTextResponse

        e = et.engine
        mult = 10 ** (e.cfg.elasticity * len(e.queue) / max(e.cfg.max_batch, 1)) if e.cfg.deadline_aware else 1.0
        t = et.totals
        hist, cum = [], 0
        for b, c in zip((*LATENCY_BUCKETS, "+Inf"), et.latency_counts):
            cum += c
            hist.append(f'axiom_request_latency_seconds_bucket{{le="{b}"}} {cum}')
        lines = [
            "# TYPE axiom_requests_total counter", f"axiom_requests_total {et.totals['requests']}",
            "# TYPE axiom_answered_total counter", f"axiom_answered_total {et.totals['answered']}",
            "# TYPE axiom_shed_total counter", f"axiom_shed_total {et.totals['shed']}",
            "# TYPE axiom_on_time_total counter", f"axiom_on_time_total {et.totals['on_time']}",
            "# TYPE axiom_queue_length gauge", f"axiom_queue_length {len(e.queue)}",
            "# TYPE axiom_active_answers gauge", f"axiom_active_answers {len(e.active)}",
            "# TYPE axiom_price_multiplier gauge", f"axiom_price_multiplier {min(mult, e.cfg.max_price_mult):.4g}",
            "# TYPE axiom_seconds_per_decode_step gauge", f"axiom_seconds_per_decode_step {e.sec_per_step:.5f}",
            "# TYPE axiom_kv_tokens_used gauge", f"axiom_kv_tokens_used {e.kv_used()}",
            "# TYPE axiom_paused_answers gauge", f"axiom_paused_answers {len(e.paused)}",
            "# TYPE axiom_preemptions_total counter", f"axiom_preemptions_total {e.preemptions}",
            "# TYPE axiom_inbox_length gauge", f"axiom_inbox_length {et.inbox.qsize()}",
            "# TYPE axiom_tokens_total counter", f"axiom_tokens_total {t['tokens']}",
            "# TYPE axiom_answers_drawn_total counter", f"axiom_answers_drawn_total {t['answers']}",
            "# TYPE axiom_graded_total counter", f"axiom_graded_total {t['graded']}",
            "# TYPE axiom_correct_total counter", f"axiom_correct_total {t['correct']}",
            "# TYPE axiom_on_time_correct_total counter", f"axiom_on_time_correct_total {t['on_time_correct']}",
            "# TYPE axiom_max_batch gauge", f"axiom_max_batch {e.cfg.max_batch}",
            "# TYPE axiom_uptime_seconds gauge", f"axiom_uptime_seconds {time.time() - et.started_at:.1f}",
            "# TYPE axiom_request_latency_seconds histogram", *hist,
            f"axiom_request_latency_seconds_sum {et.latency_sum:.4f}",
            f"axiom_request_latency_seconds_count {cum}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/solve")
    async def solve(body: SolveIn):
        try:
            args = request_args(et, encode, body.question, body.dataset, body.uid, body.deadline_s)
        except BadRequest as e:
            raise HTTPException(e.code, e.msg) from None
        return reply_dict(await et.submit(**args))

    return app
