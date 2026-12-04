"""The engine loop: continuous batching at checkpoint granularity, plus a deadline-aware scheduler.

ONE ITERATION (step):
  1. admit waiting requests into the batch (earliest deadline first), shed hopeless ones
  2. DECODE: every active answer is continued by up to `quantum` (32) tokens, never past its next
     checkpoint (32, 64, 128, 256, 384, 512, 768, end) - one batched backend call
  3. at a checkpoint: forced-answer probes, observer (hidden states), features, controller -> the
     policy decides: keep writing / stop this answer early; after an answer: draw another / answer
  4. finished requests get their answer (the noisy-OR / vote / rerank winner)

Each request writes its answers ONE AT A TIME (that is what lets the policy stop drawing), while
many requests share every GPU batch. New requests join the batch within one quantum.

THE SCHEDULER (deadline_aware=True, the full AxiomServe mode) adds three rules on top of the policy:
  * price of compute: lambda_eff = lambda * 10^(elasticity * queued/max_batch): when requests are
    waiting, every running request becomes more frugal (the "dial" from Phase 5)
  * deadlines: stop an answer early (math) or skip another draw if continuing would miss the deadline
  * admission: earliest-deadline-first; requests that cannot finish in time are shed immediately
    (a fast "no" frees GPU time for requests that can still make it)

KV-CACHE PRESSURE (kv_tokens = the cache size vLLM reports, e.g. 139,264 tokens on a T4):
every active answer holds prompt + written tokens (+ one quantum about to be written) in the KV
cache. The engine keeps the total under kv_tokens itself, so vLLM never has to evict blindly:
  * PREEMPTION by recompute (as in vLLM): when the batch would overflow, a victim answer is
    paused and its KV released; when it resumes, prompt + written tokens are prefilled again
    (replay charges that prefill time; with vLLM it really happens, cheaper with prefix caching)
  * victims, deadline-aware: answers of requests that ALREADY HAVE an answer first (an extra draw
    is worth the least), then the latest deadline, then the biggest footprint
  * victims, FIFO baseline: the most recently admitted answer (vLLM's default rule)
  * paused answers resume before new requests are admitted (in deadline order when deadline-aware)
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..controller.features import answer_key
from ..verify.math_extract import extract_answer
from .backends import Decoding, Step
from .bundle import Bundle, DatasetPolicy
from .featurizer import BranchFeaturizer, probe_logit_features
from .policy import Point, RequestPolicy

# ------------------------------------------------------------------------------------- clocks

class SimClock:
    """Simulated GPU time: advanced by the backend's cost model (replay)."""
    simulated = True

    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def spend(self, seconds: float) -> None:
        self.t += seconds

    def wait_until(self, t: float) -> None:
        self.t = max(self.t, t)


class WallClock:
    """Real time (vLLM): backend calls take the time they take."""
    simulated = False

    def __init__(self):
        self.t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def spend(self, seconds: float) -> None:
        pass

    def wait_until(self, t: float) -> None:
        d = t - self.now()
        if d > 0:
            time.sleep(min(d, 0.05))


# ------------------------------------------------------------------------------------- state

@dataclass
class SchedulerConfig:
    max_batch: int = 32            # answers decoded together
    quantum: int = 32              # tokens per decode call (all checkpoints are multiples of 32)
    deadline_aware: bool = True    # AxiomServe scheduler on/off (off: FIFO, policy at a fixed price)
    elasticity: float = 1.0        # lambda multiplier = 10^(elasticity * queued / max_batch)
    max_price_mult: float = 100.0
    guard: float = 0.9             # plan to finish within this fraction of the remaining time
    shed_factor: float = 1.0       # shed if (this x a typical answer's time) no longer fits before the deadline
    deadline_stop: bool = True     # allow answering early (math) when the deadline is near
    price_mult: float = 1.0        # base price multiplier: moves the policy along its trained lambda frontier
    switch_pressure: float = float("inf")  # admit as fixed@1 when queued/max_batch >= this (load-based fallback)
    kv_tokens: float = float("inf")  # KV-cache capacity in tokens; inf = never preempt
    victim_rule: str = "auto"        # preemption victims: auto (value if deadline-aware, else lifo) | value | lifo


@dataclass
class Request:
    rid: int
    uid: str
    dataset: str
    task: str
    prompt_ids: list[int]
    arrival: float
    deadline: float = float("inf")
    rotation: int = 0              # replay: first recorded answer to serve
    seed: int = 0
    reference: object = None       # the Problem (live verification)
    policy: RequestPolicy | None = None
    status: str = "queued"         # queued | active | done | shed
    answers_started: int = 0
    t_admit: float | None = None
    t_done: float | None = None
    answer: str | None = None
    correct: bool | None = None
    gen_tokens: int = 0            # tokens actually decoded (answers)
    probe_tokens: int = 0          # tokens actually decoded by probes
    probes: int = 0
    wasted_tokens: int = 0         # speculative continuations thrown away when the policy stopped
    forced_stops: int = 0          # answers cut short by the deadline rule
    vetoed_draws: int = 0          # draws skipped by the deadline rule
    lam_max: float = 0.0           # highest price applied
    switched: bool = False         # served as fixed@1 because the GPU was busy
    preempted: int = 0             # times one of its answers was paused for KV-cache space

    @property
    def tokens(self) -> float:     # cost under the Phase 3-5 convention
        return self.policy.tokens if self.policy else 0.0

    def summary(self) -> dict:
        lat = None if self.t_done is None else self.t_done - self.arrival
        return {"rid": self.rid, "uid": self.uid, "dataset": self.dataset, "status": self.status,
                "answers": len(self.policy.picks) if self.policy else 0, "tokens": self.tokens,
                "gen_tokens": self.gen_tokens, "probe_tokens": self.probe_tokens, "probes": self.probes,
                "wasted_tokens": self.wasted_tokens,
                "latency_s": lat, "deadline_s": self.deadline - self.arrival,
                "on_time": bool(self.t_done is not None and self.t_done <= self.deadline),
                "correct": self.correct, "forced_stops": self.forced_stops, "vetoed_draws": self.vetoed_draws,
                "lambda_max": self.lam_max, "switched": self.switched, "preempted": self.preempted}


@dataclass
class Branch:
    req: Request
    step: Step
    feat: BranchFeaturizer
    sample_key: int                # sample index used in answer keys
    chosen: list = field(default_factory=list)
    ranks: list = field(default_factory=list)
    topk: list = field(default_factory=list)
    eos: bool = False
    probes: int = 0
    wait: dict | None = None       # waiting for a probe: {"c", "fin", "purpose": features|answer, "pt"}
    plen: int = 0                  # prompt tokens (KV footprint)
    admitted_at: int = 0           # admission order (FIFO victim rule)


# ------------------------------------------------------------------------------------- engine

class Engine:
    def __init__(self, backend, bundle: Bundle, sched: SchedulerConfig | None = None, clock=None,
                 on_done=None, log=None):
        self.backend, self.bundle = backend, bundle
        self.cfg = sched or SchedulerConfig()
        self.clock = clock or SimClock()
        self.on_done = on_done
        self.dec: Decoding = getattr(backend, "decoding", None) or Decoding()
        self.log = log
        self.queue: deque[Request] = deque()
        self.active: list[Branch] = []
        self.paused: list[Branch] = []   # preempted answers waiting for KV-cache space
        self.done: list[Request] = []
        self.preemptions = 0
        self.recompute_tokens = 0
        self._order = itertools.count()
        self._rid = itertools.count()
        t = getattr(backend, "timing", None)
        # seconds per decode step at a typical batch: refined from measurements as we go
        self.sec_per_step = (t.a + t.b * self.cfg.max_batch / 2) if t else 0.03
        self.avg_answer_tokens: dict[str, float] = {}
        self.iterations = 0
        self.busy_seconds = 0.0
        self.predictions: dict | None = None  # set to {} to record every controller output (parity test)

    # ---------------------------------------------------------------- public
    def submit(self, uid: str, dataset: str, task: str, prompt_ids: list[int], arrival: float | None = None,
               deadline_s: float | None = None, rotation: int = 0, seed: int = 0, reference=None) -> Request:
        arrival = self.clock.now() if arrival is None else arrival
        r = Request(next(self._rid), uid, dataset, task, prompt_ids, arrival,
                    arrival + deadline_s if deadline_s is not None else float("inf"), rotation, seed, reference)
        r.policy = RequestPolicy(self.bundle.policy_for(dataset), self.bundle.k_max)
        self.queue.append(r)
        return r

    def busy(self) -> bool:
        return bool(self.queue or self.active or self.paused)

    # ---------------------------------------------------------------- KV cache
    def _footprint(self, b: Branch) -> int:
        """KV tokens this answer holds after its next chunk: prompt + written + one quantum."""
        return b.plen + len(b.step.gen_ids) + self.cfg.quantum

    def kv_used(self) -> int:
        return sum(self._footprint(b) for b in self.active)

    def _victim_key(self, b: Branch):
        rule = self.cfg.victim_rule
        if rule == "value" or (rule == "auto" and self.cfg.deadline_aware):
            return (bool(b.req.policy.picks), b.req.deadline, self._footprint(b))
        return (b.admitted_at,)

    def _fit_kv(self) -> None:
        """Preempt answers until the batch fits in the KV cache (always keep at least one)."""
        if self.cfg.kv_tokens == float("inf"):
            return
        used = self.kv_used()
        while used > self.cfg.kv_tokens and len(self.active) > 1:
            v = max(self.active, key=self._victim_key)
            self.active.remove(v)
            self.paused.append(v)
            v.req.preempted += 1
            self.preemptions += 1
            used -= self._footprint(v)

    def _resume(self) -> None:
        """Bring paused answers back while they fit; they pay a recompute prefill."""
        if not self.paused:
            return
        order = sorted(self.paused, key=lambda b: (b.req.deadline, b.admitted_at)) if self.cfg.deadline_aware \
            else list(self.paused)
        used = self.kv_used()
        for b in order:
            fp = self._footprint(b)
            if len(self.active) >= self.cfg.max_batch or (self.active and used + fp > self.cfg.kv_tokens):
                break
            self.paused.remove(b)
            self.active.append(b)
            used += fp
            n = b.plen + len(b.step.gen_ids)
            self.recompute_tokens += n
            t = getattr(self.backend, "timing", None)
            if self.clock.simulated and t is not None:   # vLLM pays the real prefill inside its next call
                self._spend(t.prefill * n)

    # ---------------------------------------------------------------- scheduler helpers
    def _time_for(self, tokens: float) -> float:
        return tokens * self.sec_per_step

    def _lam(self, req: Request) -> float:
        lam = req.policy.spec.lam
        if self.cfg.deadline_aware and lam > 0:
            pressure = len(self.queue) / max(self.cfg.max_batch, 1)
            lam *= self.cfg.price_mult * min(self.cfg.max_price_mult, 10 ** (self.cfg.elasticity * pressure))
        req.lam_max = max(req.lam_max, lam)
        return lam

    def _left(self, req: Request) -> float:
        return (req.deadline - self.clock.now()) * self.cfg.guard

    def _finish(self, req: Request, status: str = "done") -> None:
        req.status = status
        req.t_done = self.clock.now()
        pol = req.policy
        if pol.picks:
            i = pol.best_index()
            req.answer = pol.payload[i]
            req.correct = pol.correct()
        self.done.append(req)
        if self.on_done:
            self.on_done(req)

    def _admit(self) -> None:
        now = self.clock.now()
        if self.cfg.deadline_aware:
            self.queue = deque(sorted(self.queue, key=lambda r: (r.deadline, r.arrival)))
            for r in list(self.queue):  # shed requests that cannot be answered in time
                need = self._time_for(self.avg_answer_tokens.get(r.dataset, 0.0) * self.cfg.shed_factor)
                if now + need > r.deadline:
                    self.queue.remove(r)
                    self._finish(r, "shed")
        self._resume()
        if self.paused:            # paused answers go first: no new admissions until they are back
            return
        used = self.kv_used()
        while self.queue and len(self.active) < self.cfg.max_batch:
            r = self.queue[0]
            plen = self.backend.prompt_len(r.uid) if hasattr(self.backend, "prompt_len") else len(r.prompt_ids)
            if self.active and used + plen + self.cfg.quantum > self.cfg.kv_tokens:
                break              # no KV space for a new request: it waits
            used += plen + self.cfg.quantum
            self.queue.popleft()
            r.status, r.t_admit = "active", now
            if self.cfg.deadline_aware and r.policy.spec.uses_controller and \
                    len(self.queue) / max(self.cfg.max_batch, 1) >= self.cfg.switch_pressure:
                spec = r.policy.spec   # busy GPU: this request gets one answer, run to its end
                r.policy = RequestPolicy(DatasetPolicy(spec.dataset, "fixed", n=1, base_kind=spec.base_kind),
                                         self.bundle.k_max)
                r.switched = True
            self._start_answer(r)

    def _start_answer(self, req: Request) -> None:
        j = req.answers_started
        req.answers_started += 1
        if hasattr(self.backend, "samples"):            # replay: recorded answers in rotation order
            pool = self.backend.samples[req.uid]
            sample = pool[(req.rotation + j) % len(pool)]
        else:
            sample = j
        st = Step(req.uid, sample, req.task, req.prompt_ids, [], req.seed)
        plen = self.backend.prompt_len(req.uid) if hasattr(self.backend, "prompt_len") else len(req.prompt_ids)
        self.active.append(Branch(req, st, BranchFeaturizer(req.uid, sample, req.task, req.dataset, plen), sample,
                                  plen=plen, admitted_at=next(self._order)))

    # ---------------------------------------------------------------- one iteration
    def step(self) -> None:
        self._admit()
        self._fit_kv()
        if not self.active:
            return
        self.iterations += 1
        # ---- 1. ONE batched call: decode chunks + forced-answer probes.
        # A branch waiting for its probe at checkpoint c is ALSO continued from c speculatively;
        # the continuation is kept if the policy says "continue" (the usual case), dropped otherwise.
        dec, pro = [], []
        for b in self.active:
            c = len(b.step.gen_ids)
            chunk = min(self.cfg.quantum, self.dec.next_checkpoint(c, b.req.task, b.req.dataset) - c)
            if b.wait is not None:
                pro.append(b)
                if b.wait["purpose"] == "features" and not b.wait["fin"]:
                    dec.append((b, chunk))
            else:
                dec.append((b, chunk))
        outs, pouts, dt = self.backend.run([b.step for b, _ in dec], [m for _, m in dec],
                                           [b.step for b in pro], [b.wait["c"] for b in pro])
        self._spend(dt)
        steps = max([len(o.token_ids) for o in outs] + ([self.dec.probe_max_tokens] if pro else []), default=0)
        if steps:
            self.sec_per_step = 0.8 * self.sec_per_step + 0.2 * (dt / steps)
        # ---- 2. collect checkpoints that are ready for a decision
        ready, spec = [], {}
        for (b, _), o in zip(dec, outs):
            if b.wait is not None:
                spec[id(b)] = o
            else:
                self._apply(b, o, ready)
        for b, (txt, lp) in zip(pro, pouts):
            w, b.wait = b.wait, None
            b.probes += 1
            b.req.probes += 1
            b.req.probe_tokens += self.dec.probe_max_tokens
            ans = extract_answer(txt)[0]
            if w["purpose"] == "answer":   # we already decided to stop here: this is the answer
                pt = w["pt"]
                pt.answer = answer_key(ans, b.req.uid, b.sample_key, b.req.task)
                pt.probe = True
                self._end_answer(b, pt, True, ans)
            else:
                ready.append((b, w["c"], w["fin"], (ans, lp), spec.get(id(b))))
        if ready:
            self._checkpoints(ready)

    def _needs_probe(self, b: Branch) -> bool:
        return b.req.task == "math" and b.req.policy.probe_mode == "every"

    def _apply(self, b: Branch, o, ready: list) -> None:
        """Append decoded tokens; if the branch reached a checkpoint, queue it (or wait for its probe)."""
        b.step.gen_ids += o.token_ids
        b.chosen += o.chosen
        b.ranks += o.ranks
        b.topk += o.topk
        b.eos = b.eos or o.eos or not o.token_ids
        b.req.gen_tokens += len(o.token_ids)
        c = len(b.step.gen_ids)
        fin = b.eos or c >= self.dec.budget(b.req.dataset, b.req.task)
        if fin or c == self.dec.next_checkpoint(c - 1, b.req.task, b.req.dataset):
            if self._needs_probe(b):
                b.wait = {"c": c, "fin": fin, "purpose": "features"}
            else:
                ready.append((b, c, fin, None, None))

    def _spend(self, dt: float) -> None:
        self.clock.spend(dt)
        self.busy_seconds += dt

    def _checkpoints(self, items: list) -> None:
        """items: (branch, c, finished, probe (answer, logprob) or None, speculative chunk or None)."""
        bundle = self.bundle
        # ---- observer (exact statistics + hidden states) for controllers that need them
        evals = []
        for b, c, fin, _, _ in items:
            spec = b.req.policy.spec
            if spec.uses_controller:
                ctrl = bundle.controllers[spec.family]
                deadline_check = self.cfg.deadline_aware and b.req.task == "math"
                if fin or spec.has_stop_rule or ctrl.needs_history or deadline_check:
                    evals.append((b, c, ctrl))
        need_obs = [(b, c) for b, c, ctrl in evals if ctrl.needs_exact or ctrl.needs_hidden]
        obs = {}
        if need_obs:
            res, dt = self.backend.observe([b.step for b, _ in need_obs], [c for _, c in need_obs])
            self._spend(dt)
            obs = {id(b): r for (b, _), r in zip(need_obs, res)}
        # ---- features (always: the GRU needs every checkpoint)
        feats = {}
        for b, c, fin, probe, _ in items:
            pf = b.feat.add_probe(*probe) if probe is not None else None
            o = obs.get(id(b))
            hid = probe_logit_features(bundle.probe_layers, bundle.probes, o[2]) if (o is not None and bundle.probes) \
                else None
            feats[id(b)] = b.feat.checkpoint(c, fin, b.chosen, b.topk, b.ranks, pf,
                                             (o[0], o[1]) if o is not None else None, hid)
        # ---- controller predictions, batched per controller
        preds, by_ctrl = {}, {}
        for b, _, ctrl in evals:
            by_ctrl.setdefault(ctrl.family, []).append(b)
        for fam, bs in by_ctrl.items():
            for b, pr in zip(bs, bundle.controllers[fam].predict([b.feat.history for b in bs])):
                preds[id(b)] = pr
                if self.predictions is not None:
                    self.predictions[(b.req.uid, b.sample_key, b.feat.last_c)] = pr
        # ---- decisions
        for b, c, fin, probe, spec_out in items:
            req, pol = b.req, b.req.policy
            p, pf, rem = preds.get(id(b), (0.0, 0.0, 0.0))
            pt = Point(c, fin, "", p, pf, rem, feats[id(b)]["lp_mean"], probe=probe is not None)
            if probe is not None:
                pt.answer = answer_key(probe[0], req.uid, b.sample_key, req.task)
            if fin:
                self._end_answer(b, pt, False, probe[0] if probe else None)
                continue
            lam = self._lam(req)
            stop = pol.should_stop(pt, lam)
            if not stop and self.cfg.deadline_aware and self.cfg.deadline_stop and req.task == "math" \
                    and pol.probe_mode != "none":
                if self._time_for(rem) > self._left(req):   # would miss the deadline: answer now
                    stop = True
                    req.forced_stops += 1
            if stop:
                if spec_out is not None:
                    req.wasted_tokens += len(spec_out.token_ids)
                if probe is not None:
                    self._end_answer(b, pt, True, probe[0])
                else:                       # "on_stop" mode: one probe, next iteration, gives the answer
                    b.wait = {"c": c, "fin": False, "purpose": "answer", "pt": pt}
            elif spec_out is not None:      # keep the speculative continuation
                more: list = []
                self._apply(b, spec_out, more)
                if more:
                    self._checkpoints(more)

    def _end_answer(self, b: Branch, pt: Point, early: bool, probe_answer) -> None:
        req, pol = b.req, b.req.policy
        self.active.remove(b)
        if pt.finished:
            text = self.backend.text(b.step)
            if req.task == "math":
                ans = extract_answer(text)[0]
                pt.answer = answer_key(ans, req.uid, b.sample_key, req.task)
                payload = ans
            else:
                pt.answer = answer_key(None, req.uid, b.sample_key, req.task)
                payload = text
        else:
            payload = probe_answer
        cost = pol.branch_cost(pt, b.probes, early)
        label = self.backend.label(b.step, pt.c, pt.finished)
        pol.add(pt, cost, early, payload, label)
        pol.decisions.append(f"answer {len(pol.picks)}: {'stopped at' if early else 'finished at'} {pt.c} tokens, "
                             f"P(correct)={pt.p:.2f}")
        n = self.avg_answer_tokens.get(req.dataset)
        self.avg_answer_tokens[req.dataset] = pt.c if n is None else 0.9 * n + 0.1 * pt.c
        lam = self._lam(req)
        more = pol.wants_more(lam)
        if hasattr(self.backend, "samples") and req.answers_started >= len(self.backend.samples[req.uid]):
            more = False  # replay: no more recorded answers
        if more and self.cfg.deadline_aware:
            need = self._time_for(sum(pol.costs) / len(pol.costs))
            if need > self._left(req):
                more = False
                req.vetoed_draws += 1
        if more:
            self._start_answer(req)
        else:
            self._finish(req)


def run_until_idle(engine: Engine, max_iterations: int = 10_000_000) -> None:
    for _ in range(max_iterations):
        if not engine.busy():
            return
        engine.step()
    raise RuntimeError("engine did not become idle")


__all__ = ["Engine", "Request", "SchedulerConfig", "SimClock", "WallClock", "run_until_idle", "np"]
