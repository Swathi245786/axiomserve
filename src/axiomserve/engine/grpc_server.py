"""gRPC API for the live engine (proto/axiomserve.proto), next to the HTTP API.

Both front ends share ONE EngineThread (it owns the GPU) and the same request rules
(server.request_args), so an answer is identical whichever protocol asked for it.

    Solve(SolveRequest) -> SolveReply                     one problem
    SolveMany(stream SolveRequest) -> stream SolveReply   many problems concurrently; replies arrive in
                                                          completion order (match them with `tag`)
    Health(HealthRequest) -> HealthReply

The server runs on its own asyncio event loop in a background thread (grpc.aio), so it can run
beside uvicorn in the same process: `axiom serve --grpc-port 50051`.
"""

from __future__ import annotations

import asyncio
import threading

import grpc

from .rpc import axiomserve_pb2 as pb
from .rpc import axiomserve_pb2_grpc as pbg
from .server import BadRequest, health_dict, reply_dict, request_args

_CODES = {400: grpc.StatusCode.INVALID_ARGUMENT, 404: grpc.StatusCode.NOT_FOUND}


def _reply(req, tag: str) -> pb.SolveReply:
    d = reply_dict(req)
    r = pb.SolveReply(tag=tag, status=d["status"], answers_used=int(d["answers_used"]), tokens=float(d["tokens"]),
                      latency_s=float(d["latency_s"] or 0.0), on_time=bool(d["on_time"]),
                      decisions=list(d["decisions"]))
    if d["answer"] is not None:
        r.answer = str(d["answer"])
    if d["correct_if_known"] is not None:
        r.correct_if_known = bool(d["correct_if_known"])
    return r


class AxiomServicer(pbg.AxiomServeServicer):
    def __init__(self, et, encode=None):
        self.et, self.encode = et, encode

    def _args(self, m: pb.SolveRequest) -> dict:
        return request_args(self.et, self.encode, m.question or None, m.dataset or "gsm8k", m.uid or None,
                            m.deadline_s if m.HasField("deadline_s") else None)

    async def Solve(self, request, context):
        try:
            args = self._args(request)
        except BadRequest as e:
            await context.abort(_CODES.get(e.code, grpc.StatusCode.INVALID_ARGUMENT), e.msg)
        return _reply(await self.et.submit(**args), request.tag)

    async def SolveMany(self, request_iterator, context):
        pending: set[asyncio.Task] = set()

        async def one(m):
            return _reply(await self.et.submit(**self._args(m)), m.tag)

        async for m in request_iterator:          # submit as they arrive: all run in the engine together
            try:
                self._args(m)                      # validate before queueing
            except BadRequest as e:
                await context.abort(_CODES.get(e.code, grpc.StatusCode.INVALID_ARGUMENT), f"{m.tag}: {e.msg}")
            pending.add(asyncio.ensure_future(one(m)))
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                yield t.result()

    async def Health(self, request, context):
        h = health_dict(self.et)
        return pb.HealthReply(ok=h["ok"], backend=h["backend"], policies=h["policies"], max_batch=h["max_batch"])


class GrpcServerThread:
    """grpc.aio server on its own event loop in a daemon thread."""

    def __init__(self, et, port: int = 50051, host: str = "127.0.0.1", encode=None):
        self.et, self.encode, self.address = et, encode, f"{host}:{port}"
        self.port = None
        self._ready = threading.Event()
        self._loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name="axiom-grpc")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self):
        self.server = grpc.aio.server()
        pbg.add_AxiomServeServicer_to_server(AxiomServicer(self.et, self.encode), self.server)
        self.port = self.server.add_insecure_port(self.address)
        await self.server.start()
        self._ready.set()
        await self.server.wait_for_termination()

    def start(self, timeout: float = 10.0):
        self.thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError("gRPC server did not start")
        return self

    def stop(self):
        # the loop ends as soon as the server terminates, so wait for the thread, not the coroutine
        if self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.server.stop(grace=1.0), self._loop)
        self.thread.join(timeout=10)


def client(target: str = "127.0.0.1:50051"):
    """Blocking client stub: client().Solve(pb.SolveRequest(question=..., dataset='gsm8k', deadline_s=30))."""
    return pbg.AxiomServeStub(grpc.insecure_channel(target))


__all__ = ["AxiomServicer", "GrpcServerThread", "client", "pb"]
