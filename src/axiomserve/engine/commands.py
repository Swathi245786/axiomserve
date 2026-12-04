"""Phase 6 command-line commands: serve-parity, serve-bench, serve."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .backends import ReplayBackend, Timing, fit_timing
from .bundle import load_bundle
from .core import SchedulerConfig


def _reenc(args) -> list[Path] | None:
    if getattr(args, "reencode", None):
        return [Path(d) for d in args.reencode]
    found = [Path(r) / "reencode" for r in args.run if (Path(r) / "reencode").exists()]
    return found or None


def _need_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        print("PyTorch is not installed. Run:  uv sync --extra ml")
        return False


def _sched(args) -> SchedulerConfig:
    kv = getattr(args, "kv_tokens", None)
    cfg = SchedulerConfig(max_batch=args.max_batch, elasticity=args.elasticity,
                          kv_tokens=float(kv) if kv else float("inf"))
    f = getattr(args, "scheduler", None)
    if f:
        knobs = json.loads(Path(f).read_text())
        knobs = knobs.get("axiom", knobs)             # scheduler.json / tuned_slo*.json keep knobs per mode
        knobs = knobs.get("best", knobs)
        for k, v in knobs.items():
            if not hasattr(cfg, k):
                raise SystemExit(f"{f}: unknown scheduler knob {k!r}")
            setattr(cfg, k, float(v) if isinstance(getattr(cfg, k), float) else v)
    return cfg


def eval_problems_from_traces(run_dirs, policy_dir: Path, max_per_dataset: int, seed: int,
                              part: str = "eval") -> list[dict]:
    """Eval-part (or calib-part) problems, never train or test, with their recorded answer statistics."""
    from ..controller.pipeline import load_or_build

    es, _ = load_or_build([Path(r) for r in run_dirs], policy_dir, log=lambda *_: None)
    ev = es.subset(es.part == part)
    rng = np.random.default_rng(seed)
    out = []
    for ds in sorted(set(ev.dataset)):
        m = ev.dataset == ds
        uids = sorted(set(ev.uid[m]))
        uids = list(rng.choice(uids, size=min(max_per_dataset, len(uids)), replace=False))
        sub = ev.subset(m & np.isin(ev.uid, uids) & ev.finished)
        for u in uids:
            k = sub.uid == u
            out.append({"uid": str(u), "dataset": ds, "task": "code" if sub.X[k, 3].max() > 0.5 else "math",
                        "n_samples": int(k.sum()), "mean_tokens": float(sub.n[k].mean())})
    return out


# ------------------------------------------------------------------------------ serve-parity

def cmd_serve_parity(args) -> int:
    if not _need_torch():
        return 1
    from .parity import run_parity

    bundle = load_bundle(Path(args.policy))
    print("policies:", {d: p.describe() for d, p in bundle.policies.items()})
    rep = run_parity([Path(r) for r in args.run], _reenc(args), bundle, Path(args.policy),
                     max_problems=args.problems, rotations=args.rotations, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "serve_parity.json").write_text(json.dumps(rep, indent=2))
    print(f"\n{'dataset':10s} {'policy':44s} {'cases':>6s} {'same answer':>12s} {'same cost':>10s} "
          f"{'acc off/live':>14s} {'tokens off/live':>18s}")
    for ds, d in rep["datasets"].items():
        print(f"{ds:10s} {d['policy']:44s} {d['cases']:6d} {d['same_correct']:12d} {d['same_cost']:10d} "
              f"{d['offline_acc']:6.3f}/{d['live_acc']:<6.3f} {d['offline_tokens']:8.1f}/{d['live_tokens']:<8.1f}")
    co = rep["controller_outputs"]
    print(f"controller outputs compared at {co['compared']} checkpoints, max difference {co['max_abs_diff']:.2e}")
    print("acceptance:", rep["acceptance"])
    print(f"saved {out / 'serve_parity.json'}")
    return 0 if all(v == "PASS" for v in rep["acceptance"].values()) else 1


# ------------------------------------------------------------------------------ serve-bench

def _live_problems(args, backend, part: str = "eval") -> list[dict]:
    from ..controller.dataset import _part_for
    from ..data.store import load_split

    rng = np.random.default_rng(args.seed)
    out = []
    for ds in args.datasets.split(","):
        ps = [p for p in load_split(Path(args.data), ds, "val") if _part_for(p.uid, "val", True) == part]
        for i in rng.choice(len(ps), size=min(args.problems, len(ps)), replace=False):
            p = ps[int(i)]
            out.append({"uid": p.uid, "dataset": ds, "task": p.task, "prompt_ids": backend.encode_chat(p.prompt),
                        "reference": p, "mean_tokens": 300.0 if p.task == "math" else 200.0})
    return out


def _verifier(timeout: float):
    from ..verify import Verifier

    v = Verifier("subprocess", timeout_s=timeout)

    def check(req) -> bool:
        p = req.reference
        if p.task == "math":
            from ..verify import is_equiv
            return bool(is_equiv(req.answer, p.reference_answer)) if req.answer else False
        return bool(v.verify(p, req.answer).correct)
    return check


def cmd_serve_bench(args) -> int:
    if not _need_torch():
        return 1
    from . import loadgen

    bundle = load_bundle(Path(args.policy))
    sched = _sched(args)
    slo = {"math": args.slo_math, "code": args.slo_code}
    loads = [float(x) for x in args.loads.split(",")]
    modes = tuple(args.modes.split(","))
    out = Path(args.out)
    print("policies:", {d: p.describe() for d, p in bundle.policies.items()})
    sched_file = Path(args.policy) / "scheduler.json"
    if args.backend == "replay":
        problems = eval_problems_from_traces(args.run, Path(args.policy), args.problems, args.seed)
        calib = eval_problems_from_traces(args.run, Path(args.policy), args.problems, args.seed, part="calib")
        backend = ReplayBackend([Path(r) for r in args.run], {p["uid"] for p in problems + calib}, _reenc(args),
                                Timing.load(Path(args.timing) if args.timing else None))
        print(f"cost model: {backend.timing}")
        cap = args.capacity or loadgen.measure_capacity(backend, bundle, calib, sched, True, args.seed)
        print(f"fixed@1 capacity (calib problems, saturated batch of {sched.max_batch}): {cap:.3f} requests/s")
        tuned = None
        if not args.no_tune:
            print(f"[tuning] scheduler knobs on {len(calib)} CALIB problems (eval problems are not used)")
            tuned = loadgen.tune_scheduler(backend, bundle, calib, cap, slo, sched, seed=args.seed + 1)
            sched_file.write_text(json.dumps({m: t["best"] for m, t in tuned.items()}, indent=2))
            print(f"  saved {sched_file} (the GPU benchmark uses it too)")
        print(f"[bench] {len(problems)} EVAL problems")
        rep = loadgen.bench(backend, bundle, problems, loads, args.duration, slo, sched, simulated=True,
                            modes=modes, seed=args.seed, capacity=cap, tuned=tuned)
    else:
        from .backends import VLLMBackend

        need_obs = any(c.needs_hidden or c.needs_exact for c in bundle.controllers.values())
        from .backends import Decoding

        dec = Decoding.from_runs(args.run)
        print(f"token budgets {dec.per_dataset or dec.max_tokens}, checkpoints {dec.per_dataset_checkpoints}")
        backend = VLLMBackend(args.model, observer_layers=bundle.probe_layers if need_obs else None, decoding=dec)
        problems = _live_problems(args, backend)
        print(f"{len(problems)} eval problems; warming up ...")
        loadgen.run_one(backend, bundle, "fixed1", loadgen.make_workload(problems, 100.0, 0.05, slo, seed=99),
                        sched, simulated=False)
        backend.calls.clear()
        cap = args.capacity
        cap_file = out / "runs" / "capacity.json"
        if cap is None and not cap_file.exists():   # measured on CALIB problems, like the replay benchmark
            calib = _live_problems(args, backend, part="calib")
            cap = loadgen.measure_capacity(backend, bundle, calib, sched, False, args.seed)
            print(f"fixed@1 capacity (calib problems, saturated batch of {sched.max_batch}): {cap:.3f} requests/s")
        tuned = None
        if sched_file.exists():
            tuned = {m: {"best": b} for m, b in json.loads(sched_file.read_text()).items()}
            print(f"scheduler knobs from {sched_file}: {json.loads(sched_file.read_text())}")
        rep = loadgen.bench(backend, bundle, problems, loads, args.duration, slo, sched, simulated=False,
                            modes=modes, seed=args.seed, verify=_verifier(10.0), capacity=cap,
                            resume_dir=out, tuned=tuned)
        t = fit_timing(backend.calls)
        out.mkdir(parents=True, exist_ok=True)
        (out / "timing.json").write_text(json.dumps(t, indent=2))
        rep["measured_timing"] = t
        print(f"measured cost model -> {out / 'timing.json'}: {t}")
    rep["backend"] = args.backend
    rep["policies"] = {d: p.describe() for d, p in bundle.policies.items()}
    loadgen.save(rep, out)
    print("\n" + loadgen.markdown(rep))
    print(f"\nsaved {out / 'serve_bench.json'} and {out / 'serve_bench.md'}")
    return 0


# ------------------------------------------------------------------------------ serve

def cmd_serve(args) -> int:
    if not _need_torch():
        return 1
    import uvicorn

    from .server import EngineThread, build_app

    bundle = load_bundle(Path(args.policy))
    encode, problems = None, {}
    if args.backend == "replay":
        if args.problems_file:
            plist = json.loads(Path(args.problems_file).read_text())
        else:
            plist = eval_problems_from_traces(args.run, Path(args.policy), args.problems, args.seed)
        problems = {p["uid"]: p for p in plist}
        backend = ReplayBackend([Path(r) for r in args.run], set(problems), _reenc(args), realtime=True,
                                timing=Timing.load(Path(args.timing) if args.timing else None))
        print("example uids:", list(problems)[:5])
    else:
        from .backends import VLLMBackend

        need_obs = any(c.needs_hidden or c.needs_exact for c in bundle.controllers.values())
        from .backends import Decoding

        backend = VLLMBackend(args.model, observer_layers=bundle.probe_layers if need_obs else None,
                              decoding=Decoding.from_runs(args.run))
        encode = backend.encode_chat
    et = EngineThread(backend, bundle, _sched(args), problems).start()
    gs = None
    if args.grpc_port >= 0:
        try:
            from .grpc_server import GrpcServerThread
        except ImportError:
            print("gRPC disabled: install it with `uv sync --extra serve` (grpcio, protobuf)")
        else:
            gs = GrpcServerThread(et, args.grpc_port, args.host, encode).start()
            print(f"gRPC API on {args.host}:{gs.port}   (proto/axiomserve.proto)")
    print(f"HTTP API on http://{args.host}:{args.port}   (/v1/solve, /health, /metrics)")
    # On SIGTERM (Kubernetes scale-down) uvicorn stops accepting connections and lets in-flight requests
    # finish for up to --drain-seconds before exiting, so a removed replica does not drop answers.
    uvicorn.run(build_app(et, encode), host=args.host, port=args.port, log_level="warning",
                timeout_graceful_shutdown=args.drain_seconds)
    if gs is not None:
        gs.stop()
    et.stop()
    return 0


def cmd_export_demo(args) -> int:
    """Phase 8: copy the policy + recorded answers of a few EVAL problems into one small folder."""
    if not _need_torch():
        return 1
    from .deploy import export_demo

    problems = eval_problems_from_traces(args.run, Path(args.policy), args.problems, args.seed)
    print(f"exporting {len(problems)} eval problems from {', '.join(args.run)}")
    s = export_demo(Path(args.policy), [Path(r) for r in args.run], problems, Path(args.out), Path(args.timing))
    print(f"saved {args.out}: {s['megabytes']} MB ({s['policy_files']} policy files, {s['problems']} problems)")
    print(f"serve it with:  axiom serve --policy {args.out}/policy --run "
          + " ".join(f"{args.out}/runs/{r}" for r in s["runs"]) + f" --problems-file {args.out}/problems.json"
          + (f" --timing {args.out}/timing.json" if s.get("timing") else ""))
    return 0


def cmd_loadtest(args) -> int:
    from .deploy import loadtest, loadtest_table

    rates = [float(x) for x in args.rps.split(",")]
    rep = loadtest(args.url, rates, args.step_seconds, args.deadline, args.dataset, args.seed,
                   fresh_connections=args.fresh_connections)
    print()
    print(loadtest_table(rep))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2))
        print(f"saved {args.out}")
    return 0


def cmd_ask(args) -> int:
    """Tiny gRPC client: send one question (or recorded uid) and print the reply."""
    from google.protobuf.json_format import MessageToDict

    from .grpc_server import client, pb

    stub = client(args.target)
    if args.health:
        print(MessageToDict(stub.Health(pb.HealthRequest()), preserving_proto_field_name=True))
        return 0
    req = pb.SolveRequest(question=args.question or "", uid=args.uid or "", dataset=args.dataset, tag="cli")
    if args.deadline is not None:
        req.deadline_s = args.deadline
    rep = stub.Solve(req, timeout=args.timeout)
    print(json.dumps(MessageToDict(rep, preserving_proto_field_name=True), indent=2))
    return 0


def cmd_eval_test(args) -> int:
    """Phase 7: every method on the TEST split, offline (no deadlines), with bootstrap CIs."""
    if not _need_torch():
        return 1
    from .phase7 import eval_test

    bundle = load_bundle(Path(args.policy))
    print("deployed policy:", {d: p.describe() for d, p in bundle.policies.items()})
    rep = eval_test([Path(r) for r in args.run], _reenc(args), bundle, Path(args.policy), Path(args.out),
                    rotations=args.rotations, sweep_rotations=args.sweep_rotations, n_boot=args.n_boot,
                    seed=args.seed, only=set(args.only.split(",")) if args.only else None, plots=not args.no_plots)
    print("\n" + (Path(args.out) / "eval_test.md").read_text())
    print(f"saved {Path(args.out) / 'eval_test.json'}" + (f" and {len(rep.get('plots', []))} plots" if rep.get("plots")
                                                          else ""))
    return 0


def cmd_serve_study(args) -> int:
    """Phase 7: goodput under deadlines on the TEST split, many seeds, longer deadlines, KV-limited."""
    if not _need_torch():
        return 1
    from . import loadgen
    from .phase7 import held_out_problems, serve_study

    bundle = load_bundle(Path(args.policy))
    sched_file = Path(args.policy) / "scheduler.json"
    tuned = {m: {"best": b} for m, b in json.loads(sched_file.read_text()).items()} if sched_file.exists() else None
    print("scheduler knobs (tuned on CALIB problems in Phase 6):", {m: t["best"] for m, t in (tuned or {}).items()})
    tf = Path(args.timing) if args.timing else None
    timing = Timing.load(tf)
    backend = ReplayBackend([Path(r) for r in args.run], None, _reenc(args), timing)
    print(f"cost model: {timing}" + ("   (measured)" if tf and tf.exists() else
                                     "   (DEFAULT GUESS - copy timing.json from the GPU run to --timing)"))
    problems = held_out_problems(backend)
    sched = _sched(args)
    serve = [{**p, "dataset": p["serve_as"]} for p in problems]
    cap = args.capacity or loadgen.measure_capacity(backend, bundle, serve, sched, True, args.seed)
    print(f"fixed@1 capacity on these problems: {cap:.3f} requests/s")
    rep = serve_study(backend, bundle, problems, cap, {"math": args.slo_math, "code": args.slo_code}, sched, tuned,
                      Path(args.out), seeds=tuple(range(args.seeds)),
                      loads=tuple(float(x) for x in args.loads.split(",")),
                      slo_scales=tuple(float(x) for x in args.slo_scales.split(",")),
                      modes=tuple(args.modes.split(",")), duration=args.duration,
                      kv_tokens=args.study_kv_tokens or None)
    print("\n" + (Path(args.out) / "serve_study.md").read_text())
    print(f"saved {Path(args.out) / 'serve_study.json'}")
    return 0 if rep["summary"] else 1


def cmd_serve_retune(args) -> int:
    """Phase 7: re-tune the scheduler for each deadline on CALIB (train) problems, measure on TEST."""
    if not _need_torch():
        return 1
    from . import loadgen
    from .phase7 import held_out_problems, retune_study

    bundle = load_bundle(Path(args.policy))
    tf = Path(args.timing) if args.timing else None
    timing = Timing.load(tf)
    print(f"cost model: {timing}" + ("   (measured)" if tf and tf.exists() else "   (DEFAULT GUESS)"))
    sched = _sched(args)
    calib = eval_problems_from_traces(args.train_run, Path(args.policy), args.problems, args.seed, part="calib")
    cb = ReplayBackend([Path(r) for r in args.train_run], {p["uid"] for p in calib},
                       [Path(r) / "reencode" for r in args.train_run if (Path(r) / "reencode").exists()] or None,
                       timing)
    ccap = loadgen.measure_capacity(cb, bundle, calib, sched, True, args.seed)
    print(f"calib: {len(calib)} problems, fixed@1 capacity {ccap:.3f} requests/s")
    tb = ReplayBackend([Path(r) for r in args.run], None, _reenc(args), timing)
    test = held_out_problems(tb)
    tcap = args.capacity or loadgen.measure_capacity(tb, bundle, [{**p, "dataset": p["serve_as"]} for p in test],
                                                     sched, True, args.seed)
    print(f"test: {len(test)} problems, fixed@1 capacity {tcap:.3f} requests/s")
    retune_study(cb, calib, ccap, tb, bundle, test, tcap, {"math": args.slo_math, "code": args.slo_code}, sched,
                 Path(args.out), slo_scales=tuple(float(x) for x in args.slo_scales.split(",")),
                 seeds=tuple(range(args.seeds)), loads=tuple(float(x) for x in args.loads.split(",")),
                 duration=args.duration)
    print("\n" + (Path(args.out) / "retune.md").read_text())
    return 0


def cmd_gen_grpc(args) -> int:
    """Rebuild the Python stubs from proto/axiomserve.proto (needs grpcio-tools)."""
    from grpc_tools import protoc

    out = Path(__file__).parent / "rpc"
    rc = protoc.main(["protoc", "-Iproto", f"--python_out={out}", f"--grpc_python_out={out}", f"--pyi_out={out}",
                      "proto/axiomserve.proto"])
    if rc == 0:
        g = out / "axiomserve_pb2_grpc.py"
        g.write_text(g.read_text().replace("import axiomserve_pb2 as", "from . import axiomserve_pb2 as"))
        print(f"stubs written to {out}")
    return rc


def add_parsers(sub) -> None:
    def common(p, bench=False):
        p.add_argument("--policy", default="models/policy_v1b", help="Phase 5 output folder")
        p.add_argument("--run", nargs="+", default=["runs/main", "runs/code"], help="trace runs (replay backend)")
        p.add_argument("--reencode", nargs="+", default=None, help="default: <run>/reencode of every run")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-batch", type=int, default=32)
        p.add_argument("--elasticity", type=float, default=1.0, help="price multiplier = 10^(e * queued/max_batch)")
        p.add_argument("--kv-tokens", type=int, default=None,
                       help="KV-cache capacity in tokens (vLLM prints it: 'GPU KV cache size'); "
                            "enables preemption under KV pressure. Default: unlimited")

    p = sub.add_parser("serve-parity", help="Phase 6: prove live engine decisions == offline replay decisions")
    common(p)
    p.add_argument("--problems", type=int, default=300, help="eval problems per dataset")
    p.add_argument("--rotations", type=int, default=4)
    p.add_argument("--out", default="reports/phase6")
    p.set_defaults(fn=cmd_serve_parity)

    p = sub.add_parser("serve-bench", help="Phase 6: goodput under load (replay on CPU, or vLLM on a GPU)")
    common(p, bench=True)
    p.add_argument("--backend", choices=["replay", "vllm"], default="replay")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--datasets", default="gsm8k,math,leetcode", help="vllm backend: datasets to sample")
    p.add_argument("--problems", type=int, default=300, help="eval problems per dataset")
    p.add_argument("--loads", default="0.5,0.75,1,1.25,1.5,2", help="arrival rates as multiples of fixed@1 capacity")
    p.add_argument("--capacity", type=float, default=None, help="requests/s of fixed@1 (default: measured)")
    p.add_argument("--duration", type=float, default=1800.0, help="seconds of arrivals per run")
    p.add_argument("--slo-math", type=float, default=60.0, help="deadline (s) for math requests")
    p.add_argument("--slo-code", type=float, default=40.0, help="deadline (s) for code requests")
    p.add_argument("--modes", default="fixed1,fixed1-edf,bestk,axiom-static,axiom")
    p.add_argument("--timing", default=None, help="replay: timing.json measured by a vllm run")
    p.add_argument("--no-tune", action="store_true", help="replay: skip tuning the scheduler on calib problems")
    p.add_argument("--out", default="reports/phase6")
    p.set_defaults(fn=cmd_serve_bench)

    p = sub.add_parser("serve", help="Phase 6: run the HTTP API")
    common(p)
    p.add_argument("--backend", choices=["replay", "vllm"], default="replay")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--problems", type=int, default=50, help="replay: eval problems per dataset to expose")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--grpc-port", type=int, default=50051, help="gRPC API port (-1: no gRPC)")
    p.add_argument("--problems-file", default=None, help="replay: problems.json from `axiom export-demo`")
    p.add_argument("--drain-seconds", type=float, default=90.0,
                   help="on shutdown, wait this long for in-flight requests (keep below the pod's grace period)")
    p.add_argument("--scheduler", default=None, help="JSON of scheduler knobs (e.g. models/.../scheduler.json)")
    p.add_argument("--timing", default=None, help="replay: timing.json cost model (default: built-in)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("export-demo", help="Phase 8: small self-contained serving bundle for Docker/Kubernetes")
    common(p)
    p.add_argument("--problems", type=int, default=50, help="eval problems per dataset")
    p.add_argument("--out", default="deploy/bundle")
    p.add_argument("--timing", default="reports/phase6_gpu/timing.json", help="measured cost model to include")
    p.set_defaults(fn=cmd_export_demo)

    p = sub.add_parser("loadtest", help="Phase 8: Poisson HTTP traffic against a running server")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--rps", default="1", help="requests/s; a comma list runs one step per rate, e.g. 0.5,2,6")
    p.add_argument("--step-seconds", type=float, default=60.0)
    p.add_argument("--deadline", type=float, default=None, help="seconds per request (default: none)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fresh-connections", action="store_true",
                   help="new TCP connection per request (spreads load over pods behind a Kubernetes Service)")
    p.add_argument("--out", default=None, help="optional JSON report path")
    p.set_defaults(fn=cmd_loadtest)

    p = sub.add_parser("ask", help="Phase 6: gRPC client - ask the running server one question")
    p.add_argument("--target", default="127.0.0.1:50051")
    p.add_argument("--question", default=None)
    p.add_argument("--uid", default=None, help="recorded problem id (replay backend)")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--deadline", type=float, default=None, help="seconds")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--health", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("eval-test", help="Phase 7: every method + ablations on the TEST split, with CIs")
    common(p)
    p.set_defaults(run=["runs/test_main", "runs/test_code"])
    p.add_argument("--rotations", type=int, default=4, help="answer orders per problem (references, ablations)")
    p.add_argument("--sweep-rotations", type=int, default=2, help="answer orders for curve sweeps")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--only", default=None, help="comma list of groups/arms: reference,axiom,ablation,features")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--out", default="reports/phase7")
    p.set_defaults(fn=cmd_eval_test)

    p = sub.add_parser("serve-study", help="Phase 7: goodput on the TEST split - seeds, longer deadlines, KV limit")
    common(p)
    p.set_defaults(run=["runs/test_main", "runs/test_code"])
    p.add_argument("--timing", default="reports/phase6_gpu/timing.json", help="measured T4 cost model")
    p.add_argument("--capacity", type=float, default=None)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--loads", default="0.75,1.5")
    p.add_argument("--slo-scales", default="1,2,4", help="deadline multipliers (x the base SLOs)")
    p.add_argument("--slo-math", type=float, default=60.0)
    p.add_argument("--slo-code", type=float, default=40.0)
    p.add_argument("--modes", default="fixed1,fixed1-edf,axiom-static,axiom")
    p.add_argument("--duration", type=float, default=600.0)
    p.add_argument("--study-kv-tokens", type=int, default=8192,
                   help="KV-limited stress study (0 = skip): fixed1-edf vs axiom vs axiom-lifo")
    p.add_argument("--out", default="reports/phase7/serving")
    p.set_defaults(fn=cmd_serve_study)

    p = sub.add_parser("serve-retune", help="Phase 7: re-tune the scheduler per deadline on calib, measure on test")
    common(p)
    p.set_defaults(run=["runs/test_main", "runs/test_code"])
    p.add_argument("--train-run", nargs="+", default=["runs/main", "runs/code"], help="runs with the CALIB problems")
    p.add_argument("--problems", type=int, default=300, help="calib problems per dataset")
    p.add_argument("--timing", default="reports/phase6_gpu/timing.json")
    p.add_argument("--capacity", type=float, default=None)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--loads", default="0.75,1.5")
    p.add_argument("--slo-scales", default="1,2,4")
    p.add_argument("--slo-math", type=float, default=60.0)
    p.add_argument("--slo-code", type=float, default=40.0)
    p.add_argument("--duration", type=float, default=600.0)
    p.add_argument("--out", default="reports/phase7/retuned")
    p.set_defaults(fn=cmd_serve_retune)

    p = sub.add_parser("gen-grpc", help="rebuild gRPC stubs from proto/axiomserve.proto")
    p.set_defaults(fn=cmd_gen_grpc)
