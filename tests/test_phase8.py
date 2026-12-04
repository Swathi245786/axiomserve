"""Phase 8 tests: the self-contained serving bundle, scheduler knob files, and the HTTP load generator."""

import json
import socket
import threading
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")

from axiomserve import cli  # noqa: E402
from axiomserve.engine.backends import ReplayBackend  # noqa: E402
from axiomserve.engine.bundle import load_bundle  # noqa: E402
from axiomserve.engine.core import SchedulerConfig  # noqa: E402
from axiomserve.engine.server import EngineThread  # noqa: E402
from tests.test_phase6 import trained  # noqa: E402, F401  (module fixture)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def bundle_dir(trained, tmp_path_factory):  # noqa: F811
    out = tmp_path_factory.mktemp("p8") / "bundle"
    rc = cli.main(["export-demo", "--policy", str(trained["pol"]), "--run", *map(str, trained["runs"]),
                   "--problems", "4", "--out", str(out)])
    assert rc == 0
    return out


def test_export_demo_is_self_contained(trained, bundle_dir):  # noqa: F811
    info = json.loads((bundle_dir / "bundle.json").read_text())
    probs = json.loads((bundle_dir / "problems.json").read_text())
    assert info["problems"] == len(probs) > 0
    assert not list((bundle_dir / "policy").glob("examples_*"))           # big feature caches are left out
    load_bundle(bundle_dir / "policy")                                     # the policy loads on its own
    runs = sorted((bundle_dir / "runs").iterdir())
    small = ReplayBackend(runs, None, [r / "reencode" for r in runs], log=lambda *_: None)
    full = ReplayBackend(trained["runs"], {p["uid"] for p in probs}, trained["reenc"], log=lambda *_: None)
    assert set(small.samples) == {p["uid"] for p in probs} == set(full.samples)
    assert small.rows.keys() == full.rows.keys() and small.obs.keys() == full.obs.keys()
    k = next(iter(full.obs))
    assert (small.obs[k]["ent"] == full.obs[k]["ent"]).all()
    assert all((small.obs[k]["hidden"][c] == h).all() for c, h in full.obs[k]["hidden"].items())


def test_scheduler_file(tmp_path):
    from argparse import Namespace

    from axiomserve.engine.commands import _sched

    f = tmp_path / "s.json"
    f.write_text(json.dumps({"axiom": {"best": {"price_mult": 3.0, "switch_pressure": 0.25}}}))
    cfg = _sched(Namespace(max_batch=8, elasticity=1.0, kv_tokens=None, scheduler=str(f)))
    assert (cfg.price_mult, cfg.switch_pressure, cfg.max_batch) == (3.0, 0.25, 8)
    f.write_text(json.dumps({"nope": 1}))
    with pytest.raises(SystemExit):
        _sched(Namespace(max_batch=8, elasticity=1.0, kv_tokens=None, scheduler=str(f)))


def test_loadtest_against_live_server(bundle_dir):
    import uvicorn

    from axiomserve.engine.deploy import loadtest, loadtest_table
    from axiomserve.engine.server import build_app

    runs = sorted((bundle_dir / "runs").iterdir())
    probs = {p["uid"]: p for p in json.loads((bundle_dir / "problems.json").read_text())}
    be = ReplayBackend(runs, set(probs), [r / "reencode" for r in runs], log=lambda *_: None)
    et = EngineThread(be, load_bundle(bundle_dir / "policy"), SchedulerConfig(max_batch=4), probs).start()
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(build_app(et), host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        rep = loadtest(f"http://127.0.0.1:{port}", [20.0, 40.0], 0.3, deadline=1e4, fresh_connections=True,
                       log=lambda *_: None)
        sent = sum(r["sent"] for r in rep["by_rate"].values())
        assert sent > 0 and sum(r["answered"] for r in rep["by_rate"].values()) == sent
        assert sum(r["errors"] for r in rep["by_rate"].values()) == 0
        assert "| 20.0 |" in loadtest_table(rep)
        assert et.totals["requests"] == sent
    finally:
        server.should_exit = True
        th.join(timeout=5)
        et.stop()


def test_container_entrypoint_serves_bundle(bundle_dir):
    """The exact command line the Docker image runs (deploy/docker/entrypoint.sh) serves the bundle."""
    import os
    import subprocess
    import sys
    import urllib.request
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    port = 8000
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            pytest.skip("port 8000 is busy")
    env = {**os.environ, "AXIOM_BUNDLE": str(bundle_dir), "AXIOM_MAX_BATCH": "4",
           "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "AXIOM_EXTRA_ARGS": "--grpc-port -1"}
    proc = subprocess.Popen(["sh", str(root / "deploy/docker/entrypoint.sh")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=1).status == 200:
                    break
            except OSError:
                time.sleep(0.1)
        else:
            proc.kill()
            pytest.fail(proc.stdout.read())
        ex = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/examples").read())["examples"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/solve", method="POST",
                                     data=json.dumps({**ex[0], "deadline_s": 1e4}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req, timeout=60).read())["status"] == "done"
        m = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
        assert "axiom_on_time_correct_total" in m and "axiom_max_batch 4" in m
    finally:
        proc.terminate()
        proc.wait(timeout=10)
