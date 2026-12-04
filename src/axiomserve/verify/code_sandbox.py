"""Run untrusted Python code safely and report what happened.

Two backends:

* `SubprocessSandbox` - fast (~30 ms per run). Runs code in a separate Python
  process with a timeout, a fresh temporary folder, no inherited environment
  variables and OS resource limits (CPU time, file size, open files). It does
  NOT block network access, so use it for trusted code (e.g. the datasets' own
  gold solutions) and for development.

* `DockerSandbox` - strong isolation (~0.5-1 s per run). Runs code inside a
  throwaway container with no network, a read-only filesystem, a memory cap,
  a process-count cap, no Linux capabilities and a non-root user. Use this for
  code written by the LLM.

Both return a `SandboxResult` with a status:
  "passed" | "failed" | "timeout" | "syntax_error"
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass

MAX_OUTPUT = 4000  # characters of stdout/stderr we keep


@dataclass
class SandboxResult:
    status: str        # "passed" | "failed" | "timeout" | "syntax_error"
    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def _classify(returncode: int, stderr: str) -> str:
    if returncode == 0:
        return "passed"
    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return "syntax_error"
    return "failed"


# A tiny launcher that runs INSIDE the child process: it lowers the OS resource
# limits and then runs the program. (We avoid `preexec_fn`, which is unsafe when
# the parent uses threads, and we run several sandboxes in parallel threads.)
# Hard limits can only be lowered, never raised again, so the program cannot undo them.
_LAUNCHER = """
import resource, runpy, sys
def limit(kind, value):
    try:
        resource.setrlimit(kind, (value, value))
    except (ValueError, OSError):
        pass  # some limits are not supported on macOS; best effort
cpu, mem_mb, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
limit(resource.RLIMIT_CPU, cpu)
limit(resource.RLIMIT_FSIZE, 10 * 1024 * 1024)
limit(resource.RLIMIT_NOFILE, 64)
if sys.platform.startswith("linux"):
    limit(resource.RLIMIT_AS, mem_mb * 1024 * 1024)
sys.argv = [path]
runpy.run_path(path, run_name="__main__")
"""


class SubprocessSandbox:
    name = "subprocess"

    def __init__(self, timeout_s: float = 10.0, memory_mb: int = 1024):
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb

    def run(self, program: str) -> SandboxResult:
        tmp = tempfile.mkdtemp(prefix="axiom_sbx_")
        path = os.path.join(tmp, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        launcher = os.path.join(tmp, "_launcher.py")
        with open(launcher, "w", encoding="utf-8") as f:
            f.write(_LAUNCHER)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONHASHSEED": "0"}
        cpu = int(self.timeout_s) + 1
        start = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", launcher, str(cpu), str(self.memory_mb), path],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,  # own process group, so we can kill children too
        )
        try:
            out, err = proc.communicate(timeout=self.timeout_s)
            status = _classify(proc.returncode, err.decode("utf-8", "replace"))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
            status, rc = "timeout", None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        dur = time.perf_counter() - start
        return SandboxResult(status, rc, out.decode("utf-8", "replace")[-MAX_OUTPUT:],
                             err.decode("utf-8", "replace")[-MAX_OUTPUT:], dur)


DOCKER_RETRIES = 6          # ~1.5 minutes of waiting in total
DOCKER_RETRY_WAIT_S = 3.0
_DOCKER_DOWN_MARKERS = ("failed to connect to the docker api", "cannot connect to the docker daemon",
                        "is the docker daemon running", "error during connect")


class DockerUnavailable(RuntimeError):
    """Docker itself is unreachable - an infrastructure failure, never a verdict on the program."""


def _docker_unavailable(res: SandboxResult) -> bool:
    # exit code 125 = `docker run` itself failed before the program started
    if res.returncode not in (125, 1):
        return False
    err = (res.stderr or "").lower()
    return any(m in err for m in _DOCKER_DOWN_MARKERS)


SANDBOX_IMAGE = "axiomserve-sandbox:py311-v1"
SANDBOX_DOCKERFILE = """FROM python:3.11-slim
RUN pip install --no-cache-dir sortedcontainers==2.4.0
"""


class DockerSandbox:
    name = "docker"

    def __init__(self, image: str = SANDBOX_IMAGE, timeout_s: float = 10.0,
                 memory_mb: int = 1024, cpus: float = 1.0):
        self.image = image
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.cpus = cpus

    @staticmethod
    def available() -> bool:
        if shutil.which("docker") is None:
            return False
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, timeout=15)
            return r.returncode == 0
        except Exception:
            return False

    def prepare(self) -> None:
        """Build (or download) the image once up front. Our own image = python:3.11-slim plus
        `sortedcontainers`, which LeetCode problems import (LeetCode's own judge provides it).
        Building needs the network; running programs never has it."""
        have = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True)
        if have.returncode == 0:
            return
        if self.image == SANDBOX_IMAGE:
            print(f"building sandbox image {SANDBOX_IMAGE} (one time, about a minute) ...", flush=True)
            subprocess.run(["docker", "build", "-t", SANDBOX_IMAGE, "-"], input=SANDBOX_DOCKERFILE.encode(),
                           check=True, capture_output=True)
        else:
            subprocess.run(["docker", "pull", self.image], check=True)

    def run(self, program: str) -> SandboxResult:
        """Run once; if Docker itself was unreachable (daemon restarting, Mac waking from sleep),
        wait and retry instead of reporting the program as wrong. Gives up loudly, never silently."""
        for attempt in range(DOCKER_RETRIES + 1):
            res = self._run_once(program)
            if not _docker_unavailable(res):
                return res
            if attempt < DOCKER_RETRIES:
                time.sleep(DOCKER_RETRY_WAIT_S * (attempt + 1))
        raise DockerUnavailable(
            "Docker stopped answering (is Docker Desktop running?). Nothing was labeled wrong; "
            "restart Docker and run the command again.\n" + res.stderr[-300:])

    def _run_once(self, program: str) -> SandboxResult:
        tmp = tempfile.mkdtemp(prefix="axiom_dock_")
        with open(os.path.join(tmp, "program.py"), "w", encoding="utf-8") as f:
            f.write(program)
        os.chmod(tmp, 0o755)
        os.chmod(os.path.join(tmp, "program.py"), 0o644)
        name = f"axiom-sbx-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker", "run", "--rm", "--name", name,
            "--network", "none",
            "--memory", f"{self.memory_mb}m", "--memory-swap", f"{self.memory_mb}m",
            "--cpus", str(self.cpus),
            "--pids-limit", "64",
            "--read-only",
            "--tmpfs", "/tmp:rw,size=64m",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{tmp}:/sandbox:ro",
            "-w", "/tmp",
            self.image,
            # coreutils `timeout` inside the container: exit code 124 means "time limit hit"
            "timeout", "-k", "1", str(self.timeout_s),
            "python", "-I", "-B", "/sandbox/program.py",
        ]
        start = time.perf_counter()
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=self.timeout_s + 5)
            err = r.stderr.decode("utf-8", "replace")
            if r.returncode == 124:
                status = "timeout"
            else:
                # exit code 137 = killed (usually out of memory) -> "failed"
                status = _classify(r.returncode, err)
            res = SandboxResult(status, r.returncode, r.stdout.decode("utf-8", "replace")[-MAX_OUTPUT:],
                                err[-MAX_OUTPUT:], time.perf_counter() - start)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            res = SandboxResult("timeout", None, "", "", time.perf_counter() - start)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return res


def make_sandbox(backend: str = "subprocess", **kw):
    if backend == "subprocess":
        return SubprocessSandbox(**kw)
    if backend == "docker":
        return DockerSandbox(**kw)
    raise ValueError(f"unknown sandbox backend: {backend}")
