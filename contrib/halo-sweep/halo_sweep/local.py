"""Local backend: run the command as a detached subprocess on this machine."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from halo_sweep.backend import Backend, register
from halo_sweep.jobs import Job


@register
class LocalBackend(Backend):
    name = "local"

    def submit(self, job: Job, log_path: str) -> str:
        exit_path = log_path + ".exit"
        log = open(log_path, "w")
        env = dict(os.environ)
        pkg_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, "-m", "halo_sweep.runner", exit_path, *job.command],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group so cancel kills children too
            env=env,
        )
        job.started_at = time.time()
        job.state = "running"
        return f"pid:{proc.pid}"

    def poll(self, job: Job) -> tuple[str, int | None]:
        if not job.handle or not job.handle.startswith("pid:"):
            raise ValueError(f"job {job.id} has no local pid handle: {job.handle!r}")
        exit_path = (job.log_path or "") + ".exit"
        if os.path.exists(exit_path):
            code = int(open(exit_path).read().strip())
            return ("done", code) if code == 0 else ("failed", code)
        pid = int(job.handle.split(":", 1)[1])
        if _pid_alive(pid):
            return "running", None
        # Runner died without recording a code (killed externally, host reboot).
        return "failed", None

    def cancel(self, job: Job) -> None:
        if not job.handle or not job.handle.startswith("pid:"):
            return
        pid = int(job.handle.split(":", 1)[1])
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.time() + 5
        while time.time() < deadline and _pid_alive(pid):
            time.sleep(0.1)
        if _pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Zombie (dead but un-reaped because its parent CLI exited): treat as gone;
    # the exit file written by the runner is the source of truth anyway.
    try:
        with open(f"/proc/{pid}/stat") as f:
            if f.read().rpartition(")")[2].split()[0] == "Z":
                return False
    except OSError:
        pass
    return True
