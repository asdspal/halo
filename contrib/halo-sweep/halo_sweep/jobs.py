"""Job records and the on-disk job store."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

STATES = ("queued", "running", "done", "failed", "rejected")
TERMINAL_STATES = ("done", "failed", "rejected")


def default_home() -> Path:
    root = os.environ.get("HALO_SWEEP_HOME")
    return Path(root) if root else Path.cwd() / ".halo-sweep"


@dataclass
class Job:
    id: str
    command: list[str]
    backend: str
    state: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None
    reject_reason: str | None = None
    log_path: str | None = None
    handle: str | None = None  # backend-owned reference, e.g. "pid:1234"
    metrics: dict = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES


class JobStore:
    """One JSON file per job, written atomically; corrupt files fail loud."""

    def __init__(self, home: Path | None = None):
        self.home = home or default_home()
        self.jobs_dir = self.home / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def create(self, command: list[str], backend: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], command=command, backend=backend)
        self.save(job)
        return job

    def save(self, job: Job) -> None:
        path = self._path(job.id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(job), indent=2))
        os.replace(tmp, path)

    def load(self, job_id: str) -> Job:
        path = self._path(job_id)
        if not path.exists():
            raise KeyError(f"unknown job '{job_id}'; run 'halo-sweep list' to see known jobs")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt job file {path}: {exc}") from exc
        return Job(**data)

    def find(self, job_id_prefix: str) -> Job:
        exact = self.jobs_dir / f"{job_id_prefix}.json"
        if exact.exists():
            return self.load(job_id_prefix)
        matches = sorted(p.stem for p in self.jobs_dir.glob(f"{job_id_prefix}*.json"))
        if not matches:
            raise KeyError(f"unknown job '{job_id_prefix}'; run 'halo-sweep list' to see known jobs")
        if len(matches) > 1:
            raise KeyError(f"ambiguous job prefix '{job_id_prefix}': {', '.join(matches)}")
        return self.load(matches[0])

    def list(self) -> list[Job]:
        jobs = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            jobs.append(self.load(path.stem))
        return sorted(jobs, key=lambda j: j.created_at)
