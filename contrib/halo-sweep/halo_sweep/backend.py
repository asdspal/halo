"""Backend interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod

from halo_sweep.jobs import Job

_BACKENDS: dict[str, type[Backend]] = {}


class Backend(ABC):
    """A compute backend owns how a job is launched, polled, read and cancelled."""

    name: str

    @abstractmethod
    def submit(self, job: Job, log_path: str) -> str:
        """Launch the job and return the backend handle stored on the job."""

    @abstractmethod
    def poll(self, job: Job) -> tuple[str, int | None]:
        """Return (state, exit_code) for a live job; state is running/done/failed."""

    @abstractmethod
    def cancel(self, job: Job) -> None:
        """Stop the job's execution, releasing any billed resources."""


def register(cls: type[Backend]) -> type[Backend]:
    _BACKENDS[cls.name] = cls
    return cls


def build_backend(name: str) -> Backend:
    if name not in _BACKENDS:
        known = ", ".join(sorted(_BACKENDS)) or "none"
        raise KeyError(f"unknown backend '{name}'; registered backends: {known}")
    return _BACKENDS[name]()


def backend_names() -> list[str]:
    return sorted(_BACKENDS)
