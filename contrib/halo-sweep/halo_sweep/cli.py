"""``halo-sweep`` command line: start, status, logs, reject, list."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import halo_sweep.local  # noqa: F401  registers the local backend
from halo_sweep.backend import backend_names, build_backend
from halo_sweep.jobs import Job, JobStore
from halo_sweep.metrics import parse_log_file


def _refresh(store: JobStore, job: Job) -> Job:
    """Poll a live job and fold metrics into its record."""
    if job.is_terminal:
        return job
    backend = build_backend(job.backend)
    state, code = backend.poll(job)
    if state != "running":
        job.state = state
        job.ended_at = time.time()
        job.exit_code = code
    if job.log_path:
        job.metrics = parse_log_file(job.log_path)
    store.save(job)
    return job


def _emit(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))
    elif isinstance(obj, list):
        for row in obj:
            print(_line(row))
    else:
        print(_line(obj))


def _line(job: Job) -> str:
    loss = job.metrics.get("loss")
    loss_txt = f" loss={loss}" if loss is not None else ""
    return f"{job.id}  {job.state:9s}  {job.backend:6s}  {' '.join(job.command)[:60]}{loss_txt}"


def cmd_start(args) -> int:
    store = JobStore()
    job = store.create(command=args.command, backend=args.backend)
    log_path = str(store.home / "logs" / f"{job.id}.log")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    job.log_path = log_path
    backend = build_backend(args.backend)
    job.handle = backend.submit(job, log_path)
    store.save(job)
    _emit(asdict(job), args.json) if args.json else _emit(job, False)
    return 0


def cmd_status(args) -> int:
    store = JobStore()
    job = _refresh(store, store.find(args.job))
    _emit(asdict(job), args.json) if args.json else _emit(job, False)
    return 0


def cmd_list(args) -> int:
    store = JobStore()
    jobs = [_refresh(store, j) for j in store.list()]
    _emit([asdict(j) for j in jobs] if args.json else jobs, args.json)
    return 0


def cmd_logs(args) -> int:
    store = JobStore()
    job = store.find(args.job)
    if not job.log_path or not Path(job.log_path).exists():
        sys.stderr.write(f"job {job.id} has no log yet\n")
        return 1
    lines = Path(job.log_path).read_text(errors="replace").splitlines()
    tail = lines[-args.tail :] if args.tail else lines
    print("\n".join(tail))
    return 0


def cmd_reject(args) -> int:
    store = JobStore()
    job = store.find(args.job)
    if job.is_terminal:
        sys.stderr.write(f"job {job.id} is already {job.state}; refusing to reject\n")
        return 1
    build_backend(job.backend).cancel(job)
    job.state = "rejected"
    job.reject_reason = args.reason
    job.ended_at = time.time()
    store.save(job)
    _emit(asdict(job), args.json) if args.json else _emit(job, False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="halo-sweep", description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("start", help="launch a job")
    p.add_argument("--backend", default="local", choices=backend_names())
    p.add_argument("command", nargs=argparse.REMAINDER, help="command to run, after '--'")
    p.set_defaults(func=cmd_start)

    for name, func, help_text in (
        ("status", cmd_status, "refresh and show one job"),
        ("logs", cmd_logs, "print a job log"),
        ("reject", cmd_reject, "cancel a running job, recording why"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("job")
        if name == "logs":
            p.add_argument("--tail", type=int, default=50)
        if name == "reject":
            p.add_argument("--reason", default="rejected by agent")
        p.set_defaults(func=func)

    p = sub.add_parser("list", help="list all jobs")
    p.set_defaults(func=cmd_list)

    args = parser.parse_args(argv)
    if getattr(args, "command", None) is not None and args.cmd == "start":
        if args.command and args.command[0] == "--":
            args.command = args.command[1:]
        if not args.command:
            sys.stderr.write("start needs a command after '--'\n")
            return 2
    try:
        return args.func(args)
    except (KeyError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
