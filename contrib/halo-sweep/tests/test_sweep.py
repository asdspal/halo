"""Tests for halo_sweep: job store, metric parser, local backend lifecycle."""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from halo_sweep.jobs import Job, JobStore
from halo_sweep.metrics import parse_log
from halo_sweep.cli import main


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_SWEEP_HOME", str(tmp_path))
    return JobStore()


# --- job store ---

def test_store_roundtrip(store):
    job = store.create(command=["echo", "hi"], backend="local")
    loaded = store.load(job.id)
    assert loaded.id == job.id
    assert loaded.command == ["echo", "hi"]
    assert loaded.state == "queued"


def test_store_unknown_job_fails_loud(store):
    with pytest.raises(KeyError, match="unknown job"):
        store.load("doesnotexist")


def test_store_corrupt_file_fails_loud(store):
    job = store.create(command=["true"], backend="local")
    path = store.jobs_dir / f"{job.id}.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="corrupt job file"):
        store.load(job.id)


def test_find_unknown_prefix_fails_loud(store):
    store.create(command=["a"], backend="local")
    with pytest.raises(KeyError, match="unknown job"):
        store.find("zzzzzzzzzzzz")


def test_state_machine_terminal_states():
    for state in ("done", "failed", "rejected"):
        job = Job(id="x", command=[], backend="local", state=state)
        assert job.is_terminal
    assert not Job(id="x", command=[], backend="local", state="running").is_terminal


# --- metrics ---

def test_metrics_dict_lines():
    text = "{'loss': 1.5, 'grad_norm': 0.4, 'step': 10}\n{'loss': 1.2, 'grad_norm': 0.3, 'step': 20}\n"
    m = parse_log(text)
    assert m["loss"] == 1.2  # latest wins
    assert m["step"] == 20
    assert m["failure"] is None
    assert not m["nan_or_inf"]


def test_metrics_kv_lines():
    m = parse_log("loss=0.9 step=5 mfu=0.42")
    assert m["loss"] == 0.9
    assert m["mfu"] == 0.42


def test_metrics_detects_nan():
    m = parse_log("{'loss': nan, 'step': 3}")
    assert m["nan_or_inf"]


def test_metrics_detects_oom_and_crash():
    assert parse_log("torch.OutOfMemoryError: CUDA out of memory")["failure"] == "cuda_oom"
    assert parse_log("Traceback (most recent call last):")["failure"] == "crash"
    assert parse_log("NCCL timeout on rank 3")["failure"] == "distributed_fault"


# --- local backend end-to-end via the CLI ---

def _wait_terminal(store, job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        main(["status", job_id])
        job = store.load(job_id)
        if job.is_terminal:
            return job
        time.sleep(0.3)
    raise AssertionError(f"job {job_id} never reached a terminal state")


def test_cli_full_lifecycle(store):
    fake = Path(__file__).resolve().parents[1] / "demo" / "fake_train.py"
    assert main(["start", "--", sys.executable, str(fake), "3"]) == 0
    job = store.list()[0]
    assert job.state == "running"
    assert job.handle.startswith("pid:")
    job = _wait_terminal(store, job.id)
    assert job.state == "done"
    assert job.exit_code == 0
    assert job.metrics["step"] == 3
    assert job.metrics["loss"] < 2.0


def test_cli_failed_exit_code(store):
    assert main(["start", "--", sys.executable, "-c", "import sys; sys.exit(3)"]) == 0
    job = _wait_terminal(store, store.list()[0].id)
    assert job.state == "failed"
    assert job.exit_code == 3


def test_cli_reject_kills_and_records_reason(store):
    fake = Path(__file__).resolve().parents[1] / "demo" / "fake_train.py"
    main(["start", "--", sys.executable, str(fake), "100"])
    job = store.list()[0]
    pid = int(job.handle.split(":")[1])
    assert main(["reject", job.id, "--reason", "loss plateau"]) == 0
    job = store.load(job.id)
    assert job.state == "rejected"
    assert job.reject_reason == "loss plateau"
    time.sleep(0.5)
    from halo_sweep.local import _pid_alive  # zombie-aware; os.kill alone lies for zombies
    assert not _pid_alive(pid), "job process survived reject"


def test_cli_reject_refuses_terminal_job(store):
    main(["start", "--", sys.executable, "-c", "pass"])
    job = _wait_terminal(store, store.list()[0].id)
    assert main(["reject", job.id]) == 1  # already done, refuses


def test_cli_json_output_is_machine_readable(store, capsys):
    main(["start", "--", sys.executable, "-c", "pass"])
    capsys.readouterr()  # drop the human-readable start output
    main(["--json", "list"])
    out = capsys.readouterr().out
    jobs = json.loads(out)  # raises if not valid json
    assert jobs[0]["backend"] == "local"
