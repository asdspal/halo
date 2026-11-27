# halo-sweep prototype

Agent-neutral training-sweep CLI. Prototype for the upstream Halo contribution;
ports into `halo/sweep/` once the design is approved (see refs/plans/02).

## Try it

```
export PYTHONPATH=$(pwd)
export HALO_SWEEP_HOME=/tmp/sweep-demo
python3 -m halo_sweep.cli start -- python3 demo/fake_train.py 20
python3 -m halo_sweep.cli list
python3 -m halo_sweep.cli --json status <id>
python3 -m halo_sweep.cli reject <id> --reason "loss plateau"
python3 -m pytest tests/ -q
```

Design notes: docs/decisions inline in module docstrings. Backend interface in
`halo_sweep/backend.py`; `modal`/`gmi` plug into the registry the same way
`local` does.
