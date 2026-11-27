"""Parse training metrics and failure signatures out of a Halo-style training log."""

from __future__ import annotations

import re

# HF Trainer progress lines look like python dicts: {'loss': 1.23, 'epoch': 0.5, ...}
_DICT_LINE = re.compile(r"^\s*(\{.*\})\s*$")
# key=value fallbacks: loss=1.23 step=100
_KV_LINE = re.compile(r"\b(loss|grad_norm|learning_rate|epoch|mfu|step|tokens_per_s|it_s)=([0-9.eE+-]+)")
_NAN_INF = re.compile(r"\b(loss|grad_norm)['\"]?\s*[:=]\s*['\"]?(nan|inf|-inf)\b", re.I)
_FAILURES = (
    (re.compile(r"CUDA out of memory|torch\.OutOfMemoryError", re.I), "cuda_oom"),
    (re.compile(r"NCCL.*(timeout|error)|deep_ep", re.I), "distributed_fault"),
    (re.compile(r"Traceback \(most recent call last\)"), "crash"),
)

_NUMERIC_KEYS = ("loss", "grad_norm", "learning_rate", "mfu", "step", "epoch", "tokens_per_s", "it_s")


def parse_log(text: str) -> dict:
    """Scan a whole log; return the latest metrics plus any failure signature.

    Numeric keys carry their latest value; 'nan_or_inf' is sticky once seen;
    'failure' is the first failure kind matched or None; 'lines' is the scan count.
    """
    latest: dict = {}
    failure = None
    nan_or_inf = False
    lines = 0
    for line in text.splitlines():
        lines += 1
        if failure is None:
            for pattern, kind in _FAILURES:
                if pattern.search(line):
                    failure = kind
                    break
        if _NAN_INF.search(line):
            nan_or_inf = True
        m = _DICT_LINE.match(line)
        if m:
            try:
                row = eval(m.group(1), {"__builtins__": {}}, {})  # numeric dict literal only
            except (SyntaxError, ValueError, NameError):
                row = None
            if isinstance(row, dict):
                for key in _NUMERIC_KEYS:
                    if key in row and isinstance(row[key], (int, float)):
                        latest[key] = row[key]
                continue
        for key, value in _KV_LINE.findall(line):
            latest[key] = float(value)
    latest["nan_or_inf"] = nan_or_inf
    latest["failure"] = failure
    latest["lines"] = lines
    return latest


def parse_log_file(path: str) -> dict:
    try:
        with open(path, errors="replace") as f:
            return parse_log(f.read())
    except OSError as exc:
        return {"failure": None, "nan_or_inf": False, "lines": 0, "read_error": str(exc)}
