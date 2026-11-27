"""Child-side launcher: run the command, mirror output to the log, record the exit code.

The sweep CLI exits after `start`, so no parent survives to waitpid the job. The runner
is the job's real parent and writes `<exit_path>` when the command exits, which is how
later CLI invocations learn the outcome.
"""

from __future__ import annotations

import subprocess
import sys


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("usage: python -m halo_sweep.runner EXIT_PATH COMMAND...\n")
        sys.exit(2)
    exit_path = sys.argv[1]
    command = sys.argv[2:]
    proc = subprocess.run(command)
    with open(exit_path, "w") as f:
        f.write(str(proc.returncode))


if __name__ == "__main__":
    main()
