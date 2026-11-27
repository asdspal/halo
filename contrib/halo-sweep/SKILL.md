---
name: halo-sweep
description: >-
  Start, monitor, and reject training-sweep jobs through the halo-sweep CLI.
  Use when the user asks to run training sweeps, launch parallel training jobs,
  check on running jobs, or reject losing jobs early. Works with any coding
  agent: all behavior lives in the CLI, never in agent-specific machinery.
---

# halo-sweep

Drive training sweeps through the `halo-sweep` CLI. Never parse or edit job files
yourself; the CLI owns them.

## Protocol

1. **Start** each job:
   ```
   python3 -m halo_sweep.cli --json start --backend local -- <command>
   ```
   Capture the job `id` from the JSON output. One command line per job.

2. **Poll** with `--json` and read `state`, `metrics.loss`, `metrics.step`,
   `metrics.nan_or_inf`, `metrics.failure`:
   ```
   python3 -m halo_sweep.cli --json status <id>
   ```
   `metrics.failure` is `cuda_oom`, `distributed_fault`, `crash` or null.

3. **Reject early** according to the rule the user stated (a loss plateau, a
   threshold, a time budget). The rule comes from the user, never invent one:
   ```
   python3 -m halo_sweep.cli reject <id> --reason "<why, with the numbers>"
   ```
   Rejecting frees the compute immediately. Always record the measured reason.

4. **Inspect** raw output only when metrics are ambiguous:
   ```
   python3 -m halo_sweep.cli logs <id> --tail 50
   ```

## Parallelism

If your tool supports parallel subagents, give each subagent one job to watch.
Otherwise poll jobs sequentially in a loop: `status` each, apply the user's
reject rule, sleep, repeat. Both shapes use exactly the same CLI calls.

## Rules

- Use `--json` for everything you read; the human output is for humans.
- A rejected or failed job is final. Never restart it under the same id.
- Do not reject without a user-stated rule. When in doubt, ask.
