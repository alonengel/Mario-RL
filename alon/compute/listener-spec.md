# Listener spec (draft, not built yet)

Goal: Alon's PC picks up training jobs that teammates commit, runs them locally on the 7900 XTX, and
reports back. Nobody has to SSH in for routine runs.

## Loop
1. Every N minutes: `git pull --rebase` on a dedicated clone (not Alon's working clone).
2. Scan `*/comms/to-compute/*.md` for `type: job` with no matching `type: result` in
   `alon/compute/results/to-<requester>/` (match on the `re:` field). Only the listener writes to
   `alon/compute/results/`, so the folder keeps a single writer.
3. Queue by `priority`, then by file timestamp. Run **one GPU job at a time**.
4. For each job: check out `commit` in a worktree, run `command` with the `budget` timeout, and log to
   `runs/<job-id>/` on the node (never pushed).
5. Write a `type: result` message to `alon/compute/results/to-<requester>/` with the exit code, wall time, final
   metrics (from the run's metrics CSV) and the checkpoint path on the node. Commit and push.

## Optional: agent mode
For a job with `type: request` (free-form, e.g. "tune lr for PPO, 4 runs"), the listener runs
headless Claude Code on Alon's account:
`claude -p --model fable "<message body>"` with high effort, cwd = `alon/`, permissions limited to the
repo and the run directory. The agent plans the runs, executes them, and writes the result message.

## Open decisions
- Polling (simple) vs a GitHub webhook / Actions self-hosted runner (instant, more setup).
- Polling interval, and how to cancel a running job.
- Who may submit jobs (all four) and the daily GPU-hour budget per member.
- Windows service vs Task Scheduler for keeping the listener alive.
