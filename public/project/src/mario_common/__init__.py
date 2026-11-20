"""Shared helpers for stage-2+ scripts (DDQN and PPO alike).

Two modules, both written for the compute node's listener rules (alon/compute/listener-spec-proposed.md):

    run_io    output folder, STOP file, metrics.csv, summary.json, git commit, versions, seeds
    evaluate  the stage-2 evaluation protocol: diverse episodes (epsilon-greedy + random starts)
              on the deterministic emulator, per-episode rows + aggregate metrics

The environment itself is NOT duplicated here: evaluate.py uses baseline_ddqn.env.make_env, so
every algorithm sees the same env, observations, frame skip and action set.

Check: python -m mario_common.selfcheck   (from public/project/src; a few seconds, no training)
   or: python public/project/src/mario_common/selfcheck.py   (as a file, from the repo root)
"""

from .run_io import (
    MetricsWriter,
    git_commit,
    resolve_out,
    set_seeds,
    should_stop,
    utc_now,
    versions,
    write_summary,
)
from .evaluate import EVAL_COLUMNS, NOOP_ACTION, START_MODES, X_MARKS, aggregate, evaluate

__all__ = [
    "MetricsWriter", "git_commit", "resolve_out", "set_seeds", "should_stop", "utc_now", "versions",
    "write_summary", "EVAL_COLUMNS", "NOOP_ACTION", "START_MODES", "X_MARKS", "aggregate", "evaluate",
]
