"""Shared helpers for stage-2+ scripts (DDQN and PPO alike).

Two modules, both written for the compute node's listener rules (alon/compute/listener-spec-proposed.md):

    run_io    output folder, STOP file, metrics.csv, summary.json, git commit, versions, seeds
    evaluate  the stage-2 evaluation protocol: diverse episodes (epsilon-greedy + random starts)
              on the deterministic emulator, per-episode rows + aggregate metrics
    episode_stats  (stage 3) reward-independent per-episode columns shared by both trainers and
              the evaluator: default_return / shaped_return, stall_frac, jump_frac, time_left, ...
    hacking   (stage 3) heuristic reward-hacking flags for episodes and runs
              (python -m mario_common.hacking <run_dir>)
    cpu       (perf, opt-in) keep_on_fast_cores() (Windows hybrid CPUs) and set_torch_threads(n),
              behind the trainers' --fast-cores / --torch-threads flags (both off by default)

The environment itself is NOT duplicated here: evaluate.py uses baseline_ddqn.env.make_env, so
every algorithm sees the same env, observations, frame skip and action set.

Check: python -m mario_common.selfcheck   (from public/project/src; a few seconds, no training)
   or: python public/project/src/mario_common/selfcheck.py   (as a file, from the repo root)
"""

from . import gpu_repro  # noqa: F401  (first: fixes MIOpen's kernel choice before any convolution)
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
from .cpu import keep_on_fast_cores, set_torch_threads
from .evaluate import EVAL_COLUMNS, NOOP_ACTION, START_MODES, X_MARKS, aggregate, evaluate
from .episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from .hacking import HackingThresholds, flag_episode, flag_run

__all__ = [
    "MetricsWriter", "git_commit", "resolve_out", "set_seeds", "should_stop", "utc_now", "versions",
    "write_summary", "EVAL_COLUMNS", "NOOP_ACTION", "START_MODES", "X_MARKS", "aggregate", "evaluate",
    "EPISODE_STAT_COLUMNS", "EpisodeTracker", "HackingThresholds", "flag_episode", "flag_run",
    "keep_on_fast_cores", "set_torch_threads",
]
