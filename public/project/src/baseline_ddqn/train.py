"""Train the DDQN baseline (the PyTorch Mario tutorial on our stack); stage 1 and stage 2.

    python -m baseline_ddqn.train --out <dir> [--episodes N] [--max-steps-per-episode M]
        [--total-steps T] [--burnin B] [--seed S] [--device auto|cpu|cuda] [--level 1-1]
        [--fast-layers] ...           (python -m baseline_ddqn.train --help for all flags)

For the compute node (no `-m` allowed) use the wrapper script:
    python public/project/scripts/train_baseline_ddqn.py --out {out} ...

Stage-2 flags (all off by default, so the stage-1 commands give the same runs as before):
- --eps-schedule linear --eps-linear-frac F: epsilon falls linearly from --eps-start to --eps-min
  over the first F x --total-steps agent steps (needs --total-steps). Default "exp" = tutorial.
- --eval-every N --eval-episodes K: every N agent steps (and once after burn-in, and at the end)
  play K evaluation episodes with mario_common.evaluate: greedy online net + eps 0.05 + random
  "mixed" starts, fixed --eval-seed (stage-2 README, section 3). Rows go to eval.csv
  (train_step + mario_common.EVAL_COLUMNS), aggregates to summary.json["eval"].
  Evaluation uses its own env and RNGs: it does not change the training trajectory, and its
  steps do not count toward --total-steps (they cost wall time only).
- --save-at-eval: also save checkpoint_step<N>.pt at every evaluation point.

Stage-3 flags (default off, so stage-1/2 commands give the same runs as before):
- --reward {default,shaped} [--shaping-config PATH] [--shaping KEY=VALUE ...] (shaping.cli): the
  training env (and the evaluation env) is shaping.rewards.make_shaped_env for that variant, the
  same builder ppo_sb3.train uses. With --reward default it is a passthrough that is step-for-step
  identical to env.make_env (shaping.selfcheck), so the default runs are unchanged.
- --run-name (default ddqn_basic_<level>_s<seed>, or ddqn_shaped_<level>_s<seed> with --reward shaped).
- metrics.csv gets mario_common.episode_stats.EPISODE_STAT_COLUMNS appended after the stage-2
  columns: default_return (the 9.1.0 reward, for every variant), shaped_return + terms (shaped
  only), stall_frac, stall_tail, jump_frac, time_left, score_gain, coins_gain, hack_flags.
  "return" stays the reward the agent was trained on. summary.json gets config.reward (variant +
  the full ShapingConfig) and "hacking" (mario_common.hacking.flag_run over all episodes).

Perf flags (baruh/perf/PLAN.md A1/A2/A3; all off by default, so default runs are unchanged):
- --torch-threads N: torch.set_num_threads(N) in this process. --fast-cores: Windows only, keep the
  process off the E-cores (mario_common.cpu). Both recorded in summary.json config.cpu.
- --resize-backend cv2: gymnasium's cv2 INTER_AREA resize instead of the torch one. Different
  pixels: a SEPARATE, labelled config (recorded in config.env.resize_backend); never compare it
  with, or resume it from, torch-resize runs.
- metrics.csv mean_loss / mean_q are summed on the device and read once per episode (A7): no
  per-update host sync; same values up to float64 summation order (agent.pop_learn_stats).

Stage-6 flags, "train for transfer" (public/stages/stage-6-novelty/README.md; all off by default, so
the stage-1..4 commands give bit-identical runs, and the resume config hash of a default run is
the same as before: novelty args at their default are left out of it):
- --aug shift [--aug-pad 4]: DrQ/RAD random shift (replicate-pad + random crop back to 84x84) of every
  sampled replay batch, s and s' with independent shifts (baseline_ddqn.augment). Own torch
  Generator seeded from --seed, saved in snapshots.
- --train-start-mode mixed [--train-random-start-max 30]: at every training episode reset, the
  evaluator's random start (mario_common.train_perturb.TrainStarts): 0..N prefix steps that are
  not agent steps and not stored in replay. Per-episode RNG from (--seed, episode).
- --train-sticky P: with probability P the previously executed action repeats at each agent step,
  in TRAINING only (mario_common.train_perturb.StickyActions; Alon's eval_variants.py semantics).
  Replay stores the chosen action. Per-episode RNG from (--seed, episode).
Evaluation never uses any of them (it builds its own env; the eval flags are unchanged).
summary.json: config.train_perturbation; totals train_start_steps / train_start_redraws /
sticky_repeats / aug_batches when the option is on.

Course L09 DQN upgrades (both off by default, so default runs, their summary/checkpoint config and
their resume hash are unchanged; the args are left out of the hash while at the default):
- --n-step N (default 1): multi-step Double-DQN target, R^(m) + gamma^m Q(s_{t+m}), m <= N, from the
  stored transitions (baseline_ddqn.compact_replay.sample_nstep; stops at the episode's end).
- --init-from PATH: start from a checkpoint's network, fresh optimizer (mario_common.init_from).
- --dueling: dueling head, Q = V + A - mean(A) (baseline_ddqn.net.DuelingHead). Checkpoints record
  config.dueling, and generalization.loaders rebuilds the head from the weights.
Checks: public/project/src/dqn_upgrades_selfcheck.py.

Follows the node rules (alon/compute/listener-spec-proposed.md):
- writes ONLY under --out (default: env MARIO_OUT): metrics.csv, summary.json, checkpoint_*.pt,
  and eval.csv when evaluation is on
- metrics.csv gets one row per training episode, flushed as it goes (its wall_time column includes
  time spent in evaluation); summary.json is rewritten atomically after every evaluation point and
  at the end (also after a STOP or a crash, with "status" saying which)
- a file named STOP in the output folder ends the run cleanly (checked every --stop-check-every
  env steps, between episodes, and inside evaluation): the partial episode is logged, the
  checkpoint saved, exit 0
- no network, no subprocesses, no pip; the git commit comes from MARIO_COMMIT or is read from
  the .git folder as plain text

Memory: the replay buffer stores uint8 frames, about 35 KB per transition, allocated as it fills:
about 3.5 GB for the 100k buffer plus about 2 GB for Python/torch/emulator (stage 1 measured 5.6 GB
peak host RAM). Evaluation adds one more emulator (tens of MB).
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mario_common import EVAL_COLUMNS, START_MODES, MetricsWriter, aggregate, evaluate
from mario_common.cpu import keep_on_fast_cores, set_torch_threads
from mario_common.episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from mario_common.hacking import flag_run
from state_encoder.models import file_sha256, load_encoder_file
from mario_common.init_from import describe as describe_init, init_ddqn
from mario_common.run_io import git_commit, set_seeds, utc_now, versions, write_summary
from mario_common.train_perturb import TRAIN_START_MODES, StickyActions, TrainStarts
from mario_common.snapshot import (RESUME_ARG_KEYS, SnapshotWriter, add_snapshot_args, capture_rng, check_config,
                                   clear_stale_logs,
                                   check_snapshot_args, config_hash, decide_resume, load_torch, read_manifest,
                                   remove_snapshots, restore_rng, save_torch, trajectory_config, truncate_logs)
from object_grid.grid import OBS_TYPES, describe_grid
from shaping.cli import add_reward_args, reward_summary, resolve_reward_args
from shaping.rewards import make_shaped_env

from .agent import DDQNAgent, DDQNConfig
from .augment import RandomShift
from .env import ACTIONS
from .pixram import describe_pixram
from .goals import MODES, GoalAgent, PartsMeter

METRIC_COLUMNS = [
    "episode", "steps", "return", "length", "max_x", "flag_get", "epsilon",
    "mean_loss", "mean_q", "wall_time", "end_reason",
    *EPISODE_STAT_COLUMNS,  # stage 3, appended (the stage-1/2 columns keep their place and values)
]
EVAL_CSV_COLUMNS = ["train_step", *EVAL_COLUMNS]
FINAL_EVAL_POINTS = 3  # stage-2 PROPOSAL: final score = pooled episodes of the last 3 eval points


# --- helpers -----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    d = DDQNConfig()
    p = argparse.ArgumentParser(prog="baseline_ddqn.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"),
                   help="output folder (default: env MARIO_OUT). Everything is written here.")
    p.add_argument("--episodes", type=int, default=None,
                   help="episodes to play (default: 40 = tutorial; no limit when --total-steps is given)")
    p.add_argument("--max-steps-per-episode", type=int, default=None,
                   help="cap on agent steps per episode (a truncation; default: no cap)")
    p.add_argument("--total-steps", type=int, default=None,
                   help="stop after this many agent steps in total (default: no cap)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda if available (cuda also means ROCm/HIP builds), else cpu")
    p.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1")
    p.add_argument("--fast-layers", action="store_true",
                   help="BlockConv instead of the strided convs (faster on AMD/ROCm; Alon)")
    p.add_argument("--fused-adam", action="store_true", help="torch.optim.Adam(fused=True) on GPU")
    p.add_argument("--obs-type", choices=(*OBS_TYPES, "pixram"), default="pixels",
                   help="pixels = (4, 84, 84) frames (default); grid = (4, 13, 16) object grids read from RAM "
                        "(object_grid, stage 7), with a small CNN on the one-hot classes; pixram (J17) = the "
                        "pixels + one plane with the 5 RAM numbers of the exact planner, (5, 84, 84) "
                        "(baseline_ddqn.pixram). Evaluation uses the same")
    p.add_argument("--resize-backend", choices=["torch", "cv2"], default="torch",
                   help="torch = default (bilinear antialias, the stage-1/2 pixels); cv2 = gymnasium "
                        "ResizeObservation (INTER_AREA): faster, slightly different pixels, a SEPARATE "
                        "config (never compare with or resume from torch-resize runs)")
    # CPU placement (perf PLAN A1/A2; both off by default = unchanged runs)
    p.add_argument("--torch-threads", type=int, default=0,
                   help="torch.set_num_threads(N) in this process (0 = torch default). "
                        "OMP_NUM_THREADS / MKL_NUM_THREADS in the environment cap the pools before start")
    p.add_argument("--fast-cores", action="store_true",
                   help="Windows: opt this process out of power throttling so it is not moved to the "
                        "E-cores (mario_common.cpu.keep_on_fast_cores; no-op elsewhere)")
    # tutorial hyperparameters, all overridable
    p.add_argument("--burnin", type=int, default=d.burnin)
    p.add_argument("--learn-every", type=int, default=d.learn_every)
    p.add_argument("--sync-every", type=int, default=d.sync_every)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--buffer-size", type=int, default=d.buffer_size)
    p.add_argument("--eps-start", type=float, default=d.eps_start)
    p.add_argument("--eps-decay", type=float, default=d.eps_decay, help="per-step factor (exp schedule only)")
    p.add_argument("--eps-min", type=float, default=d.eps_min)
    p.add_argument("--eps-schedule", choices=["exp", "linear"], default=d.eps_schedule,
                   help="exp = tutorial (eps *= --eps-decay per step); linear = see --eps-linear-frac")
    p.add_argument("--eps-linear-frac", type=float, default=0.1,
                   help="linear schedule: reach --eps-min after this fraction of --total-steps (default 0.1)")
    # periodic evaluation (stage 2)
    p.add_argument("--eval-every", type=int, default=0,
                   help="evaluate every N agent steps, once after burn-in and at the end (0 = off, default)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=1000,
                   help="same seed at every point, so episode i gets the same perturbation (paired)")
    p.add_argument("--eval-eps", type=float, default=0.05, help="random-action probability in evaluation")
    p.add_argument("--eval-start-mode", choices=list(START_MODES), default="mixed")
    p.add_argument("--eval-random-start-max", "--eval-start-max", type=int, default=30,
                   help="random start of 0..N agent steps (--eval-start-max: same name as in ppo_sb3.train)")
    p.add_argument("--eval-max-steps", type=int, default=2000, help="cap per evaluation episode")
    p.add_argument("--no-eval-after-burnin", dest="eval_after_burnin", action="store_false",
                   help="skip the extra evaluation point right after burn-in")
    p.add_argument("--save-at-eval", action="store_true", help="save checkpoint_step<N>.pt at every eval point")
    add_reward_args(p)  # --reward, --shaping-config, --shaping (stage 3)
    p.add_argument("--run-name", default=None,
                   help="default: ddqn_basic_<level>_s<seed> (--reward default) / ddqn_shaped_<level>_s<seed>")
    # stage 6, "train for transfer" (all off by default = unchanged runs; never used in evaluation)
    g = p.add_argument_group("stage 6: train for transfer (training only; evaluation is never changed)")
    g.add_argument("--aug", choices=["none", "shift"], default="none",
                   help="shift = DrQ/RAD random shift of sampled replay batches (s and s' independently)")
    g.add_argument("--aug-pad", type=int, default=4, help="--aug shift: replicate-pad by N pixels, crop back")
    g.add_argument("--train-start-mode", choices=list(TRAIN_START_MODES), default="none",
                   help="random start at every TRAINING episode reset, as in evaluation (none = off)")
    g.add_argument("--train-random-start-max", type=int, default=30,
                   help="--train-start-mode: prefix of 0..N steps (not agent steps, not in replay)")
    g.add_argument("--train-sticky", type=float, default=0.0,
                   help="probability that the previous executed action repeats at each TRAINING agent step "
                        "(0 = off)")
    # course L09 DQN upgrades (all off by default = unchanged runs)
    u = p.add_argument_group("L09 DQN upgrades (off by default)")
    u.add_argument("--n-step", type=int, default=d.n_step,
                   help="multi-step target over up to N stored transitions of the episode (1 = tutorial)")
    u.add_argument("--dueling", action="store_true", help="dueling head: Q = V + A - mean(A)")
    w = p.add_argument_group("separate goals (baseline_ddqn.goals; off by default)")
    w.add_argument("--goals", choices=MODES, default="none",
                   help="split = one value per goal, the best sum is pressed; danger = a helper predicts death soon; "
                        "random = the helper's control")
    w.add_argument("--goal-gammas", default="", help="--goals split: discounts for danger,way,score,clip")
    w.add_argument("--danger-k", type=int, default=0, help="--goals danger/random: how many decisions ahead")
    w.add_argument("--helper-weight", type=float, default=0.0, help="--goals danger/random: weight of the helper's loss")
    p.add_argument("--td-loss", choices=("smooth_l1", "mse"), default="smooth_l1", help="the DDQN loss; with --goals split, of every goal")
    p.add_argument("--encoder", default=None, metavar="PATH", help="encoder file (scripts/train_encoder.py): learn from "
                   "its frozen 32-number code, as ppo_sb3.train --encoder does (default: off)")
    p.add_argument("--init-from", default=None, metavar="PATH",
                   help="start from the network in this DDQN checkpoint (online and target), with a fresh optimizer "
                        "and epsilon from --eps-start (mario_common.init_from; default: off)")
    # bookkeeping
    p.add_argument("--save-every", type=int, default=500_000,
                   help="also save checkpoint_step<N>.pt every N agent steps (tutorial: 5e5; 0 = off)")
    p.add_argument("--stop-check-every", type=int, default=50, help="look for <out>/STOP every N steps")
    p.add_argument("--print-every", type=int, default=1, help="print a line every N episodes")
    p.add_argument("--deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms(True) (slower; for exact reruns)")
    add_snapshot_args(p)  # --snapshot-every, --snapshot-keep, --resume, --fresh, --keep-snapshot
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    check_snapshot_args(p, a)
    if a.episodes is None:
        a.episodes = 40 if a.total_steps is None else sys.maxsize
    if a.eps_schedule == "linear":
        if not a.total_steps:
            p.error("--eps-schedule linear needs --total-steps (the decay length is a fraction of it)")
        if not 0.0 < a.eps_linear_frac <= 1.0:
            p.error("--eps-linear-frac must be in (0, 1]")
    if a.eval_every < 0 or a.eval_episodes < 1:
        p.error("--eval-every must be >= 0 and --eval-episodes >= 1")
    if a.aug_pad < 1 or a.train_random_start_max < 0 or not 0.0 <= a.train_sticky < 1.0:
        p.error("--aug-pad must be >= 1, --train-random-start-max >= 0, --train-sticky in [0, 1)")
    if a.obs_type == "color":
        p.error("--obs-type color is only for PPO")
    if a.obs_type in ("grid", "pixram") and a.aug != "none":
        p.error(f"--aug shift is a pixel augmentation; it cannot be used with --obs-type {a.obs_type}")
    if a.init_from is not None and not Path(a.init_from).is_file():
        p.error(f"--init-from: no such file: {a.init_from}")
    if a.encoder is not None and not Path(a.encoder).is_file():
        p.error(f"--encoder: no such file: {a.encoder}")
    if a.encoder is not None and (a.obs_type != "pixels" or a.fast_layers or a.init_from or a.goals != "none"):
        p.error("--encoder takes pixels, and no --fast-layers, --init-from or --goals")
    if a.n_step < 1:
        p.error("--n-step must be >= 1")
    if a.goals != "none" and (a.obs_type != "grid" or not a.dueling or a.n_step < 2 or a.reward != "default"
                              or a.init_from or a.train_start_mode != "none"):
        p.error("--goals needs --obs-type grid --dueling --n-step >= 2 and the default reward, without --init-from")
    if (a.goals == "split") != bool(a.goal_gammas) or (a.goals in ("danger", "random")) != (a.danger_k > 0):
        p.error("--goals split needs --goal-gammas; --goals danger/random need --danger-k (and only they)")
    resolve_reward_args(a, p)  # validates the reward flags now; main() builds the config again
    if a.run_name is None:
        kind = (a.obs_type + "_" if a.obs_type in ("grid", "pixram") else "") + (
            "basic" if a.reward == "default" else "shaped")
        a.run_name = f"ddqn_{kind}_{a.level}_s{a.seed}"
    return a


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    return torch.device(name)


def device_info(device: torch.device) -> dict:
    info = {"type": device.type}
    if device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device)
        info["backend"] = f"ROCm/HIP {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    else:
        info["name"] = platform.processor() or platform.machine()
    return info


def _fmt(x, nd=6) -> str:
    return "" if x is None else f"{x:.{nd}g}"


class Evaluator:
    """Periodic evaluation of the agent's greedy policy with mario_common.evaluate.

    Writes every episode to eval.csv and keeps one record per point for summary.json["eval"].
    """

    def __init__(self, args: argparse.Namespace, agent: DDQNAgent, out: Path, shaping_config=None) -> None:
        self.args, self.agent, self.out = args, agent, out
        self.shaping_config = shaping_config
        self.writer = MetricsWriter(out / "eval.csv", EVAL_CSV_COLUMNS)
        self.points: list[dict] = []
        self.rows_per_point: list[list[dict]] = []
        self.protocol: dict | None = None
        self.last_step: int | None = None
        self.steps = 0
        self.wall_time_s = 0.0

    def due(self, step: int) -> bool:
        a = self.args
        return step % a.eval_every == 0 or (a.eval_after_burnin and step == a.burnin)

    def run(self, train_episode: int) -> bool:
        """Evaluate now. Returns True if a STOP file ended the evaluation (the run should stop)."""
        a, step = self.args, self.agent.curr_step
        res = evaluate(
            self.agent.greedy_action,
            make_env_fn=lambda: make_shaped_env(level=a.level, variant=a.reward, config=self.shaping_config,
                                                resize_backend=a.resize_backend, obs_type=a.obs_type),
            episodes=a.eval_episodes, seed=a.eval_seed, eps=a.eval_eps,
            random_start_max=a.eval_random_start_max, start_mode=a.eval_start_mode,
            max_steps_per_episode=a.eval_max_steps,
            stop_fn=lambda: (self.out / "STOP").exists(), stop_check_every=a.stop_check_every,
            shaping_config=self.shaping_config,
        )
        self.writer.write_many({"train_step": step, **r} for r in res["rows"])
        self.protocol = {**res["protocol"], "level": a.level, "policy": "argmax Q_online"}
        agg = res["aggregate"]
        self.points.append({"train_step": step, "train_episode": train_episode,
                            "train_epsilon": round(self.agent.exploration_rate, 6),
                            "stopped": res["stopped"], "steps": res["steps"],
                            "wall_time_s": res["wall_time_s"], "aggregate": agg})
        if not res["stopped"]:
            self.rows_per_point.append(res["rows"])
        self.last_step = step
        self.steps += res["steps"]
        self.wall_time_s += res["wall_time_s"]
        if a.save_at_eval:
            torch.save(self.agent.checkpoint(), self.out / f"checkpoint_step{step}.pt")
        if agg.get("n_episodes"):
            print(f"eval @ {step:7d} | {agg['n_episodes']} ep | max_x mean {agg['max_x_mean']:7.1f} "
                  f"median {agg['max_x_median']:6.0f} max {agg['max_x_max']:5d} | return {agg['return_mean']:8.2f} "
                  + (f"(default {agg['default_return_mean']:8.2f}) " if a.reward != "default" else "")
                  + f"| flags {agg['completion_rate']:.2f} | distinct {agg['distinct_episodes']} "
                  f"| {res['steps']} steps {res['wall_time_s']} s{' | STOP' if res['stopped'] else ''}", flush=True)
        return res["stopped"]

    def summary(self) -> dict:
        """summary.json["eval"]: protocol, every point, the final score and sample-efficiency marks."""
        last = [r for rows in self.rows_per_point[-FINAL_EVAL_POINTS:] for r in rows]
        complete = [p for p in self.points if not p["stopped"] and p["aggregate"].get("n_episodes")]
        first = lambda cond: next((p["train_step"] for p in complete if cond(p["aggregate"])), None)  # noqa: E731
        return {
            "protocol": self.protocol,
            "n_points": len(self.points),
            "points": self.points,
            "final": {"rule": f"pooled episodes of the last {FINAL_EVAL_POINTS} complete eval points",
                      "train_steps": [p["train_step"] for p in complete[-FINAL_EVAL_POINTS:]],
                      "aggregate": aggregate(last) if last else {"n_episodes": 0}},
            # censored: None means "not reached within the budget" (report as > budget, never drop)
            "first_step_max_x_mean_ge_1000": first(lambda g: g["max_x_mean"] >= 1000),
            "first_step_eval_flag": first(lambda g: g["completion_rate"] > 0),
            "steps": self.steps,
            "wall_time_s": round(self.wall_time_s, 2),
        }

    def close(self) -> None:
        self.writer.close()

    # snapshot / resume
    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("points", "rows_per_point", "protocol", "last_step", "steps",
                                              "wall_time_s")}

    def load_state_dict(self, state: dict) -> None:
        for k, v in state.items():
            setattr(self, k, v)


def episode_reset_seed(seed: int, episode: int) -> int:
    """Env reset seed for the first episode after a resume: a pure function of (seed, episode index).

    The NES emulator is deterministic and gym-super-mario-bros ignores the reset seed (reset
    restores the power-on snapshot), so this does not change the game; it only makes the reset
    call itself reproducible. The uninterrupted path keeps today's env.reset(seed=args.seed) once,
    then env.reset() (bit-identical to commit a67aef0).
    """
    return int(np.random.SeedSequence([int(seed), int(episode)]).generate_state(1)[0] & 0x7FFFFFFF)


# trajectory-irrelevant args: excluded from the resume config hash (mario_common.snapshot)
# (init_from: the path does not matter, the file's SHA256 does; main() adds it to the hash when set)
HASH_EXCLUDE = ("print_every", "stop_check_every", "save_every", "save_at_eval", "init_from", "encoder")
# stage-6 args and their defaults: left out of the resume hash while at the default, so a default
# run keeps the hash of the code before them (and can resume a snapshot written by it)
NOVELTY_DEFAULTS = {"aug": "none", "aug_pad": 4, "train_start_mode": "none", "train_random_start_max": 30,
                    "train_sticky": 0.0,
                    "n_step": 1, "dueling": False,  # + the course L09 upgrades, same rule
                    "obs_type": "pixels",  # + the stage-7 observation, same rule
                    "init_from": None,     # + starting weights, same rule
                    "encoder": None,       # + the frozen code: its SHA256 is in the agent config, which is hashed
                    "goals": "none", "goal_gammas": "", "danger_k": 0, "helper_weight": 0.0,
                    "td_loss": "smooth_l1"}  # + separate goals, same rule


def novelty_hash_exclude(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(k for k, v in NOVELTY_DEFAULTS.items() if getattr(args, k) == v)


def train_perturbation_summary(aug, starts, sticky) -> dict:
    """summary.json config.train_perturbation (stage 6): what training used; evaluation never does."""
    return {"aug": aug.describe() if aug else None, "train_starts": starts.describe() if starts else None,
            "train_sticky": sticky.describe() if sticky else None,
            "evaluation": "unperturbed: own env and RNGs, eval flags only"}


# --- main loop ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    # resume decision BEFORE anything is written (and before any RNG is touched)
    mode, snap_dir = decide_resume(out, args)
    if mode == "finished":
        print(f"[baseline_ddqn] {out} is already finished (summary.json status 'finished'); nothing to do",
              flush=True)
        return 0
    if mode == "fresh":
        clear_stale_logs(out, ("eval.csv",))  # metrics.csv is opened with "w" below
    t_start = time.perf_counter()
    started_at = utc_now()

    fast_cores = keep_on_fast_cores() if args.fast_cores else None
    torch_threads = set_torch_threads(args.torch_threads)
    set_seeds(args.seed, args.deterministic)
    device = pick_device(args.device)
    if args.fused_adam and device.type != "cuda":
        # fused Adam exists only on the GPU and the agent falls back to plain Adam: record what runs
        print(f"[baseline_ddqn] --fused-adam ignored on {device.type}: plain Adam", flush=True)
        args.fused_adam = False
    if args.obs_type == "grid" and args.fast_layers:  # record what runs: the grid net has no such variant
        print("[baseline_ddqn] --fast-layers has no effect with --obs-type grid", flush=True)
        args.fast_layers = False
    eps_linear_steps = max(1, round(args.eps_linear_frac * args.total_steps)) if args.eps_schedule == "linear" else 0
    cfg = DDQNConfig(gamma=args.gamma, lr=args.lr, batch_size=args.batch_size, buffer_size=args.buffer_size,
                     burnin=args.burnin, learn_every=args.learn_every, sync_every=args.sync_every,
                     eps_start=args.eps_start, eps_decay=args.eps_decay, eps_min=args.eps_min,
                     eps_schedule=args.eps_schedule, eps_linear_steps=eps_linear_steps,
                     fast_layers=args.fast_layers, fused_adam=args.fused_adam,
                     n_step=args.n_step, dueling=args.dueling, obs_type=args.obs_type, goals=args.goals,
                     goal_gammas=args.goal_gammas, danger_k=args.danger_k, helper_weight=args.helper_weight, td_loss=args.td_loss,
                     encoder=file_sha256(args.encoder) if args.encoder else "")

    variant, shaping_cfg = resolve_reward_args(args)
    # --reward default: a passthrough, step-for-step identical to env.make_env (shaping.selfcheck)
    env = make_shaped_env(level=args.level, variant=variant, config=shaping_cfg, seed=args.seed,
                          resize_backend=args.resize_backend, obs_type=args.obs_type)
    state_dim = env.observation_space.shape
    meter = PartsMeter() if args.goals != "none" else None
    agent = (GoalAgent if meter else DDQNAgent)(state_dim, env.action_space.n, cfg, device, seed=args.seed)
    init_info = describe_init(args.init_from) if args.init_from is not None else None
    if args.encoder:
        blob = load_encoder_file(args.encoder)
        agent.net.online[0].load(blob)
        agent.net.sync_target()
    if init_info and mode != "resume":  # a resume takes its weights from the snapshot
        init_ddqn(agent.net, args.init_from)
    # stage 6 (all None by default: nothing is built, no RNG is touched)
    if args.aug == "shift":
        agent.augment = RandomShift(args.aug_pad, args.seed, device)
    starts = (TrainStarts(env, args.seed, args.train_start_mode, args.train_random_start_max)
              if args.train_start_mode != "none" else None)
    sticky = StickyActions(args.seed, args.train_sticky) if args.train_sticky > 0 else None

    run_name = args.run_name
    summary = {
        "run_name": run_name,
        "algo": "ddqn (pytorch mario tutorial port)",
        "status": "running",
        "started_at": started_at,
        "config": {"agent": cfg.to_dict(),
                   "run": {k: v for k, v in vars(args).items() if k != "out" and k not in RESUME_ARG_KEYS},
                   "env": {"id": f"SuperMarioBros-{args.level}-v0", "actions": ACTIONS,
                           **(describe_grid() if args.obs_type == "grid" else
                              describe_pixram(args.resize_backend) if args.obs_type == "pixram" else
                              {"skip": 4, "grayscale": True, "resize": 84, "stack": 4,
                               "resize_backend": args.resize_backend}),
                           "reward": "gym-super-mario-bros 9.1.0 default" if variant == "default"
                           else "shaped (shaping.rewards.ShapedReward)"},
                   "reward": reward_summary(variant, shaping_cfg, args.shaping_config),
                   "train_perturbation": train_perturbation_summary(agent.augment, starts, sticky),
                   **({"init_from": init_info} if init_info else {}),
                   "cpu": {"torch_threads": torch_threads, "fast_cores": fast_cores,
                           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS")}},
        "git": git_commit(),
        "job": {k: os.environ.get(k) for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
        "versions": versions(),
        "device": device_info(device),
        "output_dir": str(out),
    }

    totals = {"episodes": 0, "steps": 0, "updates": 0, "target_syncs": 0, "flag_gets": 0,
              "best_return": None, "best_max_x": None, "first_flag_step": None}
    if starts:  # stage 6 (keys only when on, so default summaries are unchanged)
        totals.update(train_start_steps=0, train_start_redraws=0)
    if sticky:
        totals["sticky_repeats"] = 0
    episode_rows: list[dict] = []  # for mario_common.hacking.flag_run at the end
    # --- snapshot / resume state (all inert unless --snapshot-every > 0 or a snapshot exists) ---
    traj_cfg = trajectory_config(args, HASH_EXCLUDE + novelty_hash_exclude(args), extra={"device_type": device.type,
                                                            "agent": cfg.to_dict(),
                                                            **({"init_from_sha256": init_info["sha256"]}
                                                               if init_info else {})})
    traj_hash = config_hash(traj_cfg)
    snap_info = {"every": args.snapshot_every, "keep": args.snapshot_keep, "config_hash": traj_hash,
                 "written": [], "resumes": [], "wall_time_s": 0.0}
    start_episode = 0
    snap_state = None
    if mode == "resume":
        manifest = read_manifest(snap_dir)
        snap_state = load_torch(snap_dir / "state.pt")
        check_config(snap_state["trajectory_config"], traj_cfg, snap_state["config_hash"], traj_hash, snap_dir)
        agent.load_state_dict(snap_state["agent"])
        if agent.augment is not None:
            agent.augment.load_state_dict(snap_state["augment"])
        t_load = time.perf_counter()
        agent.memory.load(snap_dir, snap_state["replay"])
        restore_rng(snap_state["rng"])
        dropped = truncate_logs(out, snap_state["log_bytes"])
        totals, episode_rows = snap_state["totals"], snap_state["episode_rows"]
        start_episode = snap_state["next_episode"]
        started_at = snap_state["started_at"]
        t_start -= snap_state["wall_elapsed"]  # wall_time keeps counting from the snapshot's value
        summary["started_at"] = started_at
        snap_info.update(written=snap_state["snapshot_info"]["written"],
                         wall_time_s=snap_state["snapshot_info"]["wall_time_s"])
        snap_info["resumes"] = snap_state["snapshot_info"]["resumes"] + [{
            "at": utc_now(), "from_step": agent.curr_step, "next_episode": start_episode,
            "snapshot": snap_dir.name, "load_s": round(time.perf_counter() - t_load, 2),
            "log_bytes_dropped": dropped, "git": summary["git"].get("commit"),
            "snapshot_git": manifest.get("git")}]
        if manifest.get("git") != summary["git"].get("commit"):
            print(f"[baseline_ddqn] warning: snapshot was written by commit {manifest.get('git')}, "
                  f"now {summary['git'].get('commit')}", flush=True)
        print(f"[baseline_ddqn] RESUME from {snap_dir} at step {agent.curr_step}, episode {start_episode} "
              f"(replay {len(agent.memory)} transitions; dropped log bytes {dropped})", flush=True)
        if stop_file.exists():
            print(f"[baseline_ddqn] warning: {stop_file} exists; the run will stop at once", flush=True)
    if args.snapshot_every or mode == "resume":
        summary["snapshots"] = snap_info

    print(f"[baseline_ddqn] {run_name}  device={summary['device']}  out={out}", flush=True)
    print(f"[baseline_ddqn] obs={state_dim} actions={env.action_space.n} eps={args.eps_schedule}"
          f"{f' ({eps_linear_steps} steps)' if eps_linear_steps else ''} eval_every={args.eval_every} "
          f"git={summary['git'].get('commit')}", flush=True)

    status, stop_reason = "finished", "episodes_done"
    if mode == "resume":
        metrics_f = open(out / "metrics.csv", "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(metrics_f, fieldnames=METRIC_COLUMNS)
    else:
        metrics_f = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(metrics_f, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        metrics_f.flush()
    evaluator = Evaluator(args, agent, out, shaping_cfg) if args.eval_every else None
    if evaluator and snap_state is not None and snap_state["evaluator"] is not None:
        evaluator.load_state_dict(snap_state["evaluator"])
    tracker = EpisodeTracker(shaping_config=shaping_cfg)
    snap_state = None  # free the loaded copy (the agent holds the live state now)

    def progress_summary() -> None:  # cheap, atomic: a crash or timeout still leaves the eval points
        write_summary(out, {**summary, "eval": evaluator.summary(), "progress_step": agent.curr_step})

    def take_snapshot(next_episode: int) -> None:
        """Full training state at an episode boundary (the env needs no state: the next episode resets)."""
        metrics_f.flush()
        state = {
            "algo": "baseline_ddqn", "config_hash": traj_hash, "trajectory_config": traj_cfg,
            "agent": agent.state_dict(), "replay": agent.memory.meta(), "rng": capture_rng(),
            "totals": totals, "episode_rows": episode_rows, "next_episode": next_episode,
            "evaluator": evaluator.state_dict() if evaluator else None,
            "log_bytes": {"metrics.csv": os.fstat(metrics_f.fileno()).st_size,
                          **({"eval.csv": evaluator.writer.nbytes()} if evaluator else {})},
            "wall_elapsed": time.perf_counter() - t_start, "started_at": started_at,
            "snapshot_info": snap_info,
        }
        if agent.augment is not None:  # stage 6 (train starts / sticky need nothing: per-episode RNGs)
            state["augment"] = agent.augment.state_dict()
        with SnapshotWriter(out, agent.curr_step, keep=args.snapshot_keep) as w:
            save_torch(w.dir / "state.pt", state)
            agent.memory.save(w.dir)
            w.commit({"algo": "baseline_ddqn", "run_name": run_name, "config_hash": traj_hash,
                      "git": summary["git"].get("commit"), "next_episode": next_episode,
                      "created_at": utc_now()})
        snap_info["written"].append({"step": agent.curr_step, "episode": next_episode,
                                     "seconds": round(w.seconds, 2), "mb": round(w.bytes / 2**20, 1)})
        snap_info["written"] = snap_info["written"][-50:]
        snap_info["wall_time_s"] = round(snap_info["wall_time_s"] + w.seconds, 2)
        print(f"[snapshot] step {agent.curr_step} (next episode {next_episode}): {w.bytes / 2**20:.0f} MB "
              f"in {w.seconds:.1f} s -> {w.final}", flush=True)

    next_snap = (agent.curr_step // args.snapshot_every + 1) * args.snapshot_every if args.snapshot_every else None
    stop_pending = False  # snapshots on: STOP seen mid-episode, the episode runs to its end, then snapshot + stop
    try:
        if starts is None:
            if mode == "resume":
                state, info = env.reset(seed=episode_reset_seed(args.seed, start_episode))
            else:
                state, info = env.reset(seed=args.seed)
        for episode in range(start_episode, args.episodes):
            if starts is not None:  # stage 6: the evaluator's random start, seeded by (seed, episode)
                state, info, k, redraws = starts.reset(episode)
                totals["train_start_steps"] += k
                totals["train_start_redraws"] += redraws
            elif episode > start_episode:
                state, info = env.reset()
            if sticky is not None:
                sticky.begin(episode)
            ep_return, ep_len, max_x, flag = 0.0, 0, int(info.get("x_pos", 0)), False
            tracker.begin(info)
            if meter:
                meter.begin(info)
            agent.pop_learn_stats()  # the episode's loss/q sums start at zero (no-op, no sync, normally)
            end_reason = None
            while True:
                action = agent.act(state)
                executed = action if sticky is None else sticky(action)  # stage 6: replay keeps `action`
                next_state, reward, terminated, truncated, info = env.step(executed)
                tracker.step(executed, info)
                agent.cache(state, next_state, action, reward, terminated)
                if meter:
                    agent.cache_parts(*meter.step(info))
                agent.learn()  # loss and q are summed on the device, read once per episode (A7)
                ep_return += reward
                ep_len += 1
                max_x = max(max_x, int(info.get("x_pos", 0)))
                flag = flag or bool(info.get("flag_get", False))
                state = next_state
                if args.save_every and agent.curr_step % args.save_every == 0:
                    torch.save(agent.checkpoint(), out / f"checkpoint_step{agent.curr_step}.pt")
                if evaluator and evaluator.due(agent.curr_step):
                    if evaluator.run(train_episode=episode):  # STOP during evaluation
                        end_reason, status, stop_reason = "stop_file", "stopped", "stop_file"
                        break
                    progress_summary()
                # episode end (tutorial: `done or info["flag_get"]`)
                if terminated:
                    end_reason = "flag" if flag else "terminated"
                elif truncated:
                    end_reason = "truncated"
                elif flag:
                    end_reason = "flag"
                elif args.max_steps_per_episode and ep_len >= args.max_steps_per_episode:
                    end_reason = "max_steps"
                elif args.total_steps and agent.curr_step >= args.total_steps:
                    end_reason, stop_reason = "total_steps", "total_steps"
                elif not stop_pending and agent.curr_step % args.stop_check_every == 0 and stop_file.exists():
                    if args.snapshot_every:  # drain: finish this episode (seconds), then snapshot at its end
                        stop_pending = True
                        print(f"[baseline_ddqn] STOP seen at step {agent.curr_step}: finishing episode {episode} "
                              f"for a snapshot at its end", flush=True)
                    else:
                        end_reason, status, stop_reason = "stop_file", "stopped", "stop_file"
                if end_reason:
                    break

            mean_loss, mean_q = agent.pop_learn_stats()  # one device->host sync per episode
            row = {
                "episode": episode, "steps": agent.curr_step, "return": round(ep_return, 4),
                "length": ep_len, "max_x": max_x, "flag_get": int(flag),
                "epsilon": f"{agent.exploration_rate:.6f}",
                "mean_loss": _fmt(mean_loss),
                "mean_q": _fmt(mean_q),
                "wall_time": f"{time.perf_counter() - t_start:.2f}", "end_reason": end_reason,
                **tracker.stats(ep_return, max_x=max_x, flag_get=flag, end_reason=end_reason, length=ep_len),
            }
            writer.writerow(row)
            episode_rows.append(row)
            metrics_f.flush()
            totals["episodes"] += 1
            totals["flag_gets"] += int(flag)
            if sticky is not None:
                totals["sticky_repeats"] += sticky.repeats
                sticky.repeats = 0
            if flag and totals["first_flag_step"] is None:
                totals["first_flag_step"] = agent.curr_step
            totals["best_return"] = max(ep_return, totals["best_return"] if totals["best_return"] is not None else -1e9)
            totals["best_max_x"] = max(max_x, totals["best_max_x"] or 0)
            if args.print_every and (episode % args.print_every == 0 or end_reason in ("stop_file", "total_steps")):
                print(f"ep {episode:4d} | steps {agent.curr_step:7d} | return {ep_return:8.2f} | len {ep_len:5d} "
                      f"| max_x {max_x:5d} | flag {int(flag)} | eps {agent.exploration_rate:.4f} "
                      f"| loss {row['mean_loss'] or '-':>9} | q {row['mean_q'] or '-':>9} "
                      f"| updates {agent.n_updates} | {row['wall_time']} s | {end_reason}"
                      + (f" | default return {row['default_return']:.2f}" if variant != "default" else ""),
                      flush=True)
            if end_reason in ("stop_file", "total_steps"):
                break
            if args.total_steps and agent.curr_step >= args.total_steps:  # budget hit on an episode end
                stop_reason = "total_steps"
                break
            if stop_pending or stop_file.exists():  # also between episodes
                status, stop_reason = "stopped", "stop_file"
                if args.snapshot_every:  # an episode boundary: save so a resume loses nothing
                    take_snapshot(episode + 1)
                break
            if next_snap is not None and agent.curr_step >= next_snap and episode + 1 < args.episodes:
                take_snapshot(episode + 1)  # the first episode boundary at or after each multiple of N
                next_snap = (agent.curr_step // args.snapshot_every + 1) * args.snapshot_every
        # final evaluation point, unless the last one was at this very step or the run was stopped
        if evaluator and status != "stopped" and evaluator.last_step != agent.curr_step:
            if evaluator.run(train_episode=totals["episodes"] - 1):
                status, stop_reason = "stopped", "stop_file"
    except BaseException as exc:  # record, then re-raise (non-zero exit)
        status, stop_reason = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metrics_f.close()
        env.close()
        if evaluator:
            evaluator.close()
        wall = time.perf_counter() - t_start
        if status != "failed":
            torch.save(agent.checkpoint(), out / "checkpoint_final.pt")
        eval_wall = evaluator.wall_time_s if evaluator else 0.0
        if agent.augment is not None:
            totals["aug_batches"] = agent.augment.calls
        totals.update(steps=agent.curr_step, updates=agent.n_updates, target_syncs=agent.n_syncs,
                      final_epsilon=agent.exploration_rate, wall_time_s=round(wall, 2),
                      steps_per_s=round(agent.curr_step / wall, 1) if wall > 0 else None,
                      buffer_size=len(agent.memory))
        if evaluator:  # training-only speed, without the time spent in evaluation
            train_wall = wall - eval_wall
            totals.update(eval_wall_time_s=round(eval_wall, 2), eval_steps=evaluator.steps,
                          train_steps_per_s=round(agent.curr_step / train_wall, 1) if train_wall > 0 else None)
        summary.update(status=status, stop_reason=stop_reason, totals=totals, finished_at=utc_now(),
                       files=sorted({p.name for p in out.iterdir() if p.is_file() and not p.name.startswith(".")}
                                    | {"summary.json"}))
        if evaluator:
            summary["eval"] = evaluator.summary()
        summary["hacking"] = flag_run(episode_rows, shaping_config=shaping_cfg)
        if device.type == "cuda":
            summary["device"]["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        write_summary(out, summary)
        # only after summary.json says finished: a kill before this line still has the snapshot to resume
        if status == "finished" and not args.keep_snapshot and (out / "snapshot").exists():
            remove_snapshots(out)  # GBs (replay buffer); the run is complete
        print(f"[baseline_ddqn] {status} ({stop_reason}): {totals['episodes']} episodes, "
              f"{agent.curr_step} steps, {agent.n_updates} updates, {wall:.1f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
