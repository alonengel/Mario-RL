"""Train stage-2 PPO (Stable-Baselines3) on the DDQN baseline's env, with periodic evaluation.

    python -m ppo_sb3.train --out <dir> [--total-steps 1000000] [--n-envs 8] [--seed 0]
        [--eval-every 50000] [--device auto|cpu|cuda] [--fast-layers] [--fused-adam] ...
        (python -m ppo_sb3.train --help for all flags)

For the compute node (no `-m` allowed) use the wrapper script:
    python public/project/scripts/train_ppo.py --out {out} --seed 0

Setup (public/stages/stage-2-dqn-vs-ppo/README.md):
- env: n_envs x baseline_ddqn.env.make_env (2 actions, skip 4, (4, 84, 84) uint8) in a
  SubprocVecEnv (spawn on Windows) + VecMonitor. Env i of training seed s is reset with seed
  s*100 + i. Each worker uses 1 torch thread (the env resizes frames with torch; without the cap
  every worker would start one thread per core).
- perf flags (baruh/perf/PLAN.md; all off by default = unchanged runs): --torch-threads N (main
  process), --fast-cores (main process and every worker, Windows only), --resize-backend cv2
  (a SEPARATE config: different pixels). Recorded in summary.json config.cpu / config.env.
  With cv2 the env itself no longer needs torch, but SB3 workers still import it: the spawned
  worker unpickles SB3's _worker (stable_baselines3.common.vec_env.subproc_vec_env), which runs
  stable_baselines3/__init__.py (A2C, PPO, ... -> torch), and it also re-imports this module's
  __main__ (torch + SB3 at the top). Verified with an env_method probe: torch is in sys.modules
  before the env factory runs. So cv2 saves the resize CPU time in each worker, not the ~1.7 GB
  commit of torch per worker; that needs a non-SB3 vector env (gymnasium AsyncVectorEnv workers
  with cv2 were checked torch-free).
- policy: SB3 ActorCriticCnnPolicy with the tutorial CNN as the shared features extractor
  (ppo_sb3.features), net_arch=[] (heads directly on the 512 features), normalize_images=True
  (SB3 divides by 255 once; the extractor does not). The obs is channel-first, so SB3 does not
  add a VecTransposeImage (asserted below).
- PPO: n_steps 128, batch 256, n_epochs 4, lr 2.5e-4 linearly to 0, clip 0.1, ent 0.01, vf 0.5,
  max_grad_norm 0.5, gamma 0.99, gae_lambda 0.95. Every value is a flag.
- reward: the 9.1.0 default (per step up to +-15), unscaled by default. rl-zoo's Atari settings
  assume clipped rewards (+-1); --reward-scale s (e.g. 1/15) scales what the learner sees, as an
  opt-in variant for the team to decide on (the GTX 1080 pilot showed value losses in the
  thousands and one policy collapse at the default scale). Logged returns stay unscaled.
- reward variant (stage 3): --reward {default,shaped} [--shaping-config PATH] [--shaping KEY=VALUE]
  (shaping.cli). Every worker env (and the evaluation env) is shaping.rewards.make_shaped_env for
  that variant, the same builder baseline_ddqn.train uses; --reward default is a passthrough,
  step-for-step identical to make_env (shaping.selfcheck), so stage-2 runs are unchanged. Default
  run name ppo_basic_<level>_s<seed> (default) / ppo_shaped_<level>_s<seed> (shaped).
  metrics.csv and eval.csv get mario_common.episode_stats.EPISODE_STAT_COLUMNS appended:
  default_return (the 9.1.0 reward, every variant), shaped_return + terms (shaped only),
  stall_frac, stall_tail, jump_frac, time_left, score_gain, coins_gain, hack_flags; "return"
  stays the (unscaled) reward the agent trained on. summary.json: config.reward (variant + full
  ShapingConfig) and "hacking" (mario_common.hacking.flag_run over the training episodes).
- stage 6, "why PPO collapses" (public/stages/stage-6-novelty/README.md; all off by default = unchanged
  runs, and novelty args at their default are left out of the resume config hash):
  --normalize-reward: SB3 VecNormalize(norm_obs=False, norm_reward=True, gamma=--gamma) above
  VecMonitor and --reward-scale (logged returns stay raw); its running statistics (ret_rms and the
  per-env discounted returns) are saved next to every checkpoint (checkpoint_*.vecnormalize.pkl,
  SB3's VecNormalize.save) and in snapshots. Evaluation always uses the raw env (no VecNormalize:
  norm_obs is off, so the policy needs no statistics).
  --no-normalize-advantage: SB3 PPO(normalize_advantage=False). --clip-range-vf X: SB3 clip_range_vf
  (value-function clipping, in the units of the reward the learner sees; default None = off).
  summary.json config.ppo_novelty.
- several training levels (course L10 multi-task / generalisation; off by default = unchanged runs,
  and left out of the resume config hash while unset): --train-levels 1-1,2-1,3-1,4-1 makes training
  env i play level train_levels[i % len] (so 8 envs on 4 levels = 2 envs each, the same envs every
  rollout); --level stays the evaluation level (and the default run name). summary.json
  config.env.train_env_levels lists the level of every training env; metrics.csv's env_id says
  which env an episode came from. The stage-4 test (eval_generalization.py) is unchanged.
- stage 7, B2 (state_encoder; off by default = unchanged runs, left out of the resume config hash while
  unset): --encoder PATH replaces the tutorial CNN by a pretrained, always frozen encoder (4, 84, 84) -> 32
  numbers, followed by a trained MLP 256-256 and the two heads. The env, rewards and evaluation do not
  change. The encoder is stored inside every checkpoint and snapshot (evaluation needs no encoder file;
  --resume does, and checks that it is the same one). summary.json config.encoder: path, kind, SHA256,
  and at the end whether its weights are still the ones that were loaded. The encoders were trained on
  extra experience the pixel runs did not have (state_encoder/__init__.py): report it.
- --init-from PATH: start from a checkpoint's policy weights, fresh optimizer (mario_common.init_from).
- budget: --total-steps counts agent steps summed over all envs (SB3's num_timesteps). SB3 always
  finishes the current rollout, so a run ends at the first multiple of n_envs*n_steps >= budget
  (100,000 -> 100,352 with 8 envs); summary.json records the exact number.

Follows the node rules (alon/compute/listener-spec-proposed.md), via mario_common.run_io:
- writes ONLY under --out (default: env MARIO_OUT):
    metrics.csv   one row per finished training episode (any env), flushed as it goes
    eval.csv      one row per evaluation episode, with the training step of the evaluation point
    progress.csv  SB3's own per-update log (losses, entropy, approx_kl, clip_fraction, fps)
    summary.json  config, versions, git, throughput, every eval aggregate, the final number;
                  rewritten after each eval point and at the end ("status" says how it ended)
    checkpoint_step<N>.zip at each eval point but the last (--checkpoints eval), checkpoint_final.zip
- a file named STOP in the output folder ends the run cleanly (checked every --stop-check-every
  vector steps, and inside evaluation): checkpoint saved, summary written, exit 0
- no network, no shell, no pip; only Python's own worker processes (SubprocVecEnv)
"""
from __future__ import annotations

import argparse
import functools
import os
import platform
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, Logger, configure
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv, VecEnvWrapper, VecMonitor,
                                              VecNormalize, VecTransposeImage, is_vecenv_wrapped)

from baseline_ddqn.env import ACTIONS
from mario_common import (EVAL_COLUMNS, MetricsWriter, aggregate, evaluate, git_commit, resolve_out,
                          set_seeds, should_stop, utc_now, versions, write_summary)
from mario_common.cpu import keep_on_fast_cores, set_torch_threads
from mario_common.episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from mario_common.hacking import flag_run
from mario_common.init_from import describe as describe_init, init_ppo
from mario_common.snapshot import (RESUME_ARG_KEYS, SnapshotWriter, add_snapshot_args, capture_rng, check_config,
                                   clear_stale_logs,
                                   check_snapshot_args, config_hash, decide_resume, load_torch, read_manifest,
                                   remove_snapshots, restore_rng, save_torch, trajectory_config, truncate_logs)
from object_grid.grid import OBS_TYPES, describe_grid
from shaping.cli import add_reward_args, resolve_reward_args, reward_summary
from shaping.rewards import make_shaped_env
from state_encoder.models import file_sha256

from .fast_cnn import FastTutorialCNN
from .features import FrozenEncoderMLP, GridCNN, TutorialCNN

METRIC_COLUMNS = ["episode", "global_step", "env_id", "return", "length", "max_x", "flag_get",
                  "end_reason", "wall_time",
                  *EPISODE_STAT_COLUMNS]  # stage 3, appended (the stage-2 columns keep their place)
EVAL_FILE_COLUMNS = ["train_step"] + EVAL_COLUMNS
FINAL_EVAL_POINTS = 3  # final number = pooled aggregate of the last 3 eval points (README, PROPOSAL)


# --- helpers -----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ppo_sb3.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"),
                   help="output folder (default: env MARIO_OUT). Everything is written here.")
    p.add_argument("--run-name", default=None,
                   help="default: ppo_basic_<level>_s<seed> (--reward default) / ppo_shaped_<level>_s<seed>")
    p.add_argument("--total-steps", type=int, default=1_000_000,
                   help="agent steps summed over all envs (SB3 total_timesteps)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1")
    p.add_argument("--train-levels", default=None,
                   help="comma-separated world-stages for the TRAINING envs, env i gets entry i mod len "
                        "(e.g. 1-1,2-1,3-1,4-1); default: all train on --level. Evaluation stays on --level")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-backend", choices=["cpu", "nesle"], default="cpu",
                   help="where the game runs in TRAINING: cpu = nes-py worker processes (default); nesle = all envs on the "
                        "GPU (gpu_env.nesle_vec; pixels only). Evaluation always uses nes-py")
    p.add_argument("--nesle-state-dir", default=None,
                   help="folder for the per-level NeSLE reset states (default: <out>/../nesle-states)")
    p.add_argument("--vec-env", choices=["subproc", "dummy"], default="subproc",
                   help="subproc = one process per env (default); dummy = all in this process (debug)")
    p.add_argument("--worker-threads", type=int, default=1, help="torch threads per env worker")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda if available (cuda also means ROCm/HIP builds), else cpu")
    p.add_argument("--fast-layers", action="store_true",
                   help="BlockConv instead of the strided convs (faster on AMD/ROCm; Alon)")
    p.add_argument("--fused-adam", action="store_true", help="torch.optim.Adam(fused=True) on GPU")
    p.add_argument("--obs-type", choices=OBS_TYPES, default="pixels",
                   help="pixels = (4, 84, 84) frames (default); grid = (4, 13, 16) object grids read from RAM "
                        "(object_grid, stage 7), with a small CNN on the one-hot classes. Evaluation uses the same")
    p.add_argument("--resize-backend", choices=["torch", "cv2"], default="torch",
                   help="torch = default (bilinear antialias, the stage-1/2 pixels); cv2 = gymnasium "
                        "ResizeObservation (INTER_AREA): faster, slightly different pixels, a SEPARATE "
                        "config (never compare with or resume from torch-resize runs)")
    # CPU placement (perf PLAN A1/A2; both off by default = unchanged runs)
    p.add_argument("--torch-threads", type=int, default=0,
                   help="torch.set_num_threads(N) in the MAIN (learner) process (0 = torch default); "
                        "workers use --worker-threads")
    p.add_argument("--fast-cores", action="store_true",
                   help="Windows: opt the main process AND every env worker out of power throttling, so "
                        "they are not moved to the E-cores (mario_common.cpu; no-op elsewhere)")
    # PPO hyperparameters (README section 2), all overridable
    p.add_argument("--n-steps", type=int, default=128, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-schedule", choices=["linear", "constant"], default="linear",
                   help="linear = lr -> 0 over the budget")
    p.add_argument("--clip-range", type=float, default=0.1)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="multiply the reward the LEARNER sees (1.0 = the default reward, the stage-2 "
                        "protocol). metrics.csv and eval.csv always log the unscaled reward")
    add_reward_args(p)  # --reward, --shaping-config, --shaping (stage 3)
    # stage 6, "why PPO collapses" (all off by default = unchanged runs)
    g = p.add_argument_group("stage 6: PPO stability (training only; evaluation uses the raw env)")
    g.add_argument("--normalize-reward", action="store_true",
                   help="SB3 VecNormalize(norm_obs=False, norm_reward=True, gamma=--gamma) on the training envs")
    g.add_argument("--no-normalize-advantage", dest="normalize_advantage", action="store_false",
                   help="SB3 PPO normalize_advantage=False (default: True, SB3's default)")
    g.add_argument("--clip-range-vf", type=float, default=None,
                   help="SB3 PPO clip_range_vf (value clipping; default None = off)")
    g = p.add_argument_group("stage 7: frozen state encoder")
    g.add_argument("--encoder", default=None, metavar="PATH",
                   help="encoder file (scripts/train_encoder.py): PPO learns from its frozen 32-number code "
                        "instead of the CNN's features (default: off)")
    p.add_argument("--init-from", default=None, metavar="PATH",
                   help="start from the policy weights in this PPO checkpoint, with a fresh optimizer "
                        "(mario_common.init_from; default: off)")
    # evaluation (README section 3, via mario_common.evaluate)
    p.add_argument("--eval-every", type=int, default=50_000, help="agent steps between eval points (0 = off)")
    p.add_argument("--eval-at-start", action="store_true", help="also evaluate the untrained policy")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--eval-eps", type=float, default=0.05)
    p.add_argument("--eval-start-max", type=int, default=30)
    p.add_argument("--eval-start-mode", choices=["mixed", "actions", "noop"], default="mixed")
    p.add_argument("--eval-max-steps", type=int, default=2000, help="cap per evaluation episode")
    # bookkeeping
    p.add_argument("--checkpoints", choices=["eval", "final", "none"], default="eval",
                   help="eval = checkpoint_step<N>.zip at every eval point (but the last) + "
                        "checkpoint_final.zip; final = only checkpoint_final.zip; none = no checkpoints "
                        "(scaling probes)")
    p.add_argument("--stop-check-every", type=int, default=16,
                   help="look for <out>/STOP every N vector steps (N * n_envs agent steps)")
    p.add_argument("--print-every", type=int, default=10, help="print a line every N rollouts (0 = off)")
    p.add_argument("--deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms(True) (slower; for exact reruns)")
    add_snapshot_args(p, unit="agent steps (taken at the first rollout boundary at or after each multiple; "
                              "25000 is a good value)")
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    check_snapshot_args(p, a)
    if a.n_envs < 1 or a.n_steps < 1:
        p.error("--n-envs and --n-steps must be >= 1")
    if (a.n_envs * a.n_steps) % a.batch_size:
        print(f"[ppo_sb3] warning: n_envs*n_steps = {a.n_envs * a.n_steps} is not a multiple of "
              f"batch_size {a.batch_size}; SB3 will use a smaller last minibatch", flush=True)
    if a.encoder is not None:
        if not Path(a.encoder).is_file():
            p.error(f"--encoder: no such file: {a.encoder}")
        if a.fast_layers:
            p.error("--fast-layers does not apply with --encoder (the convs are frozen, plain layers)")
        if a.obs_type != "pixels":
            p.error(f"--encoder takes pixels; it cannot be used with --obs-type {a.obs_type}")
    if a.env_backend == "nesle" and (a.obs_type != "pixels" or a.encoder is not None or a.reward != "default"):
        p.error("--env-backend nesle supports pixels, the default reward and no encoder only")
    if a.init_from is not None and not Path(a.init_from).is_file():
        p.error(f"--init-from: no such file: {a.init_from}")
    if a.init_from is not None and a.encoder is not None:
        p.error("--init-from cannot be used with --encoder (it would replace the frozen encoder)")
    if a.clip_range_vf is not None and a.clip_range_vf <= 0:
        p.error("--clip-range-vf must be > 0")
    if a.train_levels is not None:
        levels = [x.strip() for x in a.train_levels.split(",")]
        if not levels or any(not (len(x) == 3 and x[0] in "12345678" and x[1] == "-" and x[2] in "1234")
                             for x in levels):
            p.error(f"--train-levels must be world-stage pairs like 1-1,2-1 (worlds 1-8, stages 1-4), got "
                    f"{a.train_levels!r}")
        a.train_levels = ",".join(levels)
    resolve_reward_args(a, p)  # validates the reward flags now; main() builds the config again
    if a.run_name is None:
        kind = ("" if a.obs_type == "pixels" else a.obs_type + "_") + ("basic" if a.reward == "default" else "shaped")
        a.run_name = f"ppo_{kind}_{a.level}_s{a.seed}"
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
    return info


def make_worker_env(level: str, seed: int, resize_backend: str, torch_threads: int,
                    variant: str = "default", shaping_config=None, fast_cores: bool = False,
                    replay_rank: int | None = None, obs_type: str = "pixels"):
    """Env factory run inside each worker process (module-level, so it pickles for spawn).

    shaping.rewards.make_shaped_env: with variant "default" a passthrough, identical to make_env.
    fast_cores (--fast-cores): each worker opts itself out of Windows power throttling too.
    replay_rank (snapshots on): wrap in ActionReplay, a pure passthrough that can rebuild the
    worker's in-flight episode on resume.
    """
    if fast_cores:
        keep_on_fast_cores()
    torch.set_num_threads(torch_threads)
    env = make_shaped_env(level=level, variant=variant, config=shaping_config, seed=seed,
                          resize_backend=resize_backend, obs_type=obs_type)
    return env if replay_rank is None else ActionReplay(env, replay_rank)


class ActionReplay(gym.Wrapper):
    """Passthrough wrapper (reset/step untouched) with one extra method for resume.

    The NES emulator is deterministic and gym-super-mario-bros ignores the reset seed, so the env
    state in the middle of an episode is a pure function of the actions taken since its reset.
    replay_episode(all_actions) resets and re-plays all_actions[rank], which rebuilds the emulator,
    the frame stack, the frame-skip and the reward wrapper's running sums exactly. It is called
    on every worker at once through VecEnv.env_method (parallel), and returns the observation.
    """

    def __init__(self, env: gym.Env, rank: int) -> None:
        super().__init__(env)
        self.rank = int(rank)

    def replay_episode(self, all_actions):
        actions = all_actions[self.rank]
        obs, _ = self.env.reset()
        for k, a in enumerate(actions):
            obs, _, terminated, truncated, _ = self.env.step(int(a))
            if terminated or truncated:
                raise RuntimeError(f"env {self.rank}: replayed episode ended at action {k + 1}/{len(actions)}")
        return obs


class _ResumedPPO(PPO):
    """PPO whose progress.csv time/iterations continues after a resume (learn() counts from 1 again)."""

    _mario_iteration_offset = 0

    def dump_logs(self, iteration: int = 0) -> None:
        super().dump_logs(iteration + self._mario_iteration_offset if iteration > 0 else 0)


def _find_vec_monitor(venv) -> VecMonitor:
    v = venv
    while not isinstance(v, VecMonitor):
        v = v.venv
    return v


class _ResumedCSVOutputFormat(CSVOutputFormat):
    """SB3's progress.csv writer, started from the text the file had at the snapshot.

    SB3 rewrites the whole file when a new key appears (a wider header), so progress.csv is
    restored from a copy of its text in the snapshot, not by byte truncation.
    """

    def __init__(self, filename: str, text: str) -> None:  # noqa: D107 (no super().__init__: it truncates)
        self.file = open(filename, "w+")
        self.file.write(text)
        self.file.flush()
        self.keys = text.splitlines()[0].split(",") if text.strip() else []
        self.separator = ","
        self.quotechar = '"'


class VecScaleReward(VecEnvWrapper):
    """Multiply rewards by a constant (sits above VecMonitor, so the logged returns stay unscaled)."""

    def __init__(self, venv, scale: float) -> None:
        super().__init__(venv)
        self.scale = float(scale)

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        return obs, rewards * self.scale, dones, infos


def train_env_levels(args) -> list[str]:
    """Level of every training env: --train-levels entry i mod len, or --level for all (default)."""
    levels = args.train_levels.split(",") if getattr(args, "train_levels", None) else [args.level]
    return [levels[i % len(levels)] for i in range(args.n_envs)]


def build_vec_env(args, variant: str = "default", shaping_config=None, replayable: bool = False):
    """n_envs copies of make_env, env i seeded seed*100 + i (action space now, reset via .seed())."""
    if getattr(args, "env_backend", "cpu") == "nesle":
        from gpu_env.nesle_vec import NesleVecEnv

        unique = list(dict.fromkeys(train_env_levels(args)))
        state_dir = args.nesle_state_dir or str(Path(args.out).resolve().parent / "nesle-states")
        venv = NesleVecEnv(unique, args.n_envs, ACTIONS, state_dir, device="cuda")
        venv = VecMonitor(venv)
        if args.reward_scale != 1.0:
            venv = VecScaleReward(venv, args.reward_scale)
        if getattr(args, "normalize_reward", False):
            venv = VecNormalize(venv, training=True, norm_obs=False, norm_reward=True, gamma=args.gamma)
        return venv
    base = args.seed * 100
    levels = train_env_levels(args)
    fns = [functools.partial(make_worker_env, levels[i], base + i, args.resize_backend, args.worker_threads,
                             variant, shaping_config, args.fast_cores,
                             **({"replay_rank": i} if replayable else {}),
                             **({"obs_type": args.obs_type} if getattr(args, "obs_type", "pixels") != "pixels" else {}))
           for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.vec_env == "subproc" else DummyVecEnv(fns)
    venv = VecMonitor(venv)  # adds info["episode"] = {r, l, t} (unscaled) at every episode end
    if args.reward_scale != 1.0:
        venv = VecScaleReward(venv, args.reward_scale)
    if getattr(args, "normalize_reward", False):  # stage 6: on top, so it sees the scaled reward
        venv = VecNormalize(venv, training=True, norm_obs=False, norm_reward=True, gamma=args.gamma)
    return venv


def find_vec_normalize(venv) -> VecNormalize | None:
    v = venv
    while v is not None:
        if isinstance(v, VecNormalize):
            return v
        v = getattr(v, "venv", None)
    return None


def vec_normalize_state(vn: VecNormalize) -> dict:
    """Everything VecNormalize needs to continue bit for bit (snapshot; reward side only)."""
    return {"ret_rms": {"mean": np.array(vn.ret_rms.mean), "var": np.array(vn.ret_rms.var),
                        "count": vn.ret_rms.count},
            "returns": np.array(vn.returns), "old_reward": np.array(vn.old_reward),
            "training": vn.training, "gamma": vn.gamma, "epsilon": vn.epsilon, "clip_reward": vn.clip_reward}


def load_vec_normalize_state(vn: VecNormalize, st: dict) -> None:
    if (st["gamma"], st["epsilon"], st["clip_reward"]) != (vn.gamma, vn.epsilon, vn.clip_reward):
        raise SystemExit(f"[ppo_sb3] VecNormalize settings differ from the snapshot: {st}")
    vn.ret_rms.mean, vn.ret_rms.var, vn.ret_rms.count = (np.array(st["ret_rms"]["mean"]),
                                                         np.array(st["ret_rms"]["var"]), st["ret_rms"]["count"])
    vn.returns, vn.old_reward, vn.training = np.array(st["returns"]), np.array(st["old_reward"]), st["training"]


def save_ppo_checkpoint(model, path: Path) -> None:
    """model.save(path) plus, with --normalize-reward, the VecNormalize statistics next to it."""
    model.save(path)
    vn = find_vec_normalize(model.get_env())
    if vn is not None:
        vn.save(str(path.with_suffix(".vecnormalize.pkl")))


# --- the callback: per-episode metrics, periodic evaluation, STOP --------------------------
class MarioCallback(BaseCallback):
    """Logs every finished training episode, runs the eval points, and ends training on STOP."""

    def __init__(self, args, out: Path, metrics: MetricsWriter, evals: MetricsWriter, t_start: float,
                 on_eval=None, variant: str = "default", shaping_config=None) -> None:
        super().__init__(verbose=0)
        self.variant, self.shaping_config = variant, shaping_config
        self.trackers: list[EpisodeTracker] = []
        self.rows: list[dict] = []  # every logged training episode, for mario_common.hacking.flag_run
        self.args, self.out, self.metrics, self.evals = args, out, metrics, evals
        self.t_start, self.on_eval = t_start, on_eval
        self.stopped = False
        self.episodes = 0
        self.flag_gets = 0
        self.first_flag_step = None
        self.best_max_x = 0
        self.recent = deque(maxlen=100)  # (return, max_x, default_return) of the last 100 training episodes
        self.rollouts = 0
        self.eval_points: list[dict] = []  # {"train_step", "aggregate", "rows", ...}
        self.eval_time_s = 0.0
        self.next_eval = args.eval_every if args.eval_every > 0 else None
        self._max_x = None
        # snapshot / resume (inert unless main() sets them)
        self.snapshot_fn = None          # called at every rollout start (after the previous train())
        self.stop_pending = False        # STOP seen with snapshots on: drain to the next rollout start
        self.track_actions = False       # keep each env's actions since its last reset (ActionReplay)
        self.ep_actions: list[list[int]] = []
        self.pending_restore: dict | None = None  # per-env episode state to put back at training start

    # SB3 hooks
    def _on_training_start(self) -> None:
        self._max_x = np.zeros(self.training_env.num_envs, dtype=np.int64)
        # SB3 does not hand the reset info to callbacks: trackers start without it (episode_stats)
        self.trackers = [EpisodeTracker(shaping_config=self.shaping_config)
                         for _ in range(self.training_env.num_envs)]
        self.ep_actions = [[] for _ in range(self.training_env.num_envs)]
        if self.pending_restore is not None:  # resumed with the in-flight episodes replayed
            self._max_x = self.pending_restore["max_x"]
            self.trackers = self.pending_restore["trackers"]
            self.ep_actions = self.pending_restore["ep_actions"]
            self.pending_restore = None

    def _on_rollout_start(self) -> None:
        if self.snapshot_fn is None:
            return
        if self.stop_pending and not self.stopped:  # drained to a rollout boundary: snapshot, then stop
            self.snapshot_fn(force=True)
            self.stopped = True  # the first _on_step of this rollout ends learn()
        else:
            self.snapshot_fn()

    def _on_step(self) -> bool:
        infos, dones = self.locals["infos"], self.locals["dones"]
        actions = np.asarray(self.locals["actions"]).reshape(len(infos), -1)[:, 0]
        for i, info in enumerate(infos):
            x = info.get("x_pos")
            if x is not None:
                self._max_x[i] = max(self._max_x[i], int(x))
            self.trackers[i].step(int(actions[i]), info)  # on done: the episode's last info (SB3 auto-reset)
            if self.track_actions:
                if dones[i]:
                    self.ep_actions[i] = []  # the env auto-reset: its new episode has no actions yet
                else:
                    self.ep_actions[i].append(int(actions[i]))
            if dones[i]:
                self._log_episode(i, info)
        if not self.stop_pending and self.n_calls % self.args.stop_check_every == 0 and should_stop(self.out):
            if self.snapshot_fn is not None and not self.stopped:
                # snapshots on: finish this rollout + its update, snapshot at the next rollout start, stop
                self.stop_pending = True
                print(f"[ppo_sb3] STOP seen at step {self.num_timesteps}: finishing the rollout for a snapshot",
                      flush=True)
            else:
                self.stopped = True
        return not self.stopped

    def _on_rollout_end(self) -> None:
        self.rollouts += 1
        if self.args.print_every and self.rollouts % self.args.print_every == 0:
            self._print_progress()
        if self.next_eval is not None and not self.stopped and self.num_timesteps >= self.next_eval:
            # the last rollout's point gets no step checkpoint: checkpoint_final.zip is the same model
            self.run_eval(self.num_timesteps, save_checkpoint=self.num_timesteps < self.args.total_steps)
            self.next_eval = (self.num_timesteps // self.args.eval_every + 1) * self.args.eval_every

    # helpers
    def _log_episode(self, env_id: int, info: dict) -> None:
        ep = info["episode"]  # from VecMonitor: r = return, l = length (agent steps)
        flag = bool(info.get("flag_get", False))
        if info.get("TimeLimit.truncated", False):
            end_reason = "truncated"
        else:
            end_reason = "flag" if flag else "terminated"
        max_x = int(self._max_x[env_id])
        tracker = self.trackers[env_id]
        row = {"episode": self.episodes, "global_step": self.num_timesteps, "env_id": env_id,
               "return": round(float(ep["r"]), 4), "length": int(ep["l"]), "max_x": max_x,
               "flag_get": int(flag), "end_reason": end_reason,
               "wall_time": f"{time.perf_counter() - self.t_start:.2f}",
               **tracker.stats(float(ep["r"]), max_x=max_x, flag_get=flag, end_reason=end_reason,
                               length=int(ep["l"]))}
        self.metrics.write(row)
        self.rows.append(row)
        tracker.begin()
        self.episodes += 1
        self.flag_gets += int(flag)
        if flag and self.first_flag_step is None:
            self.first_flag_step = self.num_timesteps
        self.best_max_x = max(self.best_max_x, max_x)
        self.recent.append((float(ep["r"]), max_x, float(row["default_return"])))
        self._max_x[env_id] = 0

    def _print_progress(self) -> None:
        wall = time.perf_counter() - self.t_start
        train_wall = max(wall - self.eval_time_s, 1e-9)
        r = np.mean([e[0] for e in self.recent]) if self.recent else float("nan")
        x = np.mean([e[1] for e in self.recent]) if self.recent else float("nan")
        d = np.mean([e[2] for e in self.recent]) if self.recent else float("nan")
        default = f" (default {d:7.1f})" if self.variant != "default" else ""
        print(f"step {self.num_timesteps:8d} | episodes {self.episodes:6d} | last-100 return {r:7.1f}{default} "
              f"max_x {x:6.1f} | best max_x {self.best_max_x:5d} | flags {self.flag_gets} "
              f"| {self.num_timesteps / train_wall:6.1f} steps/s (train) | {wall:7.1f} s", flush=True)

    def run_eval(self, train_step: int, save_checkpoint: bool = True) -> dict:
        """One eval point: mario_common.evaluate on the deterministic policy, rows -> eval.csv."""
        a, model = self.args, self.model
        t0 = time.perf_counter()

        def policy_fn(obs: np.ndarray) -> int:
            action, _ = model.predict(obs, deterministic=True)
            return int(action)

        res = evaluate(policy_fn, make_env_fn=functools.partial(make_shaped_env, level=a.level,
                                                                variant=self.variant,
                                                                config=self.shaping_config,
                                                                resize_backend=a.resize_backend,
                                                                obs_type=a.obs_type),
                       shaping_config=self.shaping_config,
                       episodes=a.eval_episodes, seed=a.eval_seed, eps=a.eval_eps,
                       random_start_max=a.eval_start_max, start_mode=a.eval_start_mode,
                       max_steps_per_episode=a.eval_max_steps, level=a.level,
                       stop_fn=lambda: should_stop(self.out))
        self.evals.write_many({"train_step": train_step, **row} for row in res["rows"])
        dt = time.perf_counter() - t0
        self.eval_time_s += dt
        point = {"train_step": train_step, "aggregate": res["aggregate"], "rows": res["rows"],
                 "eval_steps": res["steps"], "wall_time_s": round(dt, 2), "stopped": res["stopped"],
                 "protocol": res["protocol"]}
        self.eval_points.append(point)
        agg = res["aggregate"]
        print(f"[eval] step {train_step:8d} | max_x mean {agg.get('max_x_mean', float('nan')):7.1f} "
              f"median {agg.get('max_x_median', float('nan')):7.1f} max {agg.get('max_x_max', '-')} "
              f"| completion {agg.get('completion_rate', float('nan')):.2f} "
              f"| return {agg.get('return_mean', float('nan')):7.1f} "
              + (f"(default {agg.get('default_return_mean', float('nan')):7.1f}) " if self.variant != "default" else "")
              + f"| distinct {agg.get('distinct_episodes', '-')}/{agg.get('n_episodes', 0)} "
              f"| {res['steps']} steps in {dt:.1f} s", flush=True)
        if res["stopped"]:
            self.stopped = True
        if save_checkpoint and a.checkpoints == "eval" and not res["stopped"]:
            save_ppo_checkpoint(model, self.out / f"checkpoint_step{train_step}.zip")
        if self.on_eval is not None:
            self.on_eval()
        return point

    # snapshot / resume
    _STATE_KEYS = ("rows", "episodes", "flag_gets", "first_flag_step", "best_max_x", "rollouts", "eval_points",
                   "eval_time_s", "next_eval")

    def state_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in self._STATE_KEYS}, "recent": list(self.recent),
                "max_x": self._max_x.copy(), "trackers": self.trackers,
                "ep_actions": [list(a) for a in self.ep_actions]}

    def load_state_dict(self, state: dict, episodes_in_flight: bool) -> None:
        for k in self._STATE_KEYS:
            setattr(self, k, state[k])
        self.recent = deque(state["recent"], maxlen=self.recent.maxlen)
        if episodes_in_flight:
            self.pending_restore = {k: state[k] for k in ("max_x", "trackers", "ep_actions")}


def final_eval(points: list[dict], n_last: int = FINAL_EVAL_POINTS) -> dict | None:
    """Pooled aggregate of the last n complete eval points (the stage-2 final number, PROPOSAL)."""
    complete = [p for p in points if not p["stopped"]]
    if not complete:
        return None
    last = complete[-n_last:]
    rows = [r for p in last for r in p["rows"]]
    return {"points": [p["train_step"] for p in last], "aggregate": aggregate(rows)}


# --- main --------------------------------------------------------------------------------
# trajectory-irrelevant args: excluded from the resume config hash (mario_common.snapshot)
# (encoder, init_from: the path does not matter, the file's SHA256 does; main() adds it to the hash when set)
HASH_EXCLUDE = ("print_every", "stop_check_every", "checkpoints", "eval_at_start", "encoder", "init_from")
# stage-6 args and their defaults: left out of the resume hash while at the default, so a default
# run keeps the hash of the code before them (and can resume a snapshot written by it)
NOVELTY_DEFAULTS = {"normalize_reward": False, "normalize_advantage": True, "clip_range_vf": None,
                    "train_levels": None,  # + several training levels (L10), same rule
                    "init_from": None,     # + starting weights, same rule
                    "encoder": None,       # + stage 7's frozen encoder, same rule
                    "obs_type": "pixels"}  # + the stage-7 observation, same rule


def novelty_hash_exclude(args) -> tuple[str, ...]:
    return tuple(k for k, v in NOVELTY_DEFAULTS.items() if getattr(args, k) == v)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = resolve_out(args)
    # resume decision BEFORE anything is written (and before any RNG is touched)
    mode, snap_dir = decide_resume(out, args)
    if mode == "finished":
        print(f"[ppo_sb3] {out} is already finished (summary.json status 'finished'); nothing to do", flush=True)
        return 0
    if mode == "fresh":
        clear_stale_logs(out, ("metrics.csv", "eval.csv"))  # MetricsWriter appends; SB3 rewrites progress.csv
    snapshots_on = bool(args.snapshot_every) or mode == "resume"
    t_start = time.perf_counter()
    fast_cores = keep_on_fast_cores() if args.fast_cores else None
    torch_threads = set_torch_threads(args.torch_threads)
    set_seeds(args.seed, args.deterministic)
    device = pick_device(args.device)

    if args.obs_type == "grid" and args.fast_layers:  # record what runs: the grid net has no such variant
        print("[ppo_sb3] --fast-layers has no effect with --obs-type grid", flush=True)
        args.fast_layers = False
    grid = args.obs_type == "grid"
    variant, shaping_cfg = resolve_reward_args(args)
    venv = build_vec_env(args, variant, shaping_cfg, replayable=snapshots_on)
    extractor = GridCNN if grid else FastTutorialCNN if args.fast_layers else TutorialCNN
    if args.encoder is not None:
        extractor = FrozenEncoderMLP
    policy_kwargs = {"features_extractor_class": extractor, "net_arch": [], "normalize_images": not grid,
                     "share_features_extractor": True}
    if args.fused_adam:
        if device.type != "cuda":
            raise SystemExit("--fused-adam needs --device cuda")
        # SB3's own default for Adam is eps=1e-5; passing optimizer_kwargs replaces it, so repeat it
        policy_kwargs["optimizer_kwargs"] = {"eps": 1e-5, "fused": True}
    lr = LinearSchedule(args.lr, 0.0, 1.0) if args.lr_schedule == "linear" else args.lr
    # stage 6: only non-default values are passed (the defaults are SB3's own: True / None)
    novelty_kwargs = {}
    if not args.normalize_advantage:
        novelty_kwargs["normalize_advantage"] = False
    if args.clip_range_vf is not None:
        novelty_kwargs["clip_range_vf"] = args.clip_range_vf

    model = PPO("CnnPolicy", venv, **novelty_kwargs, learning_rate=lr, n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda,
                clip_range=args.clip_range, ent_coef=args.ent_coef, vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm, policy_kwargs=policy_kwargs, seed=args.seed,
                device=device, verbose=0)
    # PPO(seed=s) seeded env i with s + i, which overlaps between training seeds; re-seed so env i
    # of seed s starts from s*100 + i (applied at the first reset, inside learn()).
    model.get_env().seed(args.seed * 100)
    # Image handling (see ppo_sb3.features): channel-first, no transpose, /255 once in the policy.
    assert not is_vecenv_wrapped(model.get_env(), VecTransposeImage), "SB3 transposed a channel-first obs"
    # Object grid: class ids, never divided.
    expected = {"grid": (4, 13, 16), "color": (12, 84, 84)}.get(args.obs_type, (4, 84, 84))
    assert model.observation_space.shape == expected, model.observation_space
    assert model.policy.normalize_images is not grid and model.policy.action_net.in_features == \
        (512 if args.encoder is None else FrozenEncoderMLP.HIDDEN)
    if args.obs_type != "pixels":
        model.obs_type = args.obs_type  # model.save() stores attributes: the loaders read it (missing = pixels)
    encoder_info = None
    if args.encoder is not None:  # after construction: SB3 has initialised the trained layers by now
        fe = model.policy.features_extractor
        blob = fe.load_encoder(args.encoder)
        opt_ids = {id(t) for grp in model.policy.optimizer.param_groups for t in grp["params"]}
        assert not opt_ids & {id(t) for t in fe.code.buffers()} and not list(fe.code.parameters())
        encoder_info = {"path": str(Path(args.encoder).resolve()), "kind": blob["kind"],
                        "sha256": file_sha256(args.encoder), "weights_sha256": fe.encoder_sha256(),
                        "n_frozen": sum(t.numel() for t in fe.code.buffers()), "frozen": True,
                        "unchanged": None, "meta": blob["meta"]}
    init_info = describe_init(args.init_from) if args.init_from is not None else None
    if init_info and mode != "resume":  # a resume takes its weights from the snapshot
        try:
            init_ppo(model.policy, args.init_from)
        except SystemExit:
            venv.close()  # end the worker processes
            raise
    if mode != "resume":
        model.set_logger(configure(str(out), ["csv"]))  # SB3's per-update stats -> <out>/progress.csv

    n_params = sum(p.numel() for p in model.policy.parameters())
    summary = {
        "run_name": args.run_name,
        "algo": "ppo (stable-baselines3)",
        "status": "running",
        "started_at": utc_now(),
        "config": {"run": {k: v for k, v in vars(args).items() if k != "out" and k not in RESUME_ARG_KEYS},
                   "ppo": {"rollout_size": args.n_envs * args.n_steps, "lr_schedule": repr(lr),
                           "policy": "ActorCriticCnnPolicy", "features_extractor": extractor.__name__,
                           "net_arch": [], "normalize_images": not grid, "n_params": n_params},
                   "env": {"id": f"SuperMarioBros-{args.level}-v0", "actions": ACTIONS,
                           **(describe_grid() if grid else
                              {"skip": 4, "grayscale": True, "resize": 84, "stack": 4,
                               "resize_backend": args.resize_backend}),
                           **({"obs_type": "color", "grayscale": False, "resize_backend": "cv2 INTER_AREA"}
                              if args.obs_type == "color" else {}),
                           "reward": "gym-super-mario-bros 9.1.0 default" if variant == "default"
                           else "shaped (shaping.rewards.ShapedReward)",
                           "env_seeds": [args.seed * 100 + i for i in range(args.n_envs)],
                           # several training levels: only when set, so default summaries are unchanged
                           **({"train_env_levels": train_env_levels(args)} if args.train_levels else {})},
                   "reward": reward_summary(variant, shaping_cfg, args.shaping_config),
                   "ppo_novelty": {"normalize_reward": (
                       {"wrapper": "VecNormalize", "norm_obs": False, "norm_reward": True, "gamma": args.gamma,
                        "clip_reward": find_vec_normalize(venv).clip_reward, "above": "VecMonitor, VecScaleReward",
                        "evaluation": "raw env"} if args.normalize_reward else None),
                       "normalize_advantage": model.normalize_advantage,
                       "clip_range_vf": args.clip_range_vf},
                   # stage 7: only when set, so default summaries are unchanged
                   **({"encoder": encoder_info} if encoder_info else {}),
                   **({"init_from": init_info} if init_info else {}),
                   "cpu": {"torch_threads": torch_threads, "worker_threads": args.worker_threads,
                           "fast_cores": fast_cores, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS")}},
        "git": git_commit(),
        "job": {k: os.environ.get(k) for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
        "versions": versions(),
        "device": device_info(device),
        "host": {"processor": platform.processor(), "cpu_count": os.cpu_count()},
        "output_dir": str(out),
    }

    # --- snapshot / resume state (all inert unless --snapshot-every > 0 or a snapshot exists) ---
    traj_cfg = trajectory_config(args, HASH_EXCLUDE + novelty_hash_exclude(args),
                                 extra={"device_type": device.type,
                                        **({"encoder_sha256": encoder_info["sha256"]} if encoder_info else {}),
                                        **({"init_from_sha256": init_info["sha256"]} if init_info else {})})
    traj_hash = config_hash(traj_cfg)
    snap_info = {"every": args.snapshot_every, "keep": args.snapshot_keep, "config_hash": traj_hash,
                 "written": [], "resumes": [], "wall_time_s": 0.0}
    snap_state = None
    if mode == "resume":
        manifest = read_manifest(snap_dir)
        snap_state = load_torch(snap_dir / "state.pt")
        check_config(snap_state["trajectory_config"], traj_cfg, snap_state["config_hash"], traj_hash, snap_dir)
        t_load = time.perf_counter()
        model.set_parameters(str(snap_dir / "model.zip"), exact_match=True, device=device)  # policy + Adam
        if encoder_info and model.policy.features_extractor.encoder_sha256() != encoder_info["weights_sha256"]:
            raise SystemExit(f"[ppo_sb3] the snapshot's encoder is not {args.encoder}")
        sb = snap_state["sb3"]
        model.num_timesteps = sb["num_timesteps"]
        model._n_updates = sb["n_updates"]
        model._episode_num = sb["episode_num"]
        model._current_progress_remaining = sb["progress_remaining"]
        model.ep_info_buffer = deque(sb["ep_info_buffer"], maxlen=model._stats_window_size)
        model.ep_success_buffer = deque(sb["ep_success_buffer"], maxlen=model._stats_window_size)
        dropped = truncate_logs(out, snap_state["log_bytes"])
        logger = Logger(str(out), [_ResumedCSVOutputFormat(str(out / "progress.csv"), snap_state["progress_csv"])])
        logger.name_to_value.update(snap_state["logger"]["value"])
        logger.name_to_count.update(snap_state["logger"]["count"])
        logger.name_to_excluded.update(snap_state["logger"]["excluded"])
        model.set_logger(logger)
        model.__class__ = _ResumedPPO  # SB3's time/iterations restarts at 1 in learn(): add the rollouts done
        model._mario_iteration_offset = int(snap_state["callback"]["rollouts"])
        # the envs: rebuild every in-flight episode by replaying its actions (deterministic emulator)
        replayed = False
        try:
            obs = np.stack(venv.env_method("replay_episode", snap_state["callback"]["ep_actions"]))
            replayed = bool(np.array_equal(obs, sb["last_obs"]))
        except Exception as exc:  # noqa: BLE001 (any failure: fall back to fresh episodes below)
            print(f"[ppo_sb3] warning: episode replay failed ({type(exc).__name__}: {exc})", flush=True)
        vn = find_vec_normalize(venv)
        if vn is not None:  # stage 6: after the replay (it does not step through VecNormalize, but be safe)
            load_vec_normalize_state(vn, snap_state["vec_normalize"])
            if not replayed:
                vn.returns = np.zeros_like(vn.returns)  # fresh episodes (learn() resets them anyway)
        if replayed:
            model._last_obs = sb["last_obs"]
            model._last_episode_starts = sb["last_episode_starts"]
            mon = _find_vec_monitor(venv)
            mon.episode_returns = sb["monitor"]["episode_returns"]
            mon.episode_lengths = sb["monitor"]["episode_lengths"]
            mon.episode_count = sb["monitor"]["episode_count"]
            mon.t_start = time.time() - sb["monitor"]["elapsed"]
        else:  # statistically equivalent fallback: every env starts a fresh episode
            print("[ppo_sb3] warning: replayed observations differ from the snapshot; the in-flight episodes "
                  "restart (resume is statistically equivalent, NOT bit-identical)", flush=True)
            model._last_obs = None  # learn() resets the envs
            reseed = int(np.random.SeedSequence([args.seed, snap_state["callback"]["rollouts"]])
                         .generate_state(1)[0] & 0x3FFFFFFF)
            model.get_env().seed(reseed)
        restore_rng(snap_state["rng"])
        t_start -= snap_state["wall_elapsed"]
        summary["started_at"] = snap_state["started_at"]
        snap_info.update(written=snap_state["snapshot_info"]["written"],
                         wall_time_s=snap_state["snapshot_info"]["wall_time_s"])
        snap_info["resumes"] = snap_state["snapshot_info"]["resumes"] + [{
            "at": utc_now(), "from_step": int(model.num_timesteps), "snapshot": snap_dir.name,
            "episodes_replayed": replayed, "load_s": round(time.perf_counter() - t_load, 2),
            "log_bytes_dropped": dropped, "git": summary["git"].get("commit"), "snapshot_git": manifest.get("git")}]
        if manifest.get("git") != summary["git"].get("commit"):
            print(f"[ppo_sb3] warning: snapshot was written by commit {manifest.get('git')}, "
                  f"now {summary['git'].get('commit')}", flush=True)
        print(f"[ppo_sb3] RESUME from {snap_dir} at step {model.num_timesteps} (rollout "
              f"{snap_state['callback']['rollouts']}, in-flight episodes "
              f"{'replayed exactly' if replayed else 'restarted'}; dropped log bytes {dropped})", flush=True)
        if should_stop(out):
            print(f"[ppo_sb3] warning: {out / 'STOP'} exists; the run will stop at once", flush=True)
    if snapshots_on:
        summary["snapshots"] = snap_info
    write_summary(out, summary)
    print(f"[ppo_sb3] {args.run_name}  device={summary['device']}  n_envs={args.n_envs} ({args.vec_env})  "
          f"extractor={extractor.__name__}  params={n_params}  out={out}", flush=True)
    print(f"[ppo_sb3] obs={model.observation_space.shape} {model.observation_space.dtype} "
          f"actions={model.action_space.n} git={summary['git'].get('commit')}", flush=True)

    metrics = MetricsWriter(out / "metrics.csv", METRIC_COLUMNS)
    evals = MetricsWriter(out / "eval.csv", EVAL_FILE_COLUMNS)

    def snapshot(status: str, stop_reason: str | None = None) -> None:
        wall = time.perf_counter() - t_start
        train_wall = max(wall - cb.eval_time_s - setup_s, 1e-9)
        summary.update(status=status, stop_reason=stop_reason, updated_at=utc_now())
        summary["totals"] = {
            "steps": int(model.num_timesteps), "episodes": cb.episodes, "rollouts": cb.rollouts,
            "sb3_n_updates": int(model._n_updates),  # SB3 counts epochs: n_epochs per rollout
            "flag_gets": cb.flag_gets,
            "first_train_flag_step": cb.first_flag_step, "best_max_x": cb.best_max_x,
            "wall_time_s": round(wall, 2), "setup_time_s": round(setup_s, 2),
            "eval_time_s": round(cb.eval_time_s, 2),
            "train_steps_per_s": round(model.num_timesteps / train_wall, 1),
            "overall_steps_per_s": round(model.num_timesteps / wall, 1) if wall > 0 else None,
        }
        summary["eval"] = [{k: v for k, v in p.items() if k not in ("rows", "protocol")} for p in cb.eval_points]
        if cb.eval_points:
            summary["eval_protocol"] = cb.eval_points[-1]["protocol"]
        summary["final_eval"] = final_eval(cb.eval_points)
        if encoder_info:
            encoder_info["unchanged"] = (model.policy.features_extractor.encoder_sha256()
                                         == encoder_info["weights_sha256"])
        summary["hacking"] = flag_run(cb.rows, shaping_config=shaping_cfg)
        if device.type == "cuda":
            summary["device"]["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        summary["files"] = sorted({p.name for p in out.iterdir() if p.is_file()} | {"summary.json"})
        write_summary(out, summary)

    cb = MarioCallback(args, out, metrics, evals, t_start, on_eval=lambda: snapshot("running"),
                       variant=variant, shaping_config=shaping_cfg)
    setup_s = time.perf_counter() - t_start if snap_state is None else snap_state["setup_s"]
    next_snap = [None]
    if snapshots_on:
        cb.track_actions = True
    if snap_state is not None:
        cb.load_state_dict(snap_state["callback"], episodes_in_flight=model._last_obs is not None)
        snap_state = None  # free the loaded copy
    if args.snapshot_every:
        next_snap[0] = (int(model.num_timesteps) // args.snapshot_every + 1) * args.snapshot_every

    def take_snapshot(force: bool = False) -> None:
        """At a rollout start: the previous rollout is trained on, the new one not yet collected.

        force: a STOP drained to this rollout boundary (MarioCallback.stop_pending).
        """
        n = int(model.num_timesteps)
        if next_snap[0] is None or (n < next_snap[0] and not force) or n >= args.total_steps:
            return
        next_snap[0] = (n // args.snapshot_every + 1) * args.snapshot_every
        csv_out = next(f for f in model.logger.output_formats if isinstance(f, CSVOutputFormat))
        csv_out.file.flush()
        with open(out / "progress.csv", encoding="utf-8") as f:
            progress_text = f.read()
        mon = _find_vec_monitor(venv)
        state = {
            "algo": "ppo_sb3", "config_hash": traj_hash, "trajectory_config": traj_cfg,
            "sb3": {"num_timesteps": n, "n_updates": int(model._n_updates), "episode_num": model._episode_num,
                    "progress_remaining": model._current_progress_remaining,
                    "ep_info_buffer": list(model.ep_info_buffer), "ep_success_buffer": list(model.ep_success_buffer),
                    "last_obs": np.array(model._last_obs), "last_episode_starts": np.array(model._last_episode_starts),
                    "monitor": {"episode_returns": mon.episode_returns.copy(),
                                "episode_lengths": mon.episode_lengths.copy(), "episode_count": mon.episode_count,
                                "elapsed": time.time() - mon.t_start}},
            "callback": cb.state_dict(),
            "logger": {"value": dict(model.logger.name_to_value), "count": dict(model.logger.name_to_count),
                       "excluded": dict(model.logger.name_to_excluded)},
            "progress_csv": progress_text,
            "log_bytes": {"metrics.csv": metrics.nbytes(), "eval.csv": evals.nbytes()},
            "rng": capture_rng(),
            "wall_elapsed": time.perf_counter() - t_start, "setup_s": setup_s,
            "started_at": summary["started_at"], "snapshot_info": snap_info,
        }
        vn = find_vec_normalize(venv)
        if vn is not None:  # stage 6
            state["vec_normalize"] = vec_normalize_state(vn)
        with SnapshotWriter(out, n, keep=args.snapshot_keep) as w:
            with open(w.dir / "model.zip", "wb") as f:  # policy + optimizer (SB3 format)
                model.save(f)
                f.flush()
                os.fsync(f.fileno())
            save_torch(w.dir / "state.pt", state)
            w.commit({"algo": "ppo_sb3", "run_name": args.run_name, "config_hash": traj_hash,
                      "git": summary["git"].get("commit"), "rollouts": cb.rollouts, "created_at": utc_now()})
        snap_info["written"].append({"step": n, "rollouts": cb.rollouts, "seconds": round(w.seconds, 2),
                                     "mb": round(w.bytes / 2**20, 1)})
        snap_info["written"] = snap_info["written"][-50:]
        snap_info["wall_time_s"] = round(snap_info["wall_time_s"] + w.seconds, 2)
        print(f"[snapshot] step {n} (rollout {cb.rollouts}): {w.bytes / 2**20:.1f} MB in {w.seconds:.2f} s "
              f"-> {w.final}", flush=True)

    if args.snapshot_every:
        cb.snapshot_fn = take_snapshot
    status, stop_reason = "finished", "total_steps"
    try:
        if args.eval_at_start and mode != "resume":
            cb.init_callback(model)  # gives the callback its model before learn() does
            cb.run_eval(0)
        if not cb.stopped:
            if mode == "resume":  # the same total budget: SB3 adds num_timesteps back to the remaining steps
                remaining = args.total_steps - int(model.num_timesteps)
                if remaining > 0:
                    model.learn(total_timesteps=remaining, callback=cb, progress_bar=False,
                                reset_num_timesteps=False)
            else:
                model.learn(total_timesteps=args.total_steps, callback=cb, progress_bar=False)
        if cb.stopped:
            status, stop_reason = "stopped", "stop_file"
        elif args.eval_every > 0 and (not cb.eval_points or cb.eval_points[-1]["train_step"] != model.num_timesteps):
            cb.run_eval(model.num_timesteps, save_checkpoint=False)  # final point; checkpoint_final below
            if cb.stopped:
                status, stop_reason = "stopped", "stop_file"
    except BaseException as exc:  # record, then re-raise (non-zero exit)
        status, stop_reason = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metrics.close()
        evals.close()
        venv.close()  # ends the worker processes
        model.logger.close()  # SB3 keeps progress.csv open otherwise (Windows: the folder cannot be removed)
        if status != "failed" and args.checkpoints != "none":
            save_ppo_checkpoint(model, out / "checkpoint_final.zip")
        snapshot(status, stop_reason)
        # only after summary.json says finished: a kill before this line still has the snapshot to resume
        if status == "finished" and not args.keep_snapshot and (out / "snapshot").exists():
            remove_snapshots(out)  # the run is complete
        t = summary["totals"]
        print(f"[ppo_sb3] {status} ({stop_reason}): {t['steps']} steps, {t['episodes']} episodes, "
              f"{t['rollouts']} rollouts, {t['train_steps_per_s']} steps/s (train), "
              f"{t['wall_time_s']} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":  # the spawn guard: worker processes re-import this module
    sys.exit(main())
