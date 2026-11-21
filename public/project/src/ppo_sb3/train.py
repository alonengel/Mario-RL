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

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv, VecEnvWrapper, VecMonitor,
                                              VecTransposeImage, is_vecenv_wrapped)

from baseline_ddqn.env import ACTIONS
from mario_common import (EVAL_COLUMNS, MetricsWriter, aggregate, evaluate, git_commit, resolve_out,
                          set_seeds, should_stop, utc_now, versions, write_summary)
from mario_common.cpu import keep_on_fast_cores, set_torch_threads
from mario_common.episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from mario_common.hacking import flag_run
from shaping.cli import add_reward_args, resolve_reward_args, reward_summary
from shaping.rewards import make_shaped_env

from .fast_cnn import FastTutorialCNN
from .features import TutorialCNN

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
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--vec-env", choices=["subproc", "dummy"], default="subproc",
                   help="subproc = one process per env (default); dummy = all in this process (debug)")
    p.add_argument("--worker-threads", type=int, default=1, help="torch threads per env worker")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda if available (cuda also means ROCm/HIP builds), else cpu")
    p.add_argument("--fast-layers", action="store_true",
                   help="BlockConv instead of the strided convs (faster on AMD/ROCm; Alon)")
    p.add_argument("--fused-adam", action="store_true", help="torch.optim.Adam(fused=True) on GPU")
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
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    if a.n_envs < 1 or a.n_steps < 1:
        p.error("--n-envs and --n-steps must be >= 1")
    if (a.n_envs * a.n_steps) % a.batch_size:
        print(f"[ppo_sb3] warning: n_envs*n_steps = {a.n_envs * a.n_steps} is not a multiple of "
              f"batch_size {a.batch_size}; SB3 will use a smaller last minibatch", flush=True)
    resolve_reward_args(a, p)  # validates the reward flags now; main() builds the config again
    if a.run_name is None:
        a.run_name = f"ppo_{'basic' if a.reward == 'default' else 'shaped'}_{a.level}_s{a.seed}"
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
                    variant: str = "default", shaping_config=None, fast_cores: bool = False):
    """Env factory run inside each worker process (module-level, so it pickles for spawn).

    shaping.rewards.make_shaped_env: with variant "default" a passthrough, identical to make_env.
    fast_cores (--fast-cores): each worker opts itself out of Windows power throttling too.
    """
    if fast_cores:
        keep_on_fast_cores()
    torch.set_num_threads(torch_threads)
    return make_shaped_env(level=level, variant=variant, config=shaping_config, seed=seed,
                           resize_backend=resize_backend)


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


def build_vec_env(args, variant: str = "default", shaping_config=None):
    """n_envs copies of make_env, env i seeded seed*100 + i (action space now, reset via .seed())."""
    base = args.seed * 100
    fns = [functools.partial(make_worker_env, args.level, base + i, args.resize_backend, args.worker_threads,
                             variant, shaping_config, args.fast_cores)
           for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.vec_env == "subproc" else DummyVecEnv(fns)
    venv = VecMonitor(venv)  # adds info["episode"] = {r, l, t} (unscaled) at every episode end
    if args.reward_scale != 1.0:
        venv = VecScaleReward(venv, args.reward_scale)
    return venv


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

    # SB3 hooks
    def _on_training_start(self) -> None:
        self._max_x = np.zeros(self.training_env.num_envs, dtype=np.int64)
        # SB3 does not hand the reset info to callbacks: trackers start without it (episode_stats)
        self.trackers = [EpisodeTracker(shaping_config=self.shaping_config)
                         for _ in range(self.training_env.num_envs)]

    def _on_step(self) -> bool:
        infos, dones = self.locals["infos"], self.locals["dones"]
        actions = np.asarray(self.locals["actions"]).reshape(len(infos), -1)[:, 0]
        for i, info in enumerate(infos):
            x = info.get("x_pos")
            if x is not None:
                self._max_x[i] = max(self._max_x[i], int(x))
            self.trackers[i].step(int(actions[i]), info)  # on done: the episode's last info (SB3 auto-reset)
            if dones[i]:
                self._log_episode(i, info)
        if self.n_calls % self.args.stop_check_every == 0 and should_stop(self.out):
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
                                                                resize_backend=a.resize_backend),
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
            model.save(self.out / f"checkpoint_step{train_step}.zip")
        if self.on_eval is not None:
            self.on_eval()
        return point


def final_eval(points: list[dict], n_last: int = FINAL_EVAL_POINTS) -> dict | None:
    """Pooled aggregate of the last n complete eval points (the stage-2 final number, PROPOSAL)."""
    complete = [p for p in points if not p["stopped"]]
    if not complete:
        return None
    last = complete[-n_last:]
    rows = [r for p in last for r in p["rows"]]
    return {"points": [p["train_step"] for p in last], "aggregate": aggregate(rows)}


# --- main --------------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    out = resolve_out(args)
    t_start = time.perf_counter()
    fast_cores = keep_on_fast_cores() if args.fast_cores else None
    torch_threads = set_torch_threads(args.torch_threads)
    set_seeds(args.seed, args.deterministic)
    device = pick_device(args.device)

    variant, shaping_cfg = resolve_reward_args(args)
    venv = build_vec_env(args, variant, shaping_cfg)
    extractor = FastTutorialCNN if args.fast_layers else TutorialCNN
    policy_kwargs = {"features_extractor_class": extractor, "net_arch": [], "normalize_images": True,
                     "share_features_extractor": True}
    if args.fused_adam:
        if device.type != "cuda":
            raise SystemExit("--fused-adam needs --device cuda")
        # SB3's own default for Adam is eps=1e-5; passing optimizer_kwargs replaces it, so repeat it
        policy_kwargs["optimizer_kwargs"] = {"eps": 1e-5, "fused": True}
    lr = LinearSchedule(args.lr, 0.0, 1.0) if args.lr_schedule == "linear" else args.lr

    model = PPO("CnnPolicy", venv, learning_rate=lr, n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda,
                clip_range=args.clip_range, ent_coef=args.ent_coef, vf_coef=args.vf_coef,
                max_grad_norm=args.max_grad_norm, policy_kwargs=policy_kwargs, seed=args.seed,
                device=device, verbose=0)
    # PPO(seed=s) seeded env i with s + i, which overlaps between training seeds; re-seed so env i
    # of seed s starts from s*100 + i (applied at the first reset, inside learn()).
    model.get_env().seed(args.seed * 100)
    # Image handling (see ppo_sb3.features): channel-first, no transpose, /255 once in the policy.
    assert not is_vecenv_wrapped(model.get_env(), VecTransposeImage), "SB3 transposed a channel-first obs"
    assert model.observation_space.shape == (4, 84, 84), model.observation_space
    assert model.policy.normalize_images and model.policy.action_net.in_features == 512
    model.set_logger(configure(str(out), ["csv"]))  # SB3's per-update stats -> <out>/progress.csv

    n_params = sum(p.numel() for p in model.policy.parameters())
    summary = {
        "run_name": args.run_name,
        "algo": "ppo (stable-baselines3)",
        "status": "running",
        "started_at": utc_now(),
        "config": {"run": {k: v for k, v in vars(args).items() if k != "out"},
                   "ppo": {"rollout_size": args.n_envs * args.n_steps, "lr_schedule": repr(lr),
                           "policy": "ActorCriticCnnPolicy", "features_extractor": extractor.__name__,
                           "net_arch": [], "normalize_images": True, "n_params": n_params},
                   "env": {"id": f"SuperMarioBros-{args.level}-v0", "actions": ACTIONS, "skip": 4,
                           "grayscale": True, "resize": 84, "stack": 4, "resize_backend": args.resize_backend,
                           "reward": "gym-super-mario-bros 9.1.0 default" if variant == "default"
                           else "shaped (shaping.rewards.ShapedReward)",
                           "env_seeds": [args.seed * 100 + i for i in range(args.n_envs)]},
                   "reward": reward_summary(variant, shaping_cfg, args.shaping_config),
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
        summary["hacking"] = flag_run(cb.rows, shaping_config=shaping_cfg)
        if device.type == "cuda":
            summary["device"]["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        summary["files"] = sorted({p.name for p in out.iterdir() if p.is_file()} | {"summary.json"})
        write_summary(out, summary)

    cb = MarioCallback(args, out, metrics, evals, t_start, on_eval=lambda: snapshot("running"),
                       variant=variant, shaping_config=shaping_cfg)
    setup_s = time.perf_counter() - t_start
    status, stop_reason = "finished", "total_steps"
    try:
        if args.eval_at_start:
            cb.init_callback(model)  # gives the callback its model before learn() does
            cb.run_eval(0)
        if not cb.stopped:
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
            model.save(out / "checkpoint_final.zip")
        snapshot(status, stop_reason)
        t = summary["totals"]
        print(f"[ppo_sb3] {status} ({stop_reason}): {t['steps']} steps, {t['episodes']} episodes, "
              f"{t['rollouts']} rollouts, {t['train_steps_per_s']} steps/s (train), "
              f"{t['wall_time_s']} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":  # the spawn guard: worker processes re-import this module
    sys.exit(main())
