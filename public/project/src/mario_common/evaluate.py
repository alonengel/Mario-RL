"""The stage-2 evaluation protocol: diverse episodes on a deterministic emulator.

Why evaluation has to inject diversity
--------------------------------------
gym-super-mario-bros is deterministic given the action sequence (stage 1: Always-Right played the
same episode 30 times out of 30, std 0). A deterministic policy - a greedy DQN (argmax Q) or PPO
with deterministic=True - therefore replays ONE identical episode no matter how many episodes
we "evaluate". Ten greedy episodes are one sample counted ten times: the std is 0 and the mean
says nothing about how robust the policy is to small changes in the situation.

So every evaluation episode is perturbed in two seeded ways (both on by default, combinable):
1. Random start: before the policy takes over, play k steps, k drawn uniformly from
   0..random_start_max (default 30 agent steps = 120 frames). Which buttons the prefix presses is
   set by `start_mode`:
     "mixed"   (default) each step uniformly from {NOOP, right, right+A}
     "actions" each step uniformly from the env's own action set (right / right+A)
     "noop"    NOOP only (the Atari "random no-op starts")
   NOOP is not in our 2-action set; the evaluator registers it as an extra, evaluator-only key
   (NOOP_ACTION = -1 -> NES byte 0) on the JoypadSpace inside make_env's stack. The policy's
   action space is unchanged and the policy can never pick NOOP.
2. Epsilon-greedy: after the random start, each step takes a uniformly random action from the
   action set with probability eps (default 0.05), else the policy's action - the standard DQN
   evaluation setting (Mnih et al. 2015 used 0.05).
Both draw from a numpy Generator seeded with (seed, episode index), so an evaluation is exactly
reproducible and episode i sees the same perturbation for every policy and every checkpoint.

Measured on 1-1 with the open-loop always-right policy (probe on 2026-11-20, 10 episodes, seed 0):
the random start ALONE is a weak perturbation.
- "noop": enemies in SMB are triggered by the scroll position, not by time, so standing still only
  delays the same encounter: max_x 296 in 10 of 10 (the lengths differ by the delay only).
- "actions": right and right+A move right at the same speed, so Mario reaches the first Goomba in
  the same state: always dies at agent step 40, max_x 296 in 10 of 10.
- "mixed": changes Mario's sub-position and speed a little: max_x 295-298, 10 distinct - more than
  the other two, still small.
- eps 0.05 alone (no start): 3 distinct of 6 in a 60-step cap; with noop starts 2 of 10 episodes
  jumped the Goomba (max_x 594).
So epsilon is the main source of diversity for a policy that ignores its input; a learned policy
reacts to the slightly different frames after a "mixed" start, which is why "mixed" is the default.
Always report `distinct_episodes` with the aggregate, so a reader sees how many independent
samples the numbers really rest on. (A stronger option, not implemented: "sticky actions",
Machado et al. 2018 - repeat the previous action with probability 0.25.)

Details:
- If the random start itself ends the episode (Mario dies in the prefix), the episode is reset and
  the prefix redrawn from the same episode RNG (up to 10 times, then no prefix), so the policy
  always gets control. The number of redraws is in the row (`start_redraws`).
- Return, length and max_x count the WHOLE episode including the prefix. The prefix covers at most
  30 steps (x <= ~230 even with the "actions" mode, before the first Goomba at x = 296), so it
  cannot fake progress.
- End conditions are the same as in baseline_ddqn.train: terminated (death or flag), truncated,
  flag, or the per-episode step cap (default 2,000, like the stage-1 floor).
- Evaluation steps do NOT count toward the training budget; they cost wall time only
  (10 episodes are at most 20k steps, typically 1-3k).

The env is baseline_ddqn.env.make_env (imported, not copied), so DDQN, PPO and the baselines are
evaluated on exactly the env they were trained on. The trainers pass shaping.rewards.make_shaped_env
for the run's reward variant instead (stage 3): same observations, actions and dynamics, so the
episodes are the same; only the reward summed into `return` differs.

Scoring is reward-independent (stage 3): the headline metrics are completion_rate and max_x. Every
row also carries mario_common.episode_stats.EPISODE_STAT_COLUMNS (appended after the stage-2
columns): `default_return` (the 9.1.0 default reward for every variant, so shaped and default runs
share one return scale), `shaped_return` and its terms (shaped variant only), and the
reward-hacking indicators (stall_frac, jump_frac, time_left, score/coin gains, hack_flags).
`return` stays the sum of what the env returned (= default_return for the default variant).
"""
from __future__ import annotations

import statistics
import time
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np

from baseline_ddqn.env import make_env

from .episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker

# Columns of one evaluation episode (for a MetricsWriter, e.g. eval.csv; add your own, such as
# "train_step", in front when logging several evaluation points into one file).
EVAL_COLUMNS = [
    "episode", "start_steps", "start_redraws", "eps_actions", "return", "length", "max_x",
    "flag_get", "end_reason",
    *EPISODE_STAT_COLUMNS,  # stage 3, appended: default/shaped returns + reward-hacking indicators
]

# x-progress marks reported as "share of episodes past x" (first Goomba, mid level, late level).
X_MARKS = (296, 1000, 2000)

START_MODES = ("mixed", "actions", "noop")
NOOP_ACTION = -1  # evaluator-only action key: NES byte 0 (no button pressed)

_MAX_START_REDRAWS = 10


def evaluate(
    policy_fn: Callable[[np.ndarray], int],
    make_env_fn: Callable[[], gym.Env] | None = None,
    episodes: int = 10,
    seed: int = 0,
    eps: float = 0.05,
    random_start_max: int = 30,
    start_mode: str = "mixed",
    max_steps_per_episode: int = 2000,
    level: str = "1-1",
    stop_fn: Callable[[], bool] | None = None,
    stop_check_every: int = 50,
    on_episode_start: Callable[[], None] | None = None,
    shaping_config: Any = None,
    resize_backend: str = "torch",
    obs_type: str = "pixels",
) -> dict[str, Any]:
    """Play `episodes` perturbed episodes and return {"rows", "aggregate", "protocol", ...}.

    policy_fn          obs (stack, 84, 84) uint8 -> action index. Should be the policy's
                       deterministic/greedy action; this function adds the exploration.
    make_env_fn        () -> env. Default: make_env(level=level, resize_backend=resize_backend).
                       One env is built and reused,
                       closed at the end. Must contain nes_py's JoypadSpace unless start_mode is
                       "actions" or random_start_max is 0.
    episodes, seed     episode i uses np.random.default_rng([seed, i]) for its start length, its
                       prefix buttons, its epsilon draws and its env reset seed.
    eps                probability of a random action after the start (0 = pure policy).
    random_start_max   start length k ~ U{0..random_start_max} (0 = no random start).
    start_mode         "mixed" | "actions" | "noop": the prefix buttons (module docstring).
    stop_fn            e.g. lambda: should_stop(out); checked every stop_check_every steps and between
                       episodes. On True the current episode ends with end_reason "stop_file" (it is
                       kept in rows but left out of the aggregate) and evaluation returns early.
    on_episode_start   optional hook for stateful policies (called after each random start).
    shaping_config     the run's ShapingConfig (shaped runs only), used by the hack_flags column.
    resize_backend     only for the default env (no make_env_fn): "torch" (default) or "cv2" (a
                       separate config; evaluate a policy with the backend it was trained on).
    obs_type           only for the default env: "pixels" (default), "grid" (stage 7, object_grid) or
                       "pixram" (J17, baseline_ddqn.pixram).

    Returns a dict:
        rows       list of per-episode dicts with the keys in EVAL_COLUMNS
        aggregate  aggregate(rows): completion_rate, max_x mean/median/max/std, return mean, ...
        protocol   the settings above (store it in summary.json next to the numbers)
        stopped    True if stop_fn ended the evaluation early
        steps      agent steps played in total (counts toward wall time, NOT toward the training budget)
        wall_time_s
    """
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    if not 0.0 <= eps <= 1.0:
        raise ValueError(f"eps must be in [0, 1], got {eps}")
    if random_start_max < 0:
        raise ValueError(f"random_start_max must be >= 0, got {random_start_max}")
    if start_mode not in START_MODES:
        raise ValueError(f"start_mode must be one of {START_MODES}, got {start_mode!r}")

    t0 = time.perf_counter()
    env = (make_env_fn() if make_env_fn is not None
           else make_env(level=level, resize_backend=resize_backend, obs_type=obs_type))
    n_actions = int(env.action_space.n)
    if random_start_max > 0 and start_mode != "actions":
        _register_noop(env)
    rows: list[dict[str, Any]] = []
    total_steps, stopped = 0, False
    try:
        for ep in range(episodes):
            if stop_fn is not None and stop_fn():
                stopped = True
                break
            rng = np.random.default_rng([seed, ep])
            tracker = EpisodeTracker(shaping_config=shaping_config)
            obs, info, start_steps, redraws, prefix = _random_start(
                env, rng, n_actions, random_start_max, start_mode, tracker)
            total_steps += start_steps
            if on_episode_start is not None:
                on_episode_start()
            ep_return, ep_len = prefix["return"], start_steps
            max_x, flag = prefix["max_x"], False
            eps_actions, end_reason = 0, None
            while end_reason is None:
                if eps > 0.0 and rng.random() < eps:
                    action = int(rng.integers(n_actions))
                    eps_actions += 1
                else:
                    action = int(policy_fn(obs))
                obs, reward, terminated, truncated, info = env.step(action)
                tracker.step(action, info)
                ep_return += float(reward)
                ep_len += 1
                total_steps += 1
                max_x = max(max_x, int(info.get("x_pos", 0)))
                flag = flag or bool(info.get("flag_get", False))
                # same end conditions (and order) as baseline_ddqn.train
                if terminated:
                    end_reason = "flag" if flag else "terminated"
                elif truncated:
                    end_reason = "truncated"
                elif flag:
                    end_reason = "flag"
                elif max_steps_per_episode and ep_len >= max_steps_per_episode:
                    end_reason = "max_steps"
                elif stop_fn is not None and ep_len % stop_check_every == 0 and stop_fn():
                    end_reason, stopped = "stop_file", True
            rows.append({
                "episode": ep, "start_steps": start_steps, "start_redraws": redraws,
                "eps_actions": eps_actions, "return": round(ep_return, 4), "length": ep_len,
                "max_x": max_x, "flag_get": int(flag), "end_reason": end_reason,
                **tracker.stats(ep_return, max_x=max_x, flag_get=flag, end_reason=end_reason, length=ep_len),
            })
            if stopped:
                break
    finally:
        env.close()

    return {
        "rows": rows,
        "aggregate": aggregate(rows),
        "protocol": {"episodes": episodes, "seed": seed, "eps": eps, "random_start_max": random_start_max,
                     "start_mode": start_mode, "max_steps_per_episode": max_steps_per_episode,
                     "level": level if make_env_fn is None else "custom make_env_fn",
                     **({"resize_backend": resize_backend} if make_env_fn is None else {}),
                     **({"obs_type": obs_type} if make_env_fn is None and obs_type != "pixels" else {}),
                     "n_actions": n_actions, "episode_rng": "np.random.default_rng([seed, episode])"},
        "stopped": stopped,
        "steps": total_steps,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }


def _register_noop(env: gym.Env) -> None:
    """Map NOOP_ACTION -> NES byte 0 on the JoypadSpace in `env`'s wrapper chain (eval only).

    The wrappers above JoypadSpace (SkipFrame, grayscale, resize, frame stack) pass the action
    through unchecked, so env.step(NOOP_ACTION) is a normal step with no button pressed, and the
    frame stack sees its frames. action_space is not touched.
    """
    from nes_py.wrappers import JoypadSpace

    e = env
    while not isinstance(e, JoypadSpace):
        if not hasattr(e, "env"):
            raise ValueError("start_mode needs NOOP but the env has no JoypadSpace; "
                             "use start_mode='actions' or random_start_max=0")
        e = e.env
    e._action_map[NOOP_ACTION] = 0
    e._action_meanings[NOOP_ACTION] = "NOOP"


def _prefix_action(rng: np.random.Generator, n_actions: int, start_mode: str) -> int:
    if start_mode == "noop":
        return NOOP_ACTION
    if start_mode == "actions":
        return int(rng.integers(n_actions))
    a = int(rng.integers(n_actions + 1))  # "mixed": NOOP or any action, uniformly
    return NOOP_ACTION if a == n_actions else a


def _random_start(env: gym.Env, rng: np.random.Generator, n_actions: int, random_start_max: int,
                  start_mode: str, tracker: EpisodeTracker | None = None):
    """Reset and play a k-step prefix, k ~ U{0..random_start_max}. Redraw if the prefix ends the episode.

    `tracker` (if given) is restarted at every reset and sees the prefix steps (the prefix is part
    of the episode, as for return / length / max_x). It draws nothing from `rng`.

    Returns (obs, info, k, redraws, {"return", "max_x"} of the prefix).
    """
    for redraw in range(_MAX_START_REDRAWS + 1):
        k = int(rng.integers(0, random_start_max + 1)) if redraw < _MAX_START_REDRAWS else 0
        obs, info = env.reset(seed=int(rng.integers(2**31 - 1)))
        ret, max_x, ended = 0.0, int(info.get("x_pos", 0)), False
        if tracker is not None:
            tracker.begin(info)
        for _ in range(k):
            action = _prefix_action(rng, n_actions, start_mode)
            obs, reward, terminated, truncated, info = env.step(action)
            if tracker is not None:
                tracker.step(action, info)
            ret += float(reward)
            max_x = max(max_x, int(info.get("x_pos", 0)))
            if terminated or truncated or info.get("flag_get", False):
                ended = True
                break
        if not ended:
            return obs, info, k, redraw, {"return": ret, "max_x": max_x}
    raise RuntimeError("unreachable: the last redraw uses an empty prefix")


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics over completed episodes (rows with end_reason "stop_file" are left out).

    completion_rate    share of episodes with flag_get
    max_x_*            mean / median / max / min / std (population) of per-episode max x
    share_x_gt_<m>     share of episodes with max_x > m, for m in X_MARKS (the tail moves first)
    default_return_* (the 9.1.0 reward, every variant), shaped_return_mean (shaped rows only),
    stall_frac_mean, jump_frac_mean, flagged_episodes (rows with any hack_flags; heuristics),
    return_*, length_mean, end_reasons, distinct_episodes (unique whole-episode (return, length,
    max_x) triples: a low count means the perturbation did not diversify the episodes. Caveat: a
    NOOP prefix that only delays the same play changes `length`, so it counts as distinct; read
    distinct_episodes together with the max_x spread)
    """
    done = [r for r in rows if r["end_reason"] != "stop_file"]
    if not done:
        return {"n_episodes": 0}
    mx = [r["max_x"] for r in done]
    ret = [r["return"] for r in done]
    ln = [r["length"] for r in done]
    reasons: dict[str, int] = {}
    for r in done:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    n = len(done)
    agg = {
        "n_episodes": n,
        "completion_rate": round(sum(r["flag_get"] for r in done) / n, 4),
        "max_x_mean": round(statistics.fmean(mx), 2),
        "max_x_median": float(statistics.median(mx)),
        "max_x_max": max(mx),
        "max_x_min": min(mx),
        "max_x_std": round(statistics.pstdev(mx), 2),
        "return_mean": round(statistics.fmean(ret), 4),
        "return_std": round(statistics.pstdev(ret), 4),
        "length_mean": round(statistics.fmean(ln), 2),
    }
    for m in X_MARKS:
        agg[f"share_x_gt_{m}"] = round(sum(x > m for x in mx) / n, 4)
    agg["end_reasons"] = reasons
    agg["distinct_episodes"] = len({(r["return"], r["length"], r["max_x"]) for r in done})
    # stage 3 (rows without these keys, e.g. older eval.csv files, simply leave them out)
    for key, name in (("default_return", "default_return"), ("shaped_return", "shaped_return"),
                      ("stall_frac", "stall_frac"), ("jump_frac", "jump_frac")):
        vals = [float(r[key]) for r in done if r.get(key) not in (None, "")]
        if vals:
            agg[f"{name}_mean"] = round(statistics.fmean(vals), 4)
            if key == "default_return":
                agg["default_return_std"] = round(statistics.pstdev(vals), 4)
    if any("hack_flags" in r for r in done):
        agg["flagged_episodes"] = sum(bool(r.get("hack_flags")) for r in done)
    return agg
