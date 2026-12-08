"""Reward variants for stage 3: the env default reward (passthrough) vs our shaped reward.

    from shaping.rewards import ShapingConfig, ShapedReward, make_shaped_env
    env = make_shaped_env("1-1", variant="shaped", seed=0)      # baseline_ddqn's stack + shaping

The default reward of gym-super-mario-bros 9.1.0 (read from smb_env.py, per emulator frame)
------------------------------------------------------------------------------------------
    progress    x - x_max if Mario reaches a new best x, else 0; a jump of more than 5 px in one
                frame (pipe / area change) gives 0. x_max is updated in both cases.
    time        clock_now - clock_last (so -1 each time the in-game clock ticks, about every
                20 frames on 1-1; 0 on the frame after a reset)
    score       (score gain) / 100, gains only
    coins       5 per coin gained
    powerup     5 * (powerup level change), level = min(status, 2); can be negative
    completion  +50 once, on the first frame with flag_get
    death       -25 on every frame with is_dying or is_dead (single-stage envs end on the
                first such frame, so it fires once)
    The SUM is then clipped to [-15, +15] per frame (nes_py's step() with reward_range (-15, 15)).
    info["reward_components"] holds the unclipped terms of the current frame,
    info["reward_total_unclipped"] their sum and info["reward_total_clipped"] the clipped sum.

Consequences that motivate the shaped variant: the clip turns the death penalty into at most -15
(+ the frame's progress) and the completion bonus into at most +15, both tiny next to the ~3000
progress points of a full level; progress only pays at a new best x, so going back costs nothing.

The shaped variant (our proposal, project-background.md: progress, completion, death and stall
penalties), per emulator frame, all coefficients in ShapingConfig:
    progress    progress_coef * clip(x - x_prev, -dx_clip, +dx_clip)   dense and SIGNED: walking
                back is paid back, so the episode sum telescopes to (final x - start x) apart from
                clipped jumps and cannot be farmed by going back and forth
    completion  completion_bonus once, on the first frame with flag_get
    death       death_penalty once, on the first frame with is_dying or is_dead
    stall       stall_penalty on every frame once there has been no new best x for more than
                stall_frames frames (the counter restarts at every new best x)
    time        time_cost on every frame
    No clip on the sum (only the progress term is clipped).

Where the wrapper goes: directly on the per-frame env (after JoypadSpace, BEFORE SkipFrame).
- It sees every frame, so the death / completion frame, the per-frame dx clip and the stall
  counter are exact, and the default variant can pass the env's per-frame reward through
  unchanged (bit-for-bit the same as baseline_ddqn.env.make_env).
- SkipFrame then sums the shaped per-frame rewards over the 4 frames, exactly as it sums the
  default ones, so the two variants differ ONLY in the reward function.
- SkipFrame returns the info of the last frame only, which is why the diagnostics in info are
  running episode sums (they survive any frame skip / frame stack on top).
After SkipFrame the wrapper would see only every 4th frame's info (reward_components of the last
frame only) and the stall counter would count agent steps; the constructor refuses that placement.

info keys added on every reset / step (running sums since the last reset):
    reward_variant      "default" or "shaped"
    shaped_components   dict of per-term sums; default: the env's 7 terms + "clip" (clipped minus
                        unclipped total), shaped: progress, completion, death, stall, time.
                        In both cases the terms add up to shaped_return.
    shaped_return       sum of the rewards this wrapper returned (what the agent is trained on)
    env_return          sum of the env's default (clipped) reward, logged for BOTH variants so
                        runs with different rewards can still be compared on one scale
    stall_frames        frames since the last new best x
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import gymnasium as gym

VARIANTS = ("default", "shaped")

# The default reward's terms, in the order smb_env.SuperMarioBrosEnv._get_reward builds them.
DEFAULT_TERMS = ("progress", "time", "score", "coins", "powerup", "completion", "death")
SHAPED_TERMS = ("progress", "completion", "death", "stall", "time")


@dataclass(frozen=True)
class ShapingConfig:
    """Coefficients of the shaped reward. Units: per emulator frame (1 agent step = 4 frames).

    Scale: a full run through 1-1 is about 3,100 px of progress (x from 40 to ~3,160), so
    progress_coef = 1 keeps the same scale as the default reward's progress term.
    """

    progress_coef: float = 1.0      # reward per pixel of forward motion (negative when going back)
    dx_clip: float = 5.0            # |dx| cap per frame; same 5 px threshold the env uses for warps
    completion_bonus: float = 500.0  # once, at flag_get (the env's +50 is clipped to <= +15)
    death_penalty: float = -100.0   # once, at the first dying frame (the env's -25 is clipped)
    stall_frames: int = 240         # no new best x for this many frames (= 60 agent steps) -> stall
    stall_penalty: float = -0.1     # per frame while stalled (-0.4 per agent step)
    time_cost: float = -0.01        # per frame, always (-0.04 per agent step)

    def __post_init__(self) -> None:
        if self.dx_clip <= 0:
            raise ValueError(f"dx_clip must be > 0, got {self.dx_clip}")
        if self.stall_frames < 1:
            raise ValueError(f"stall_frames must be >= 1, got {self.stall_frames}")

    def to_dict(self) -> dict:
        """For summary.json / the run config."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ShapingConfig":
        """Build from a (partial) dict, e.g. parsed CLI overrides; unknown keys are an error."""
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown ShapingConfig keys {sorted(unknown)}; known: {sorted(known)}")
        return cls(**d)


class ShapedReward(gym.Wrapper):
    """Replace (variant 'shaped') or pass through (variant 'default') the per-frame Mario reward.

    Must wrap the per-frame env (gym_super_mario_bros.make(...) + JoypadSpace), below SkipFrame.
    Observations, actions, terminated and truncated are passed through untouched.
    """

    def __init__(self, env: gym.Env, variant: str = "shaped", config: ShapingConfig | None = None) -> None:
        super().__init__(env)
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        _refuse_frame_skip_below(env)
        self.variant = variant
        self.config = config or ShapingConfig()
        self._terms = DEFAULT_TERMS + ("clip",) if variant == "default" else SHAPED_TERMS
        self._new_episode(x=0)

    # -- episode state --------------------------------------------------------------------------

    def _new_episode(self, x: int) -> None:
        self._x_prev = x          # x on the previous frame (dense progress)
        self._x_max = x           # best x this episode (stall detection)
        self._stall = 0           # frames since the last new best x
        self._died = False
        self._completed = False
        self._sums = {k: 0.0 for k in self._terms}
        self._shaped_return = 0.0
        self._env_return = 0.0

    def _annotate(self, info: dict) -> dict:
        info["reward_variant"] = self.variant
        info["shaped_components"] = dict(self._sums)  # a copy: later frames must not change it
        info["shaped_return"] = self._shaped_return
        info["env_return"] = self._env_return
        info["stall_frames"] = self._stall
        return info

    # -- gym API --------------------------------------------------------------------------------

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        _require_mario_info(info)
        self._new_episode(x=int(info["x_pos"]))
        return obs, self._annotate(info)

    def step(self, action):
        obs, env_reward, terminated, truncated, info = self.env.step(action)
        env_reward = float(env_reward)
        if self.variant == "default":
            terms = {k: float(info["reward_components"].get(k, 0.0)) for k in DEFAULT_TERMS}
            # the env clips the summed terms to [-15, 15]; book the difference so terms add up
            terms["clip"] = env_reward - float(info["reward_total_unclipped"])
            reward = env_reward
        else:
            terms = self._shaped_terms(info)
            reward = sum(terms.values())
        for k, v in terms.items():
            self._sums[k] += v
        self._shaped_return += reward
        self._env_return += env_reward
        return obs, reward, terminated, truncated, self._annotate(info)

    # -- the shaped reward ----------------------------------------------------------------------

    def _shaped_terms(self, info: dict) -> dict:
        c = self.config
        x = int(info["x_pos"])

        dx = max(-c.dx_clip, min(c.dx_clip, float(x - self._x_prev)))
        self._x_prev = x

        if x > self._x_max:
            self._x_max = x
            self._stall = 0
        else:
            self._stall += 1
        stall = c.stall_penalty if self._stall > c.stall_frames else 0.0

        death = 0.0
        if (info["is_dying"] or info["is_dead"]) and not self._died:
            self._died = True
            death = c.death_penalty

        completion = 0.0
        if info["flag_get"] and not self._completed:
            self._completed = True
            completion = c.completion_bonus

        return {
            "progress": c.progress_coef * dx,
            "completion": completion,
            "death": death,
            "stall": stall,
            "time": c.time_cost,
        }


# -- placement checks ---------------------------------------------------------------------------

def _refuse_frame_skip_below(env: gym.Env) -> None:
    """Raise if a frame-skip wrapper is already below us (we would miss 3 of every 4 frames)."""
    e = env
    while isinstance(e, gym.Wrapper):
        if type(e).__name__ in ("SkipFrame", "MaxAndSkipEnv", "MaxAndSkipObservation", "FrameSkip"):
            raise ValueError(
                f"ShapedReward must wrap the per-frame env, but {type(e).__name__} is below it; "
                "insert it directly after JoypadSpace (see shaping.rewards docstring)")
        e = e.env


def _require_mario_info(info: dict) -> None:
    missing = {"x_pos", "flag_get", "is_dying", "is_dead", "reward_components",
               "reward_total_unclipped"} - set(info)
    if missing:
        raise KeyError(f"ShapedReward needs gym-super-mario-bros 9.x info keys; missing {sorted(missing)}")


# -- env factory ----------------------------------------------------------------------------------

def make_shaped_env(
    level: str = "1-1",
    variant: str = "shaped",
    config: ShapingConfig | None = None,
    seed: int | None = None,
    render_mode: str | None = None,
    skip: int = 4,
    size: int = 84,
    stack: int = 4,
    resize_backend: str = "torch",
    obs_type: str = "pixels",
) -> gym.Env:
    """baseline_ddqn.env.make_env() with ShapedReward inserted after JoypadSpace.

    Same pipeline, same wrappers (imported from baseline_ddqn.env, not copied), same arguments,
    plus `variant` / `config`. With variant="default" it is step-for-step identical to make_env
    (checked by shaping.selfcheck). Kept here rather than as a make_env flag so the stage-1 code
    stays untouched while stage 2 runs on it. resize_backend="cv2" is a separate, labelled config
    (different pixels from the default torch resize; see baseline_ddqn.env). obs_type as in make_env.
    """
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace

    # add_preprocessing = grayscale -> resize (torch default | cv2) -> frame stack, shared with
    # make_env; baseline_ddqn.env imports torch only for the torch resize backend.
    from baseline_ddqn.env import ACTIONS, RESIZE_BACKENDS, SkipFrame, add_preprocessing

    if resize_backend not in RESIZE_BACKENDS:  # fail before the emulator starts
        raise ValueError(f"resize_backend must be 'torch' or 'cv2', got {resize_backend!r}")
    kwargs = {"render_mode": render_mode} if render_mode is not None else {}
    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0", **kwargs)
    env = JoypadSpace(env, ACTIONS)
    env = ShapedReward(env, variant=variant, config=config)   # per frame, before SkipFrame
    env = SkipFrame(env, skip=skip)
    env = add_preprocessing(env, size=size, stack=stack, resize_backend=resize_backend, obs_type=obs_type)
    if seed is not None:
        env.action_space.seed(seed)
    return env
