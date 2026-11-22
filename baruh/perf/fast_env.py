"""Torch-free prototype of baseline_ddqn.env.make_env (perf experiment, NOT used by any stage).

Same wrapper order and the same output as make_env: Box(0, 255, (stack, size, size), uint8), 2 actions.
Only the two preprocessing steps change:

    stage            make_env (public/)                        make_fast_env (here)
    grayscale        gymnasium lambda: float64 multiply+sum     uint32 fixed-point of the SAME luma
                     (0.2125, 0.7154, 0.0721), truncated        weights, truncated ("luma", default),
                                                                or cv2.cvtColor BT.601, rounded ("cv2")
    resize           torch bilinear antialias, rounded          cv2.resize INTER_AREA (default) or
                                                                INTER_LINEAR

Why: under load the gymnasium grayscale costs ~1.3-1.8 ms and the torch resize ~0.3-0.7 ms per agent
step (baruh/perf/profile_env.py), and the torch resize is the only reason env workers import torch
(~1.7 GB commit / ~0.5 GB working set per Windows SubprocVecEnv worker, plus a 20-thread OpenMP pool).
This module imports neither torch nor baseline_ddqn (whose env.py imports torch at module top).

Caveat: the pixels differ slightly from make_env (resampler, and +-1 rounding in grayscale), so
observations are NOT interchangeable. Use only for new experiments / a separate config, never mixed with
checkpoints or comparisons trained on make_env. See bench_env.py for the measured difference.

    from fast_env import make_fast_env      # with baruh/perf on sys.path
    env = make_fast_env("1-1", seed=0)
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from gymnasium.wrappers import FrameStackObservation

ACTIONS = [["right"], ["right", "A"]]  # same as baseline_ddqn.env.ACTIONS

# gymnasium's luma weights scaled to 2**16; their sum is 65536 so white stays 255.
_LUMA_Q16 = np.array([13926, 46885, 4725], dtype=np.uint32)  # 0.2125, 0.7154, 0.0721 * 65536


class SkipFrame(gym.Wrapper):
    """Copy of baseline_ddqn.env.SkipFrame (re-implemented here to avoid importing torch)."""

    def __init__(self, env: gym.Env, skip: int = 4) -> None:
        super().__init__(env)
        if skip < 1:
            raise ValueError(f"skip must be >= 1, got {skip}")
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        obs, terminated, truncated, info = None, False, False, {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """RGB (H, W, 3) uint8 -> grayscale -> (size, size) uint8 in one wrapper, no float64 temporaries."""

    def __init__(self, env: gym.Env, size: int = 84, gray: str = "luma", interp: str = "area") -> None:
        super().__init__(env)
        if gray not in ("luma", "cv2"):
            raise ValueError(f"gray must be 'luma' or 'cv2', got {gray!r}")
        if interp not in ("area", "linear"):
            raise ValueError(f"interp must be 'area' or 'linear', got {interp!r}")
        self._gray = gray
        self._interp = cv2.INTER_AREA if interp == "area" else cv2.INTER_LINEAR
        self._size = (int(size), int(size))
        self.observation_space = Box(low=0, high=255, shape=self._size, dtype=np.uint8)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        if self._gray == "cv2":
            g = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        else:  # same weights + truncation as gymnasium, in integer math (matches it to within 1 level)
            g = ((obs.astype(np.uint32) @ _LUMA_Q16) >> 16).astype(np.uint8)
        return cv2.resize(g, self._size, interpolation=self._interp)


def make_fast_env(
    level: str = "1-1",
    seed: int | None = None,
    render_mode: str | None = None,
    skip: int = 4,
    size: int = 84,
    stack: int = 4,
    gray: str = "luma",
    interp: str = "area",
) -> gym.Env:
    """Drop-in shape/dtype twin of baseline_ddqn.env.make_env. Observation: (stack, size, size) uint8."""
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace

    kwargs = {"render_mode": render_mode} if render_mode is not None else {}
    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0", **kwargs)
    env = JoypadSpace(env, ACTIONS)
    env = SkipFrame(env, skip=skip)
    env = GrayResize(env, size=size, gray=gray, interp=interp)
    env = FrameStackObservation(env, stack_size=stack)
    if seed is not None:
        env.action_space.seed(seed)
    return env
