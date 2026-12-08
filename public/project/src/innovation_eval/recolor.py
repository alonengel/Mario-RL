"""B0: level 1-1 with the same layout and dynamics but a different look.

    evaluate(policy, make_env_fn=lambda: make_recolored_env("dark_sky"))

make_recolored_env builds the normal baseline_ddqn.env.make_env and splices one observation wrapper
in just below its grayscale step, so the RGB frame is edited before grayscale / resize / stack.
Rewards, info and the emulator are untouched. All colors were read from rendered frames of the
emulator (1,200 frames each of 1-1 and 1-2).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from baseline_ddqn.env import LumaGrayscaleObservation, make_env

SKY_11 = (104, 136, 252)
BLACK = (0, 0, 0)
# 1-1 color -> the color the same tile pixel has in 1-2. Ground and bricks share their two colors, and
# the Goombas use them too (also in 1-2). Mario's colors are the same in both levels. Clouds, hills,
# bushes have no 1-2 counterpart and pipes are left green: unchanged.
PALETTE_12 = {
    SKY_11: BLACK,                        # background          gray 137 -> 0
    (228, 92, 16): (0, 136, 136),         # ground, brick, Goomba    115 -> 107
    (240, 208, 176): (0, 252, 252),       # their highlight          212 -> 198
}
CONDITIONS = ("control", "dark_sky", "inverted", "palette_1-2", "brightness_0.8")


def _swap(rgb: np.ndarray, table: dict) -> np.ndarray:
    key = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    out = rgb.copy()
    for (r, g, b), new in table.items():
        out[key == ((r << 16) | (g << 8) | b)] = new
    return out


def recolor(rgb: np.ndarray, condition: str) -> np.ndarray:
    """(H, W, 3) uint8 -> the same shape; never changes its input."""
    if condition == "control":
        return rgb
    if condition == "dark_sky":
        return _swap(rgb, {SKY_11: BLACK})
    if condition == "palette_1-2":
        return _swap(rgb, PALETTE_12)
    if condition == "inverted":           # then grayscale: 255 - gray (to within 1 level of rounding)
        return 255 - rgb
    if condition == "brightness_0.8":
        return (rgb.astype(np.uint16) * 4 // 5).astype(np.uint8)
    raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")


class RecolorObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, condition: str) -> None:
        super().__init__(env)
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
        self.condition = condition

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return recolor(observation, self.condition)


def make_recolored_env(condition: str, level: str = "1-1") -> gym.Env:
    """make_env with RecolorObservation between SkipFrame and the grayscale wrapper."""
    env = make_env(level=level)
    e = env
    while not isinstance(e, LumaGrayscaleObservation):
        e = e.env
    e.env = RecolorObservation(e.env, condition)
    return env
