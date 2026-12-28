"""obs_type "pixram" (J17): the normal 4 gray 84x84 frames PLUS the 5 numbers the exact planner reads.

    observation (5, 84, 84) uint8
        channels 0-3   exactly the obs_type "pixels" stack (grayscale -> resize -> 4-frame stack)
        channel  4     the RAM plane: 5 horizontal bands of 16 rows, band k = rows 16k..16k+15 filled
                       with number k (below), rows 80-83 are 0

The 5 numbers come from cell_solver.cells.features(ram), the same RAM reads behind the exact planner's
"fine" cell (cell_solver/cells.py), but raw, not rounded into cells. They are read from the RAM after
the last emulator frame of the step, i.e. the same moment as the newest frame (channel 3). Fixed scales
(each value is clipped to 0..255; nothing is fitted to data):

    band 0  x       Mario's LEVEL x in pixels (0x6D*256 + 0x86 = info["x_pos"]) // 16, clip 255.
                    One step per 16-px tile; covers x < 4096 px (1-1's flag is at about x 3160 -> 197).
                    Level x, not screen x: the screen x is already in the pixels; the planner keys on the
                    level x. Not mod 256, so it never wraps.
    band 1  y       Mario's screen y in pixels: features.y - 256 (page 1 = on screen, 0xCE), clip 0..255.
                    Above the screen (page 0) -> 0, below it (page >= 2, falling into a pit) -> 255.
                    Grows downwards, like the screen.
    band 2  speed   horizontal speed 0x57, signed: 128 + 2 * speed, clip 0..255. 128 = standing still,
                    > 128 = moving right. Walking speed 24-28 -> 176-184, full running speed (B, 12
                    buttons; 48 measured on 1-1 by pixram_check) -> 224; covers -64..63.
    band 3  air     255 if Mario is off the ground (float state 0x1D != 0, i.e. features.vertical is
                    RISING or FALLING), else 0.
    band 4  enemy   horizontal distance in pixels to the nearest active enemy slot at or ahead of Mario
                    (features.enemy_dx, slots 0x0F+i, x 0x6E+i:0x87+i), clip 254; 255 if there is none.

The network divides every channel by 255 like the pixels, so the plane enters as 0..1 numbers that a
convolution sees as flat bands. The frame stack has 4 frames; the plane is one (the current one), and
CompactReplayBuffer stores it as an extra non-stacked channel (extra=PIXRAM_EXTRA).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from cell_solver.cells import GROUND, features

N_NUMBERS = 5
BAND = 16                 # rows per number
PIXRAM_EXTRA = 1          # trailing non-stacked channels (the RAM plane)
NAMES = ("x_level_div16", "y_screen", "speed_128_plus_2v", "air_255", "enemy_dx_255_none")


def ram_numbers(ram: np.ndarray) -> np.ndarray:
    """The 5 numbers of the module docstring, scaled to uint8 (5,)."""
    f = features(ram)
    x = min(f.x // 16, 255)
    y = min(max(f.y - 256, 0), 255)
    speed = min(max(128 + 2 * f.speed, 0), 255)
    air = 0 if f.vertical == GROUND else 255
    enemy = 255 if f.enemy_dx is None else min(f.enemy_dx, 254)
    return np.array([x, y, speed, air, enemy], dtype=np.uint8)


def ram_plane(ram: np.ndarray, size: int = 84) -> np.ndarray:
    """(size, size) uint8 plane: band k (rows 16k..16k+15) = number k, the rest 0."""
    plane = np.zeros((size, size), dtype=np.uint8)
    plane[:N_NUMBERS * BAND] = np.repeat(ram_numbers(ram), BAND)[:, None]
    return plane


def plane_numbers(plane: np.ndarray) -> np.ndarray:
    """Inverse of ram_plane: the 5 numbers (first column of each band)."""
    return np.asarray(plane)[::BAND, 0][:N_NUMBERS].copy()


def describe_pixram(resize_backend: str = "torch") -> dict:
    """summary.json config.env entries of a pixram run."""
    return {"obs_type": "pixram", "skip": 4, "grayscale": True, "resize": 84, "stack": 4,
            "resize_backend": resize_backend, "ram_plane": {"channel": 4, "band_rows": BAND, "numbers": list(NAMES)}}


class PixRamObservation(gym.ObservationWrapper):
    """On top of the pixels' FrameStackObservation: (4, 84, 84) -> (5, 84, 84), channel 4 = ram_plane."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        k, h, w = env.observation_space.shape
        if h != w:
            raise ValueError(f"expected square frames, got {h}x{w}")
        self._size = h
        self.observation_space = Box(low=0, high=255, shape=(k + PIXRAM_EXTRA, h, w), dtype=np.uint8)

    def observation(self, observation) -> np.ndarray:
        plane = ram_plane(self.env.unwrapped.ram, self._size)
        return np.concatenate([np.asarray(observation, dtype=np.uint8), plane[None]], axis=0)
