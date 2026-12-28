"""Environment for the stage-1 baseline: SuperMarioBros 9.1.0 + the tutorial's wrappers.

Pipeline (same order as the PyTorch tutorial):
    SuperMarioBros-<level>-v0          RGB (240, 256, 3) uint8, Gymnasium 5-tuple API
    JoypadSpace([["right"], ["right", "A"]])   2 discrete actions
    SkipFrame(4)                        repeat the action 4 frames, sum the reward
    LumaGrayscaleObservation            (240, 256) uint8   (bit-identical to gymnasium 1.x
                                                            GrayscaleObservation, see below)
    TorchResizeObservation(84, 84)      (84, 84) uint8     (resize_backend="torch", the default)
      or gymnasium ResizeObservation    (84, 84) uint8     (resize_backend="cv2", a SEPARATE config)
    FrameStackObservation(4)            (4, 84, 84) uint8  (gymnasium 1.x)

Reward: the 9.1.0 default reward, per emulator frame: progress only at a new best x, the clock
penalty, score/coin/power-up terms, death -25 and flag +50, the sum clipped to +-15 per frame, so
-60..+60 per agent step after SkipFrame(4). Components in info["reward_components"], details in
shaping/rewards.py. We do not reshape it here.

Notes on differences from the tutorial:
- Grayscale: gymnasium's GrayscaleObservation computes
  np.sum(np.multiply(obs, [0.2125, 0.7154, 0.0721]), axis=-1).astype(np.uint8) in float64, i.e. it
  TRUNCATES the luma (no rounding); the tutorial used torchvision's (0.2989, 0.587, 0.114).
  Visually equivalent. Since the perf work (baruh/perf/PLAN.md, A3) the same function is computed
  by LumaGrayscaleObservation with a 2**24-entry uint8 lookup table (one gather per pixel, ~4.5x
  faster than the float64 multiply+sum). The table is the exact integer floor
  (2125 r + 7154 g + 721 b) // 10000, except on the 1,722 colours where that value is an exact
  integer: there float64 can land just below it, so the table holds gymnasium's own float64 result
  (63 of those colours are one level lower than the exact floor). Everywhere else the exact value
  is >= 1e-4 away from an integer while float64's error is < 1e-12, so the floors agree. Checked
  over all 2**24 colours against gymnasium's wrapper (baseline_ddqn.selftest). Observations are
  therefore bit-identical to the gymnasium wrapper: stage-1/2 runs and checkpoints are unaffected.
- Resize: the default resize is torch (bilinear, antialias=True, like the tutorial's
  torchvision T.Resize(antialias=True)), rounded back to uint8. That was chosen when opencv was
  missing on the GTX 1080 venv; opencv-python-headless (in requirements-common.txt) is installed in
  the mario-cu126 venv now, but torch stays the default so existing runs and checkpoints keep the
  exact same pixels. resize_backend="cv2" uses gymnasium's ResizeObservation (cv2.resize with
  INTER_AREA). Its pixels DIFFER from the torch resize (mean |diff| ~1.8 grey levels on 1-1, ~2.8 on
  1-2, edges up to 55-70; baruh/perf/PLAN.md section 8.2), so a cv2 run is a separate, labelled config:
  never compare it against, or continue it from, torch-resize runs or checkpoints.
- torch is imported lazily, only by TorchResizeObservation. With resize_backend="cv2" building
  and stepping this env does not import torch (an env worker can stay torch-free; SB3's own
  SubprocVecEnv worker module still imports torch, see ppo_sb3.train).
- Observations stay uint8 (0..255); the network divides by 255 (the tutorial's Normalize(0, 255)).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from gymnasium.wrappers import FrameStackObservation

import action_set

# The tutorial's action set: walk right, jump right.
# --actions simple7 (action_set.py) replaces it.
ACTIONS = action_set.current()
RESIZE_BACKENDS = ("torch", "cv2")

# gymnasium 1.x GrayscaleObservation's weights (float64), used only to fill the tie entries.
_GYM_LUMA = np.array([0.2125, 0.7154, 0.0721])
_LUMA_INT = (2125, 7154, 721)  # the same weights x 10000, exact integers
_GRAY_LUT: np.ndarray | None = None


def _build_gray_lut() -> np.ndarray:
    """uint8 table over all 2**24 RGB colours (key r<<16 | g<<8 | b) equal to gymnasium's grayscale."""
    wr, wg, wb = _LUMA_INT
    gb = np.arange(1 << 16, dtype=np.uint32)
    base = (gb >> 8) * wg + (gb & 255) * wb
    lut = np.empty(1 << 24, dtype=np.uint8)
    ties = []
    for r in range(256):
        n = base + r * wr                       # exact numerator, < 2**22
        q = n // 10000
        lut[r << 16:(r + 1) << 16] = q
        tie = np.flatnonzero(q * 10000 == n)    # the exact luma is an integer
        if tie.size:
            ties.append(tie.astype(np.uint32) + (r << 16))
    keys = np.concatenate(ties)
    rgb = np.stack([keys >> 16, (keys >> 8) & 255, keys & 255], axis=-1).astype(np.uint8)
    lut[keys] = np.sum(np.multiply(rgb, _GYM_LUMA), axis=-1).astype(np.uint8)  # gymnasium's expression
    return lut


def gray_lut() -> np.ndarray:
    """The shared grayscale table (16 MiB, built once per process on first use, ~0.03 s)."""
    global _GRAY_LUT
    if _GRAY_LUT is None:
        _GRAY_LUT = _build_gray_lut()
    return _GRAY_LUT


def luma_gray(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) uint8 RGB -> (...) uint8, bit-identical to gymnasium's GrayscaleObservation."""
    key = rgb[..., 0].astype(np.uint32) << 16
    key |= rgb[..., 1].astype(np.uint32) << 8
    key |= rgb[..., 2]
    return gray_lut()[key]


class SkipFrame(gym.Wrapper):
    """Repeat the action `skip` times and sum the rewards (tutorial SkipFrame, 5-tuple API)."""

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
            if terminated or truncated:  # the tutorial only checked `done`; truncation also ends
                break
        return obs, total_reward, terminated, truncated, info


class LumaGrayscaleObservation(gym.ObservationWrapper):
    """(H, W, 3) uint8 -> (H, W) uint8; the same pixels as gymnasium's GrayscaleObservation(keep_dim=False)."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        space = env.observation_space
        if (not isinstance(space, Box) or len(space.shape) != 3 or space.shape[-1] != 3
                or space.dtype != np.uint8 or not (np.all(space.low == 0) and np.all(space.high == 255))):
            raise TypeError(f"expected an RGB uint8 Box (H, W, 3) with bounds 0..255, got {space}")
        self.observation_space = Box(low=0, high=255, shape=space.shape[:2], dtype=np.uint8)
        gray_lut()  # build now, not on the first step

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return luma_gray(observation)


class TorchResizeObservation(gym.ObservationWrapper):
    """Resize a (H, W) uint8 image with torch bilinear+antialias; returns uint8 (h, w)."""

    def __init__(self, env: gym.Env, shape: tuple[int, int] = (84, 84)) -> None:
        super().__init__(env)
        import torch  # lazy: only the torch backend needs it
        import torch.nn.functional as F

        self._torch, self._F = torch, F
        space = env.observation_space
        if not isinstance(space, Box) or len(space.shape) != 2 or space.dtype != np.uint8:
            raise TypeError(f"expected a 2-D uint8 Box (grayscale), got {space}")
        self.shape = tuple(int(s) for s in shape)
        self.observation_space = Box(low=0, high=255, shape=self.shape, dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(observation)).float()[None, None]  # 1,1,H,W
        x = self._F.interpolate(x, size=self.shape, mode="bilinear", antialias=True, align_corners=False)
        return x[0, 0].round_().clamp_(0, 255).to(torch.uint8).numpy()


class ColorResize(gym.ObservationWrapper):
    """RGB frame (H, W, 3) -> (3, size, size) uint8, area average (cv2)."""

    def __init__(self, env: gym.Env, size: int) -> None:
        super().__init__(env)
        import cv2

        self._cv2, self._size = cv2, (size, size)
        self.observation_space = Box(low=0, high=255, shape=(3, size, size), dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        small = self._cv2.resize(np.asarray(observation), self._size, interpolation=self._cv2.INTER_AREA)
        return np.ascontiguousarray(small.transpose(2, 0, 1))


class ColorStack(gym.ObservationWrapper):
    """(frames, 3, H, W) -> (frames * 3, H, W), oldest frame first."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        f, c, h, w = env.observation_space.shape
        self._shape = (f * c, h, w)
        self.observation_space = Box(low=0, high=255, shape=self._shape, dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.asarray(observation).reshape(self._shape)


def add_preprocessing(env: gym.Env, size: int = 84, stack: int = 4, resize_backend: str = "torch",
                      obs_type: str = "pixels") -> gym.Env:
    """grayscale -> resize -> frame stack, on top of SkipFrame (shared by make_env and make_shaped_env).

    obs_type="grid" (stage 7): object grid from RAM -> frame stack, (stack, 13, 16); size and
    resize_backend are then unused.
    obs_type="pixram" (J17): the "pixels" stack + one RAM plane, (stack + 1, size, size) (baseline_ddqn.pixram)."""
    if obs_type == "pixram":
        from .pixram import PixRamObservation

        return PixRamObservation(add_preprocessing(env, size=size, stack=stack, resize_backend=resize_backend))
    if obs_type == "grid":
        from object_grid.grid import ObjectGridObservation

        return FrameStackObservation(ObjectGridObservation(env), stack_size=stack)
    if obs_type == "color":   # stage 8: the same 84x84 frames, but RGB: 4 frames x 3 colors = (12, 84, 84)
        return ColorStack(FrameStackObservation(ColorResize(env, size), stack_size=stack))
    if obs_type != "pixels":
        raise ValueError(f"obs_type must be 'pixels', 'grid', 'color' or 'pixram', got {obs_type!r}")
    if resize_backend not in RESIZE_BACKENDS:
        raise ValueError(f"resize_backend must be 'torch' or 'cv2', got {resize_backend!r}")
    env = LumaGrayscaleObservation(env)
    if resize_backend == "torch":
        env = TorchResizeObservation(env, (size, size))
    else:
        from gymnasium.wrappers import ResizeObservation  # cv2.resize INTER_AREA; needs opencv

        env = ResizeObservation(env, (size, size))
    return FrameStackObservation(env, stack_size=stack)


def make_env(
    level: str = "1-1",
    seed: int | None = None,
    render_mode: str | None = None,
    skip: int = 4,
    size: int = 84,
    stack: int = 4,
    resize_backend: str = "torch",
    obs_type: str = "pixels",
) -> gym.Env:
    """Build the tutorial environment. Observation: (stack, size, size) uint8. 2 actions.

    obs_type="grid": (stack, 13, 16) uint8 object grids instead (object_grid.grid).
    obs_type="pixram": (stack + 1, size, size): the pixels + the RAM plane (baseline_ddqn.pixram).

    `seed` seeds the env's RNG (first reset) and the action space; the caller still has to call
    `env.reset(seed=seed)` once, which train.py does.
    """
    import gym_super_mario_bros  # imported here so `import baseline_ddqn.net` needs no emulator
    from nes_py.wrappers import JoypadSpace

    if resize_backend not in RESIZE_BACKENDS:  # fail before the emulator starts
        raise ValueError(f"resize_backend must be 'torch' or 'cv2', got {resize_backend!r}")
    kwargs = {"render_mode": render_mode} if render_mode is not None else {}
    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0", **kwargs)
    env = JoypadSpace(env, ACTIONS)
    env = SkipFrame(env, skip=skip)
    env = add_preprocessing(env, size=size, stack=stack, resize_backend=resize_backend, obs_type=obs_type)
    if seed is not None:
        env.action_space.seed(seed)
    return env
