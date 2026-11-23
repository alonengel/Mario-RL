"""Environment for the stage-1 baseline: SuperMarioBros 9.1.0 + the tutorial's wrappers.

Pipeline (same order as the PyTorch tutorial):
    SuperMarioBros-<level>-v0          RGB (240, 256, 3) uint8, Gymnasium 5-tuple API
    JoypadSpace([["right"], ["right", "A"]])   2 discrete actions
    SkipFrame(4)                        repeat the action 4 frames, sum the reward
    GrayscaleObservation                (240, 256) uint8   (gymnasium 1.x)
    TorchResizeObservation(84, 84)      (84, 84) uint8     (see note below)
    FrameStackObservation(4)            (4, 84, 84) uint8  (gymnasium 1.x)

Reward: the 9.1.0 default reward, per emulator frame: progress only at a new best x, the clock
penalty, score/coin/power-up terms, death -25 and flag +50, the sum clipped to +-15 per frame, so
-60..+60 per agent step after SkipFrame(4). Components in info["reward_components"], details in
shaping/rewards.py. We do not reshape it here.

Notes on differences from the tutorial:
- Grayscale: gymnasium uses luma weights (0.2125, 0.7154, 0.0721) and rounds to uint8; the
  tutorial used torchvision's (0.2989, 0.587, 0.114) on floats. Visually equivalent.
- Resize: gymnasium 1.x ResizeObservation calls opencv (cv2). opencv-python-headless is now in
  requirements-common.txt, but it is not installed on the GTX 1080 venv. To get the same result on every
  machine we always resize with torch (bilinear, antialias=True, like the tutorial's
  torchvision T.Resize(antialias=True)) and round back to uint8. backend="cv2" switches to
  gymnasium's wrapper where opencv is installed; do not mix backends inside one experiment.
- Observations stay uint8 (0..255); the network divides by 255 (the tutorial's Normalize(0, 255)).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium.spaces import Box
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation

# The tutorial's action set: walk right, jump right.
ACTIONS = [["right"], ["right", "A"]]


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


class TorchResizeObservation(gym.ObservationWrapper):
    """Resize a (H, W) uint8 image with torch bilinear+antialias; returns uint8 (h, w)."""

    def __init__(self, env: gym.Env, shape: tuple[int, int] = (84, 84)) -> None:
        super().__init__(env)
        space = env.observation_space
        if not isinstance(space, Box) or len(space.shape) != 2 or space.dtype != np.uint8:
            raise TypeError(f"expected a 2-D uint8 Box (grayscale), got {space}")
        self.shape = tuple(int(s) for s in shape)
        self.observation_space = Box(low=0, high=255, shape=self.shape, dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(observation)).float()[None, None]  # 1,1,H,W
        x = F.interpolate(x, size=self.shape, mode="bilinear", antialias=True, align_corners=False)
        return x[0, 0].round_().clamp_(0, 255).to(torch.uint8).numpy()


def make_env(
    level: str = "1-1",
    seed: int | None = None,
    render_mode: str | None = None,
    skip: int = 4,
    size: int = 84,
    stack: int = 4,
    resize_backend: str = "torch",
) -> gym.Env:
    """Build the tutorial environment. Observation: (stack, size, size) uint8. 2 actions.

    `seed` seeds the env's RNG (first reset) and the action space; the caller still has to call
    `env.reset(seed=seed)` once, which train.py does.
    """
    import gym_super_mario_bros  # imported here so `import baseline_ddqn.net` needs no emulator
    from nes_py.wrappers import JoypadSpace

    kwargs = {"render_mode": render_mode} if render_mode is not None else {}
    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0", **kwargs)
    env = JoypadSpace(env, ACTIONS)
    env = SkipFrame(env, skip=skip)
    env = GrayscaleObservation(env, keep_dim=False)
    if resize_backend == "torch":
        env = TorchResizeObservation(env, (size, size))
    elif resize_backend == "cv2":
        from gymnasium.wrappers import ResizeObservation  # needs opencv-python(-headless)

        env = ResizeObservation(env, (size, size))
    else:
        raise ValueError(f"resize_backend must be 'torch' or 'cv2', got {resize_backend!r}")
    env = FrameStackObservation(env, stack_size=stack)
    if seed is not None:
        env.action_space.seed(seed)
    return env
