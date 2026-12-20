"""Master-table evaluation helpers (stage 8): dark sky for any observation type, and vietnh1009's agent.

    env = recolored_env("dark_sky", "1-1", obs_type="color")       # our networks, gray or color
    pol, make_env_fn = load_viet(weights, level, condition="dark_sky")  # the published 1-1 agent

Where the recolor sits: directly on top of SkipFrame, i.e. on the RGB emulator frame, before any of the
network's own preprocessing. For obs_type "pixels" this is exactly innovation_eval.recolor.make_recolored_env
(between SkipFrame and the grayscale step); for "color" it is between SkipFrame and ColorResize, so the color
network sees an RGB frame whose sky pixels (104, 136, 252) are black (0, 0, 0) in all three channels.
For vietnh1009's agent the recolor is between JoypadSpace and its own frame-skip wrapper: every emulator frame
is recolored before its gray conversion (cv2 RGB2GRAY), resize and max-of-last-two.

Nothing here imports torch at import time.
"""
from __future__ import annotations

import gymnasium as gym

VIET_SOURCE = ("public/experiments/stage-8-levels/2026-12-08_researchers/eval_same_noise.py (commit 9778236), "
               "itself a re-implementation of vietnh1009/Super-mario-bros-PPO-pytorch src/env.py + src/model.py (MIT)")


def recolored_env(condition: str | None, level: str = "1-1", obs_type: str = "pixels") -> gym.Env:
    """baseline_ddqn.env.make_env(level, obs_type) with RecolorObservation(condition) on top of SkipFrame.

    condition None or "plain": the unmodified make_env (no wrapper at all)."""
    from baseline_ddqn.env import SkipFrame, make_env
    from innovation_eval.recolor import RecolorObservation

    env = make_env(level=level, obs_type=obs_type)
    if condition in (None, "plain"):
        return env
    e = env
    while not isinstance(e.env, SkipFrame):
        e = e.env
    e.env = RecolorObservation(e.env, condition)
    return env


# --- vietnh1009's PPO agent ------------------------------------------------------------------------
# Copied from eval_same_noise.py (see VIET_SOURCE) as far as needed; only the weights file is loaded
# (torch.load(weights_only=True)), and it is never copied into git. Behaviour is unchanged:
# - the joypad holds [right], [right+A] first, then the 7 SIMPLE_MOVEMENT buttons; the policy's action k
#   is joypad index 2 + k, and the wrapper reports Discrete(2), so the evaluator's random start and
#   epsilon presses come from the same 2 buttons (right, right+A) our 2-button agents get
#   ("same noise"). NOOP in the mixed start is the evaluator's extra key, registered on the JoypadSpace.
# - frames: cv2 RGB2GRAY, cv2.resize to 84x84 (default bilinear), / 255, the max of the last 2 of 4
#   skipped frames, a stack of 4 (float32); reset fills the stack with the first frame.
# - network: 4 x (conv 3x3 stride 2 pad 1 + ReLU), linear 512, actor head; the action is argmax.
VIET_S7 = [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"], ["left"]]


def make_viet_env(level: str, condition: str | None = None, noise7: bool = False) -> gym.Env:
    """noise7=False: eval_same_noise.py's 2-button disturbances (right, right+A). noise7=True: the joypad holds only
    the 7 SIMPLE_MOVEMENT buttons (same order as action_set simple7) and the random start / epsilon presses come
    from those 7, exactly as for our 7-button agents and the simple7 random reference (added 2026-12-10)."""
    import cv2
    import gym_super_mario_bros
    import numpy as np
    from nes_py.wrappers import JoypadSpace

    class V(gym.Wrapper):   # his frames: gray, 84x84, max of the last 2 of 4 frames, stack of 4
        def __init__(s, e):
            super().__init__(e)
            s.st = None
            s.action_space = gym.spaces.Discrete(7 if noise7 else 2)   # the random presses the evaluator draws from

        def g(s, f):
            return cv2.resize(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY), (84, 84)) / 255.0

        def reset(s, **k):
            o, i = s.env.reset(**k)
            s.st = np.stack([s.g(o)] * 4).astype(np.float32)
            return s.st, i

        def step(s, a):
            tot, last = 0.0, []
            for n in range(4):
                o, r, te, tr, i = s.env.step(a)
                tot += float(r)
                if n >= 2:
                    last.append(s.g(o))
                if te or tr:
                    return s.st, tot, te, tr, i
            s.st = np.concatenate([s.st[1:], np.maximum(*last)[None]]).astype(np.float32)
            return s.st, tot, te, tr, i

    pad = VIET_S7 if noise7 else [["right"], ["right", "A"]] + VIET_S7
    base = JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0"), pad)
    if condition not in (None, "plain"):
        from innovation_eval.recolor import RecolorObservation

        base = RecolorObservation(base, condition)   # on every emulator frame, before his gray conversion
    return V(base)


def load_viet_policy(weights, offset: int = 2):
    """weights: vietnh1009's <world>_<stage>.pt (a state_dict). Returns obs -> joypad index (offset + argmax):
    offset 2 for make_viet_env(noise7=False), 0 for noise7=True."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    na = sd["actor_linear.weight"].shape[0]
    if na != 7:
        raise ValueError(f"{weights}: {na} actions, only the 7-button networks are supported")

    @torch.no_grad()
    def pol(o):
        x = torch.from_numpy(np.asarray(o))[None]
        for c in ("conv1", "conv2", "conv3", "conv4"):
            x = F.relu(F.conv2d(x, sd[c + ".weight"], sd[c + ".bias"], stride=2, padding=1))
        x = F.linear(x.flatten(1), sd["linear.weight"], sd["linear.bias"])
        return offset + int(F.linear(x, sd["actor_linear.weight"], sd["actor_linear.bias"]).argmax())

    return pol
