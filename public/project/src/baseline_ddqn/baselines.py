"""Non-learning reference policies for stage 1: the performance floor under the DDQN.

All policies act on the same 2-action set as the DDQN (env.ACTIONS: 0 = right, 1 = right + A)
and are meant to run on the env from env.make_env(), so the frame skip, the observation pipeline
and the reward are identical to the DDQN's. They ignore the observation.

    random              uniform over {0, 1}, from its own seeded numpy RNG
    always_right        action 0 every step
    always_right_jump   action 1 every step (holding A: Mario jumps once, then only lands and
                        walks until A is released, so this is NOT "jump continuously")

Note: gym-super-mario-bros is deterministic given the action sequence, so a deterministic policy
replays the same episode every time (std = 0). It is still run for N episodes, so the numbers
line up with the other policies and any hidden nondeterminism would show up.
"""
from __future__ import annotations

import numpy as np

from .env import ACTIONS

N_ACTIONS = len(ACTIONS)


class Policy:
    """A policy maps an observation to an action index. `reset()` is called at each episode start."""

    name = "policy"
    deterministic = True

    def reset(self) -> None:  # most policies keep no per-episode state
        pass

    def act(self, observation) -> int:
        raise NotImplementedError


class RandomPolicy(Policy):
    """Uniform over the action set. The RNG is seeded once and carries over between episodes."""

    name = "random"
    deterministic = False

    def __init__(self, seed: int | None = None, n_actions: int = N_ACTIONS) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, observation) -> int:
        return int(self.rng.integers(self.n_actions))


class ConstantPolicy(Policy):
    """The same action every step."""

    def __init__(self, action: int, name: str) -> None:
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action}")
        self.action = int(action)
        self.name = name

    def act(self, observation) -> int:
        return self.action


POLICIES = ("random", "always_right", "always_right_jump")


def make_policy(name: str, seed: int | None = None) -> Policy:
    if name == "random":
        return RandomPolicy(seed)
    # looked up by buttons: with --actions simple7 / complex12, index 0 is NOOP
    if name == "always_right":
        return ConstantPolicy(ACTIONS.index(["right"]), name)
    if name == "always_right_jump":
        return ConstantPolicy(ACTIONS.index(["right", "A"]), name)
    raise ValueError(f"unknown policy {name!r}; choose from {POLICIES}")
