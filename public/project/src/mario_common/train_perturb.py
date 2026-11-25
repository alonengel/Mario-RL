"""Training-time perturbations for the stage-6 "train for transfer" novelty (all opt-in, off by default).

Both trainers' defaults never build anything from this module, so a run without the flags is
bit-identical to one from before it existed (checked in public/stages/stage-6-novelty/README.md).
Evaluation NEVER uses these: mario_common.evaluate builds its own env and RNGs, and the trainers
hand it only the eval flags (eps 0.05, mixed starts 0..30, seed 1000), so the score protocol of
stages 2-4 is unchanged.

TrainStarts   (--train-start-mode / --train-random-start-max) at every TRAINING episode reset, the
              evaluator's own random start (mario_common.evaluate._random_start, imported, not
              copied): k ~ U{0..max} prefix steps with the start mode's buttons ("mixed" = NOOP /
              right / right+A), redrawn if the prefix ends the episode. The prefix is the env's,
              not the agent's: its steps are not agent steps (no act(), no replay transition, not
              counted toward --total-steps, not in the episode's return / length / stats); the
              agent's episode starts at the state after the prefix. Totals: train_start_steps,
              train_start_redraws in summary.json.
StickyActions (--train-sticky P) at each agent step, with probability P the env repeats the
              previously EXECUTED action instead of the chosen one (Machado et al. 2018; same
              semantics as Alon's eval-time wrapper alon/compute/eval_variants.py: per agent step =
              4 frames, never on an episode's first step, prev = the action actually executed).
              The agent stores its CHOSEN action in replay (the stickiness is part of the env, as
              in ALE v5), the episode tracker sees the executed one. Total: sticky_repeats.

RNG: each perturbation draws from its own numpy Generator, np.random.default_rng([seed, TAG,
episode]) for training episode `episode` of run seed `seed`, so it never touches the agent's,
the global or the evaluator's RNG streams, and its state is a pure function of the episode
index. Snapshots are taken at episode boundaries, so a resume needs no saved state for these
two (the next episode rebuilds its Generator from its index): resume stays bit-identical.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .evaluate import START_MODES, _random_start, _register_noop

TAG_START = 0x5354   # "ST": training random starts
TAG_STICKY = 0x534B  # "SK": training sticky actions
TAG_AUG = 0x4147     # "AG": DDQN replay-batch augmentation (baseline_ddqn.augment)

TRAIN_START_MODES = ("none", *START_MODES)


def derived_seed(seed: int, tag: int, *more: int) -> int:
    """A 31-bit seed for an extra RNG stream, a pure function of (seed, tag, *more)."""
    return int(np.random.SeedSequence([int(seed), int(tag), *map(int, more)]).generate_state(1)[0] & 0x7FFFFFFF)


def episode_rng(seed: int, tag: int, episode: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(tag), int(episode)])


class TrainStarts:
    """reset(episode) = the evaluator's random start, seeded per training episode."""

    def __init__(self, env: gym.Env, seed: int, mode: str, max_steps: int) -> None:
        if mode not in START_MODES:
            raise ValueError(f"train start mode must be one of {START_MODES}, got {mode!r}")
        if max_steps < 0:
            raise ValueError(f"train random start max must be >= 0, got {max_steps}")
        self.env, self.seed, self.mode, self.max_steps = env, int(seed), mode, int(max_steps)
        self.n_actions = int(env.action_space.n)
        if self.max_steps > 0 and mode != "actions":
            _register_noop(env)  # NOOP for the prefix only; the agent's action space is unchanged

    def reset(self, episode: int) -> tuple[np.ndarray, dict, int, int]:
        """(obs, info, prefix steps, redraws) for training episode `episode`."""
        rng = episode_rng(self.seed, TAG_START, episode)
        obs, info, k, redraws, _ = _random_start(self.env, rng, self.n_actions, self.max_steps, self.mode)
        return obs, info, k, redraws

    def describe(self) -> dict[str, Any]:
        return {"mode": self.mode, "random_start_max": self.max_steps,
                "rng": f"np.random.default_rng([seed, {TAG_START:#x}, episode])",
                "prefix": "mario_common.evaluate._random_start; not agent steps, not stored in replay"}


class StickyActions:
    """Per-episode sticky actions: begin(episode) at each episode start, then executed = self(chosen)."""

    def __init__(self, seed: int, prob: float) -> None:
        if not 0.0 < prob < 1.0:
            raise ValueError(f"sticky probability must be in (0, 1), got {prob}")
        self.seed, self.prob = int(seed), float(prob)
        self.rng: np.random.Generator | None = None
        self.prev: int | None = None
        self.repeats = 0

    def begin(self, episode: int) -> None:
        self.rng = episode_rng(self.seed, TAG_STICKY, episode)
        self.prev = None

    def __call__(self, action: int) -> int:
        if self.prev is not None and self.rng.random() < self.prob:
            action = self.prev
            self.repeats += 1
        self.prev = int(action)
        return self.prev

    def describe(self) -> dict[str, Any]:
        return {"prob": self.prob, "per": "agent step (4 frames)", "repeat": "previously executed action",
                "replay_action": "chosen", "rng": f"np.random.default_rng([seed, {TAG_STICKY:#x}, episode])"}
