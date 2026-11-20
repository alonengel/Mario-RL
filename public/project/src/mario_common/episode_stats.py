"""Per-episode, reward-independent statistics shared by both trainers and the evaluator.

The training reward differs between the stage-3 variants, so runs can only be compared on
quantities that do not depend on it. Every episode row (metrics.csv of both trainers, eval.csv)
therefore gets the same extra columns, APPENDED after the stage-2 columns (so the old columns keep
their position and values):

    default_return    the gym-super-mario-bros 9.1.0 default reward summed over the episode, for
                      EVERY variant (shaped runs: shaping.rewards' info["env_return"]; default runs:
                      the return itself, which is that reward)
    shaped_return     the shaped reward summed over the episode (empty for the default variant)
    shaped_<term>     the shaped reward's terms (progress, completion, death, stall, time), episode
                      sums; empty for the default variant
    stall_frac        share of agent steps WITHOUT a new best x in this episode (the first step
                      always counts as a new best; frame-level stall is in shaping's stall_frames)
    stall_tail        agent steps since the last new best x when the episode ended
    jump_frac         share of agent steps whose action was right+A (action 1); NOOP/eps actions in
                      evaluation count by the action actually sent
    time_left         the in-game clock (info["time"], 400 at the start of 1-1) at the episode end
    score_gain        in-game score gained in the episode (a fresh single-stage episode starts at 0)
    coins_gain        coins gained in the episode
    hack_flags        mario_common.hacking.flag_episode() names, ";"-separated (heuristics)

All of them come from the env's info dicts and the actions, so they mean the same in DDQN, PPO and
evaluation. They are also robust to a missing reset info (SB3's vector env does not hand the
reset info to the callback): best x then starts at the first step and score/coins at 0.
"""
from __future__ import annotations

from typing import Any, Mapping

from baseline_ddqn.env import ACTIONS
from shaping.rewards import SHAPED_TERMS

from .hacking import flag_episode

JUMP_ACTION = next(i for i, a in enumerate(ACTIONS) if "A" in a)  # right+A = 1

RETURN_COLUMNS = ["default_return", "shaped_return"] + [f"shaped_{t}" for t in SHAPED_TERMS]
INDICATOR_COLUMNS = ["stall_frac", "stall_tail", "jump_frac", "time_left", "score_gain", "coins_gain"]
EPISODE_STAT_COLUMNS = RETURN_COLUMNS + INDICATOR_COLUMNS + ["hack_flags"]


class EpisodeTracker:
    """Feed it every agent step of ONE episode; stats() gives the EPISODE_STAT_COLUMNS values."""

    def __init__(self, jump_action: int = JUMP_ACTION, shaping_config=None) -> None:
        self.jump_action = jump_action
        self.shaping_config = shaping_config  # for hacking.flag_episode's "unexplained_reward"
        self.begin()

    def begin(self, info: Mapping[str, Any] | None = None) -> None:
        """Start a new episode (call after reset; `info` = the reset info if available)."""
        self.steps = self.stall = self.tail = self.jumps = 0
        self.best: int | None = None
        self.score0 = int(info.get("score", 0) or 0) if info else 0
        self.coins0 = int(info.get("coins", 0) or 0) if info else 0
        self.last: Mapping[str, Any] = info or {}

    def step(self, action: int, info: Mapping[str, Any]) -> None:
        self.steps += 1
        x = info.get("x_pos")
        if x is not None:
            x = int(x)
            if self.best is None or x > self.best:
                self.best, self.tail = x, 0
            else:
                self.stall += 1
                self.tail += 1
        if int(action) == self.jump_action:
            self.jumps += 1
        self.last = info

    def stats(self, episode_return: float, max_x: int | None = None, flag_get: bool | None = None,
              end_reason: str | None = None, length: int | None = None) -> dict:
        """The extra columns for this episode. `episode_return` = the logged (training) return.

        max_x / flag_get / end_reason / length are only used for the hack_flags column (they are
        already columns of every table).
        """
        info, n = self.last, max(self.steps, 1)
        row: dict[str, Any] = {c: None for c in EPISODE_STAT_COLUMNS}
        if info.get("reward_variant") == "shaped":
            row["default_return"] = round(float(info["env_return"]), 4)
            row["shaped_return"] = round(float(info["shaped_return"]), 4)
            for t, v in info.get("shaped_components", {}).items():
                if f"shaped_{t}" in row:
                    row[f"shaped_{t}"] = round(float(v), 4)
        else:  # default variant (or an env without ShapedReward): the return IS the default reward
            row["default_return"] = round(float(episode_return), 4)
        row.update(
            stall_frac=round(self.stall / n, 4), stall_tail=self.tail, jump_frac=round(self.jumps / n, 4),
            time_left=int(info["time"]) if info.get("time") is not None else None,
            score_gain=int(info["score"]) - self.score0 if info.get("score") is not None else None,
            coins_gain=int(info["coins"]) - self.coins0 if info.get("coins") is not None else None,
        )
        full = {**row, "return": episode_return, "max_x": max_x if max_x is not None else self.best,
                "flag_get": flag_get if flag_get is not None else bool(info.get("flag_get", False)),
                "end_reason": end_reason, "length": length if length is not None else self.steps}
        row["hack_flags"] = ";".join(flag_episode(full, shaping_config=self.shaping_config))
        return row
