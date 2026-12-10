"""Deciders: text state in, one of the declared button options out (stage 9).

Each decider sees `state_text.describe(obs)` and picks one option of the current action set
(action_set.current(), chosen by --actions before the game is imported). No training.

    right   always presses "right": a check of the pipeline, not a result
    laya    convaiinnovations/laya (Apache 2.0, ModernBERT-large, 421M), local, GPU if available
"""
from __future__ import annotations

import time
from typing import Protocol

# What each button combination does, in words the model can match against the situation.
MEANING = {
    ("NOOP",): "press nothing: stand still, or let a jump fall straight down",
    ("right",): "walk right",
    ("right", "A"): "jump while moving right: get over an enemy, a small pit or a low wall ahead",
    ("right", "B"): "run right fast",
    ("right", "A", "B"): "running long jump to the right: clear a wide pit or a tall wall ahead",
    ("A",): "jump straight up: hit a block above, or let an enemy walk underneath",
    ("left",): "step back left: get away from an enemy that is too close",
    ("left", "A"): "jump to the left",
    ("left", "B"): "run left fast",
    ("left", "A", "B"): "running jump to the left",
    ("down",): "crouch, or enter a pipe below",
    ("up",): "climb a vine",
}


def option_names(actions: list) -> list[str]:
    """Stable names for the options, e.g. ['NOOP', 'right', 'right+A', ...]."""
    return ["+".join(a) for a in actions]


class Decider(Protocol):
    name: str

    def decide(self, text: str) -> int: ...


class RightDecider:
    name = "right"

    def __init__(self, actions: list) -> None:
        self.index = [list(a) for a in actions].index(["right"])

    def decide(self, text: str) -> int:
        return self.index


class LayaDecider:
    """One 'choice' question per decision; the answer is mapped back to the action index."""
    name = "laya"

    def __init__(self, actions: list, checkpoint: str = "convaiinnovations/laya") -> None:
        import laya  # imported here: the package is only needed for this decider

        self.model = laya.load(checkpoint)
        self.names = option_names(actions)
        self.question = {"buttons": {
            "type": "choice",
            "instructions": "Which buttons should Mario press now to get further right without dying?",
            "criteria": {n: MEANING[tuple(a)] for n, a in zip(self.names, actions)},
        }}
        self.latency_s: list[float] = []

    def decide(self, text: str) -> int:
        t = time.perf_counter()
        answer = self.model.predict(text, self.question)["answers"]["buttons"]["choice"]
        self.latency_s.append(time.perf_counter() - t)
        return self.names.index(answer)


def make(name: str, actions: list) -> Decider:
    if name == "right":
        return RightDecider(actions)
    if name == "laya":
        return LayaDecider(actions)
    raise SystemExit(f"unknown decider {name!r}: right, laya")
