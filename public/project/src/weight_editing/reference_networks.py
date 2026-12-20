"""Two hand-designed networks for arm C2 (write from zero), fixed on 2026-12-13, before the first attempt: the yardsticks
between "always right" and the trained map agents. Written by a language model that knew this project (a review agent),
in one go and never tuned. The editing agent must not see this file.

    hop      1 hidden unit: hold A, release it on landing. It ignores walls, enemies and pits
    hazard   3 hidden units: hop only next to a wall, an enemy or a pit

    weight_editing.py reference --out DIR       writes DIR/hop.npz and DIR/hazard.npz; score them with final --npz"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import action_set

from .common import to_arrays, zero_checkpoint

EMPTY, SOLID, ENEMY, MARIO = range(4)
RIGHT, JUMP = action_set.current().index(["right"]), action_set.default_action()
NEW, BEFORE = 12, 8  # first input channel of the newest map and of the one before it


def grounded(w: dict) -> None:
    """Conv 1 filters 0 and 1: Mario with something solid below him, now and one decision ago."""
    for k, frame in ((0, NEW), (1, BEFORE)):
        w["1.weight"][k, frame + MARIO, 1, 1] = w["1.weight"][k, frame + SOLID, 2, 1] = 1
        w["1.bias"][k] = -1


def finish(w: dict, filters: int) -> dict:
    """Conv 3 passes the filters on (each input cell falls in exactly one output cell); hidden 0 = just landed."""
    for k in range(filters):
        w["3.weight"][k, k, 1:3, 1:3] = 1
    w["6.weight"][0, :56], w["6.weight"][0, 56:112] = 1, -1
    w["8.weight"][JUMP, 0] = -10
    if len(action_set.current()) > 2:  # the same two-button player: every other button set can never win
        w["8.bias"][[i for i in range(len(action_set.current())) if i not in (RIGHT, JUMP)]] = -1000
    return w


def hop() -> dict:
    w = to_arrays(zero_checkpoint())
    grounded(w)
    w["8.bias"][JUMP] = 1
    return finish(w, 2)


def hazard() -> dict:
    w = to_arrays(zero_checkpoint())
    grounded(w)
    c, b = w["1.weight"], w["1.bias"]
    c[2, NEW + MARIO, 1, 1] = 1                                     # Mario
    c[3, NEW + MARIO, 1, 0] = 2                                     # Mario with a wall or an enemy 1 or 2 cells ahead
    c[3, NEW + SOLID, 1, 1:] = c[3, NEW + ENEMY, 1, 1:] = 1
    b[3] = -2
    c[4, NEW + MARIO, 1, 0], c[4, NEW + EMPTY, 2, 1], c[4, NEW + SOLID, 2, 0], b[4] = 2, 1, 1, -3  # at the edge of a pit
    w["6.weight"][1, 3 * 56:5 * 56] = 1                             # hidden 1: one of these two
    w["6.weight"][2, 2 * 56:3 * 56], w["6.weight"][2, :56] = 1, -1  # hidden 2: in the air
    w["8.weight"][JUMP, 1:3], w["8.bias"][RIGHT] = (5, 3), 1
    return finish(w, 5)


REFERENCES = {"hop": hop, "hazard": hazard}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_editing.py reference", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    out = Path(p.parse_args(argv).out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in REFERENCES.items():
        np.savez_compressed(out / f"{name}.npz", **fn())
        print(out / f"{name}.npz")
    return 0
