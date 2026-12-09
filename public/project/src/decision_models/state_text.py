"""The game state as text, for decision models that read text (stage 9).

Input: the object-grid observation (stack, 13, 16) uint8 of `make_env(obs_type="grid")`:
0 empty, 1 solid, 2 enemy, 3 Mario (see object_grid.grid). The last frame is the current screen,
the one before it gives the direction Mario is moving.

Output: a few plain sentences (where Mario is, what is ahead) followed by the current grid drawn
with one character per cell. Short enough for a 512-token model.
"""
from __future__ import annotations

import numpy as np

EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
CHARS = {EMPTY: ".", SOLID: "#", ENEMY: "E", MARIO: "M"}
AHEAD = 8  # columns looked at to the right of Mario


def _mario(frame: np.ndarray) -> tuple[int, int] | None:
    """(lowest row, column) of Mario's cells, or None when he is off the grid."""
    rows, cols = np.nonzero(frame == MARIO)
    if rows.size == 0:
        return None
    i = int(np.argmax(rows))
    return int(rows[i]), int(cols[i])


def _ahead(frame: np.ndarray, row: int, col: int) -> list[str]:
    """Sentences about the next AHEAD columns: enemy, wall, pit."""
    out = []
    n_rows, n_cols = frame.shape
    cols = range(col + 1, min(n_cols, col + 1 + AHEAD))
    for c in cols:
        rows = np.nonzero(frame[:, c] == ENEMY)[0]
        if rows.size:
            dr = int(rows[np.argmin(np.abs(rows - row))]) - row
            where = "at Mario's height" if abs(dr) <= 1 else ("above Mario" if dr < 0 else "below Mario")
            out.append(f"Nearest enemy ahead: {c - col} tiles to the right, {where}.")
            break
    else:
        behind = [c for c in range(max(0, col - 3), col) if (frame[:, c] == ENEMY).any()]
        out.append("Enemy close behind Mario." if behind else "No enemy ahead.")
    for c in cols:
        if frame[row, c] == SOLID:
            top = row
            while top > 0 and frame[top - 1, c] == SOLID:
                top -= 1
            out.append(f"Wall ahead: {c - col} tiles to the right, {row - top + 1} tiles high.")
            break
    else:
        out.append("No wall ahead at Mario's height.")
    ground = n_rows - 1
    for c in cols:
        if frame[ground, c] != SOLID and frame[ground - 1, c] != SOLID:
            width = 1
            while c + width < n_cols and frame[ground, c + width] != SOLID and frame[ground - 1, c + width] != SOLID:
                width += 1
            out.append(f"Pit ahead: {c - col} tiles to the right, {width} tiles wide.")
            break
    else:
        out.append("No pit ahead.")
    return out


def describe(obs: np.ndarray) -> str:
    """Text for one decision. `obs` is (stack, 13, 16) uint8, oldest frame first."""
    obs = np.asarray(obs)
    now, before = obs[-1], obs[-2] if obs.shape[0] > 1 else obs[-1]
    lines = ["Super Mario Bros. Mario must get as far right as possible without dying.",
             "Touching an enemy from the side kills Mario; landing on it from above is safe. Falling into a pit kills Mario."]
    pos = _mario(now)
    if pos is None:
        lines.append("Mario is not on the screen grid (high in a jump, or falling).")
    else:
        row, col = pos
        below = now[row + 1, col] if row + 1 < now.shape[0] else EMPTY
        lines.append("Mario is standing on the ground." if below == SOLID else "Mario is in the air.")
        prev = _mario(before)
        if prev is not None:
            dy, dx = row - prev[0], col - prev[1]
            move = []
            if dy < 0:
                move.append("rising")
            elif dy > 0:
                move.append("falling")
            if dx > 0:
                move.append("moving right")
            elif dx < 0:
                move.append("moving left")
            if move:
                lines.append("Mario is " + " and ".join(move) + ".")
        lines += _ahead(now, row, col)
    lines.append("Screen (# solid, E enemy, M Mario, . empty; Mario faces right):")
    lines += ["".join(CHARS[int(v)] for v in r) for r in now]
    return "\n".join(lines)
