"""Game memory (2 KB NES RAM) -> cell key. Three sizes, fixed before any result was seen.

    coarse   x//32, y//32, on-ground (2)
    medium   x//16, y//16, vertical state (3), speed (3), A held (2), enemy ahead within 64 px (dx//32 or none)
    fine     x//8,  y//8,  vertical state (3), speed (4), A held (2), enemy ahead within 96 px (dx//16 or none)

RAM addresses (selfcheck.check_ram tests them on a real rollout):
    x = 0x6D*256 + 0x86 (= info["x_pos"]); y = 0xB5*256 + 0xCE (page 1 = on screen, grows downwards)
    0x57 horizontal speed, signed (0..28 with our two actions)   0x9F vertical speed, signed (< 0 = up)
    0x1D float state (0 = on ground)   0x0A bit 7 = A was held on the last frame
    enemy slots i = 0..4: active 0x0F+i, x = (0x6E+i)*256 + 0x87+i

The A bit is the previous action as the game saw it (the game starts a jump only on a fresh press).
Reading it from RAM keeps the cell a pure function of the RAM, also after the evaluator's NOOP
prefix and its epsilon actions, which the policy is not told about.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import NamedTuple

import numpy as np

SIZES = ("coarse", "medium", "fine")
# own size first, then the coarser ones the evaluation policy falls back to in an unseen cell
FALLBACK = {"coarse": ("coarse",), "medium": ("medium", "coarse"), "fine": ("fine", "medium", "coarse")}

MEDIUM_SPEED = (10, 24)     # bucket edges: < 10, 10..23, >= 24 (28 is full walking speed)
FINE_SPEED = (4, 14, 24)
GROUND, RISING, FALLING = 0, 1, 2


class Features(NamedTuple):
    x: int
    y: int
    vertical: int           # GROUND, RISING or FALLING
    speed: int
    a_held: int
    enemy_dx: int | None    # distance to the nearest active enemy at or ahead of Mario's x


def _signed(v) -> int:
    v = int(v)
    return v - 256 if v > 127 else v


def features(ram: np.ndarray) -> Features:
    x = int(ram[0x6D]) * 256 + int(ram[0x86])
    y = min(int(ram[0xB5]) * 256 + int(ram[0xCE]), 1023)
    if ram[0x1D] == 0:
        vertical = GROUND
    else:
        vertical = RISING if _signed(ram[0x9F]) < 0 else FALLING
    enemy = None
    for i in range(5):
        if ram[0x0F + i]:
            dx = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i]) - x
            if dx >= 0 and (enemy is None or dx < enemy):
                enemy = dx
    return Features(x, y, vertical, _signed(ram[0x57]), int(ram[0x0A]) >> 7, enemy)


def cell_key(f: Features, size: str) -> int:
    """One int per cell."""
    if size == "coarse":
        return _pack(f.x // 32, f.y // 32, int(f.vertical == GROUND), 0, 0, 0)
    if size == "medium":
        enemy = 1 + f.enemy_dx // 32 if f.enemy_dx is not None and f.enemy_dx < 64 else 0
        return _pack(f.x // 16, f.y // 16, f.vertical, bisect_right(MEDIUM_SPEED, f.speed), f.a_held, enemy)
    if size == "fine":
        enemy = 1 + f.enemy_dx // 16 if f.enemy_dx is not None and f.enemy_dx < 96 else 0
        return _pack(f.x // 8, f.y // 8, f.vertical, bisect_right(FINE_SPEED, f.speed), f.a_held, enemy)
    raise ValueError(f"size must be one of {SIZES}, got {size!r}")


def _pack(x: int, y: int, vertical: int, speed: int, a: int, enemy: int) -> int:
    """Bit fields: x | y 7 bits | vertical 2 | speed 2 | A 1 | enemy 3."""
    return x << 15 | y << 8 | vertical << 6 | speed << 4 | a << 3 | enemy


def keys_for(ram: np.ndarray, sizes) -> list[int]:
    f = features(ram)
    return [cell_key(f, s) for s in sizes]
