"""read_grid(ram): what is on the screen, as a (13, 16) uint8 grid of object classes.

    0 EMPTY   1 SOLID (anything Mario can stand on or bump into)   2 ENEMY   3 MARIO

The 13 rows are the 16-px tile rows below the HUD (screen y 32..239), the 16 columns the 256-px screen.

Alignment. The screen scrolls by the pixel, tiles are 16 px. The grid is snapped to whole tiles: column
c is the tile at level x = screen_left + 16*c + 8, i.e. tile column T0 + c with T0 = (screen_left + 8)
// 16, so it is at most 8 px off the pixels. Mario, enemies and lifts are put in the LEVEL tile that
holds their body's centre, so "Mario is 2 tiles from the pipe" is exact and only the window is rounded.

Tiles: the block buffer 0x500-0x69F, two 13x16 pages, the array the game itself collides with. It
holds no scenery (clouds, hills and bushes are never written to it). A nonzero byte is SOLID, except:
    0x5F 0x60            hidden blocks (invisible; solid only from below)
    0xC2 0xC3            coins
    0xC5                 the axe (castles)
    0x24-0x3F            climbable: flagpole 0x24 0x25, vine 0x26
(also 0x6D-0x7F, 0x8A-0xBF, 0xC6-0xFF: "climbable" in the game's collision code; no such tile exists).

Enemy slots 0-4: active 0x0F+i, type 0x16+i, state 0x1E+i, x 0x6E+i:0x87+i, y 0xB6+i:0xCF+i.
    type in ENEMY_TYPES   ENEMY, 1 cell: the centre of the lower 16x16 px (x + 8, y + 16)
    type in LIFT_TYPES    SOLID: moving platforms, 3 tiles wide (2 in castles and late worlds)
    anything else         not drawn: power-ups 0x2E (slot 5 anyway), vine 0x2F, flags 0x30-0x31,
                          jumpspring 0x32 (its tiles 0x67/0x68 are SOLID already), warp zone 0x34,
                          Toad 0x35, fireworks 0x16, frenzy controllers 0x17-0x18, firebars 0x1B-0x1F
Not drawn either: dead enemies (state bit 5; a squashed Goomba), and an enemy whose cell is SOLID
(a piranha plant inside its pipe, which the pixels hide too). A still Koopa shell stays ENEMY.

Mario: small = 1 cell, big = 2 cells (one above the other). Above the top of the grid he is shown in
row 0, so he never vanishes mid-jump; below it (in a pit) he is gone. Priority: MARIO > ENEMY > SOLID.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
N_CLASSES = 4
ROWS, COLS = 13, 16
GRID_SHAPE = (ROWS, COLS)
OBS_TYPES = ("pixels", "grid", "color")

TILES, TILES_END = 0x500, 0x6A0
ENEMY_SLOTS = range(5)
ENEMY_TYPES = frozenset([*range(0x00, 0x09), *range(0x0A, 0x13),  # Koopas, Goombas, piranhas, Lakitu, Spinies...
                         0x14, 0x15, 0x2D, 0x33])  # flying Cheep-cheep, Bowser's flame, Bowser, cannon Bullet Bill
LARGE_LIFTS = frozenset(range(0x24, 0x2B))         # 48 px wide
SMALL_LIFTS = frozenset((0x2B, 0x2C))              # 24 px wide, two of them 128 px apart vertically
LIFT_TYPES = LARGE_LIFTS | SMALL_LIFTS
GOOMBA = 0x06
NOT_SOLID_TILES = (0x00, 0x5F, 0x60, 0xC2, 0xC3, 0xC5, *range(0x24, 0x40), *range(0x6D, 0x80),
                   *range(0x8A, 0xC0), *range(0xC6, 0x100))

TILE_CLASS = np.full(256, SOLID, dtype=np.uint8)
TILE_CLASS[list(NOT_SOLID_TILES)] = EMPTY


def read_grid(ram: np.ndarray) -> np.ndarray:
    """(13, 16) uint8 grid of the current screen. `ram` is the 2 KB NES RAM; it is only read."""
    left = int(ram[0x71A]) * 256 + int(ram[0x71C])
    t0 = (left + 8) // 16  # level tile column of grid column 0
    # two 13x16 pages side by side = level tile columns mod 32
    pages = np.asarray(ram[TILES:TILES_END]).reshape(2, ROWS, COLS)
    tiles = np.concatenate((pages[0], pages[1]), axis=1)
    grid = TILE_CLASS[tiles[:, (t0 + np.arange(COLS)) % (2 * COLS)]]

    def put(x: int, y: int, value: int) -> None:  # level pixel -> cell, dropped when off the grid
        row, col = (y - 32) // 16, x // 16 - t0
        if 0 <= row < ROWS and 0 <= col < COLS and grid[row, col] <= (EMPTY if value == ENEMY else value):
            grid[row, col] = value

    enemies = []
    for i in ENEMY_SLOTS:
        if not ram[0x0F + i]:
            continue
        kind, state = int(ram[0x16 + i]), int(ram[0x1E + i])
        x = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i])
        y = (int(ram[0xB6 + i]) - 1) * 256 + int(ram[0xCF + i])
        if kind in LARGE_LIFTS:
            narrow = int(ram[0x74E]) == 3 or int(ram[0x6CC]) != 0  # castle, or the "hard mode" of late worlds
            for k in range(2 if narrow else 3):
                put(x + 8 + 16 * k, y + 8, SOLID)
        elif kind in SMALL_LIFTS:
            for dy in (0, 128):
                put(x + 4, y % 256 + dy + 8, SOLID)
                put(x + 20, y % 256 + dy + 8, SOLID)
        elif kind in ENEMY_TYPES:
            squashed = kind == GOOMBA and not state & 0xC0 and (state & 0x07) >= 2
            if not state & 0x20 and not squashed:
                enemies.append((x + 8, y + 16))
    for x, y in enemies:  # after the lifts and tiles: only into EMPTY cells
        put(x, y, ENEMY)

    x = int(ram[0x6D]) * 256 + int(ram[0x86]) + 8
    y = (int(ram[0xB5]) - 1) * 256 + int(ram[0xCE])  # top of the 32-px box; small Mario fills its lower half
    for dy in ((24,) if ram[0x754] else (8, 24)):    # 0x754: 1 small, 0 big
        put(x, max(y + dy, 32), MARIO)
    return grid


def describe_grid() -> dict:
    """summary.json config.env entries of a grid run."""
    return {"obs_type": "grid", "skip": 4, "stack": 4, "grid": list(GRID_SHAPE),
            "classes": ["empty", "solid", "enemy", "mario"]}


class ObjectGridObservation(gym.ObservationWrapper):
    """Replace the RGB frame by read_grid(env.unwrapped.ram): (13, 16) uint8, values 0..3.

    read_grid copies: env.unwrapped.ram is a live view of the emulator's memory."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = Box(low=0, high=N_CLASSES - 1, shape=GRID_SHAPE, dtype=np.uint8)

    def observation(self, observation) -> np.ndarray:
        return read_grid(self.env.unwrapped.ram)
