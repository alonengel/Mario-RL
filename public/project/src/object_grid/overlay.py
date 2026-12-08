"""Draw read_grid() over the RGB frames it was read from, to check by eye that they line up.

    python public/project/src/object_grid/overlay.py --out DIR [--levels 1-1,1-2,1-3] [--iters 1500] [--seed 0]

Explores each level with a random search over emulator save states (so it gets far without a trained
agent), keeps a frame per new place, picks a subset spread over the level and writes:
    <level>_<k>.png   the frame 3x, plain on the left, with the grid drawn over it on the right
    corpus_<level>.npz  every kept frame: ram (n, 2048), rgb (n, 240, 256, 3)
    census.json       tile values and (slot type, state) pairs seen per level
The grid is drawn where its cells are on the screen: x = 16*c - ((left + 8) % 16 - 8).
A development tool, not a node job (needs opencv). The game is not changed, apart from the save states.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from object_grid.grid import COLS, ENEMY, ENEMY_SLOTS, MARIO, ROWS, SOLID, read_grid

COLOURS = {SOLID: (0, 220, 0), ENEMY: (0, 0, 255), MARIO: (255, 80, 0)}  # BGR
BUTTONS = {"R": 128, "RA": 129, "RAB": 131, "RB": 130, "N": 0, "L": 64, "LA": 65}


def draw(rgb: np.ndarray, ram: np.ndarray, scale: int = 3, title: str = "") -> np.ndarray:
    """BGR image: the plain frame | the frame with the grid over it."""
    import cv2

    left = int(ram[0x71A]) * 256 + int(ram[0x71C])
    x0 = 8 - (left + 8) % 16  # screen x of grid column 0
    img = cv2.cvtColor(cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    over, fill = img.copy(), img.copy()
    grid = read_grid(ram)
    cells = [(r, c) for r in range(ROWS) for c in range(COLS)]

    def corners(r, c):
        return ((x0 + 16 * c) * scale, (32 + 16 * r) * scale), ((x0 + 16 * c + 16) * scale, (48 + 16 * r) * scale)

    for r, c in cells:
        if grid[r, c]:
            cv2.rectangle(fill, *corners(r, c), COLOURS[int(grid[r, c])], -1)
    over = cv2.addWeighted(fill, 0.4, over, 0.6, 0)
    for r, c in cells:
        a, b = corners(r, c)
        cv2.rectangle(over, a, b, (90, 90, 90), 1)
        if grid[r, c]:
            cv2.rectangle(over, (a[0] + 2, a[1] + 2), (b[0] - 2, b[1] - 2), COLOURS[int(grid[r, c])], 2)
    out = np.hstack([img, over])
    if title:
        cv2.putText(out, title, (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def explore(level: str, iters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(rams, rgbs) of varied situations, by a small Go-Explore: an archive of save states, one per
    (area, x // 32, y // 32); repeatedly load one where Mario stands (mostly among the furthest), press random buttons, and keep
    every frame that reaches a new cell."""
    import gym_super_mario_bros

    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0")
    env.reset()
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    names, p = list(BUTTONS), np.array([0.15, 0.2, 0.3, 0.15, 0.06, 0.06, 0.08])
    seen, archive, tried = set(), {}, Counter()
    kept = []

    def visit():
        ram = u.ram
        x = int(ram[0x6D]) * 256 + int(ram[0x86])
        key = (int(ram[0x750]), x // 32, int(ram[0xCE]) // 32)
        if ram[0x1D] == 0 and key not in archive:  # 0x1D: 0 = on the ground (a mid-air state may be doomed)
            archive[key] = u.dump_state()
        if key not in seen:
            seen.add(key)
            kept.append((ram.copy(), np.array(u.screen, copy=True)))

    visit()
    for _ in range(iters):
        keys = list(archive)
        order = sorted(keys, key=lambda k: -k[1] + 0.2 * tried[k])
        pick = order[int(rng.integers(min(12, len(order))))] if rng.random() < 0.7 else keys[int(rng.integers(len(keys)))]
        tried[pick] += 1
        u.load_state(archive[pick])
        alive = True
        for _ in range(int(rng.integers(2, 7))):
            b = BUTTONS[names[rng.choice(len(names), p=p)]]
            for f in range(int(rng.integers(1, 10)) * 4):
                u._frame_advance(b)
                # 0x0E player state: 8 = normal play (others: dying, flagpole, pipes, level end...)
                if u.ram[0x0E] != 8 or u.ram[0xB5] > 1:
                    alive = False
                    break
                if f % 4 == 3:
                    visit()
            if not alive:
                break
    env.close()
    print(f"{level}: {len(kept)} frames, furthest x {max(k[1] for k in seen) * 32}", flush=True)
    return np.stack([k[0] for k in kept]), np.stack([k[1] for k in kept])


def visible_objects(ram) -> list[tuple[int, int]]:
    return [(int(ram[0x16 + i]), int(ram[0x1E + i])) for i in ENEMY_SLOTS if ram[0x0F + i]]


def main(argv=None) -> int:
    import cv2

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--levels", default="1-1,1-2,1-3")
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--per-level", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    census = {}
    for level in a.levels.split(","):
        path = out / f"corpus_{level}.npz"
        if path.exists():
            z = np.load(path)
            rams, rgbs = z["ram"], z["rgb"]
        else:
            rams, rgbs = explore(level, a.iters, a.seed)
            np.savez_compressed(path, ram=rams, rgb=rgbs)
        tiles, objs = Counter(), Counter()
        for ram in rams:
            tiles.update(set(ram[0x500:0x6A0].tolist()))
            objs.update(set(visible_objects(ram)))
        census[level] = {"tiles (frames)": {f"{k:02X}": v for k, v in sorted(tiles.items())},
                         "objects type/state (frames)": {f"{k[0]:02X}/{k[1]:02X}": v for k, v in sorted(objs.items())}}
        by_x = np.argsort(rams[:, 0x71A].astype(int) * 256 + rams[:, 0x71C], kind="stable")  # spread over the level
        for k, i in enumerate(by_x[np.linspace(0, len(rams) - 1, a.per_level).astype(int)]):
            x = int(rams[i][0x71A]) * 256 + int(rams[i][0x71C])
            cv2.imwrite(str(out / f"{level}_{k}.png"),
                        draw(rgbs[i], rams[i], title=f"{level} frame {i} left {x} objs {visible_objects(rams[i])}"))
    (out / "census.json").write_text(json.dumps(census, indent=1))
    print(json.dumps(census))
    return 0


if __name__ == "__main__":
    sys.exit(main())
