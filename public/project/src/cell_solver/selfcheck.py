"""Checks for the cell solver (a few minutes on CPU).

    python -m cell_solver.selfcheck        (from public/project/src)

1. vi: value iteration equals the hand solution of a 3-cell MDP, and a dense solver on a random one;
   warm start; statistics of a known table; speed at 100k cells.
2. cells: hand-made RAM -> the expected cells.
3. ram: on a real rollout x equals info["x_pos"], the A bit equals the last action, a fresh A press on
   the ground gives a rising Mario, Mario dies next to an enemy slot's x; the pixel-free training env
   plays the same game as the full env.
4. resume: a run stopped by STOP, then crashed in an evaluation, then resumed = an uninterrupted run.
5. existing: mario_common.selfcheck and baseline_ddqn.selftest still pass.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import train
from .cells import cell_key, features
from .table import CellTable

SRC = Path(__file__).resolve().parents[1]


def check_vi() -> dict:
    # cell 0: action 0 -> cell 1 (r 1); action 1 -> cell 2 or the end, half each (r 0)
    # cell 1: action 0 -> cell 1 (r 2)  =>  V1 = 2 / (1 - 0.9) = 20; action 1 untried
    # cell 2: action 0 -> end (r 100), action 1 -> cell 0 (r 0)
    # V2 = 100; Q(0, 1) = 0.9 * 0.5 * 100 = 45; Q(0, 0) = 1 + 0.9 * 20 = 19; Q(2, 1) = 0.9 * 45 = 40.5
    t = CellTable()
    for key in (10, 20, 30):
        t.cell(key)
    for _ in range(3):
        t.add(0, 0, 1.0, 1)
    t.add(0, 1, 0.0, 2)
    t.add(0, 1, 0.0, None)
    t.add(1, 0, 2.0, 1)
    t.add(2, 0, 100.0, None)
    t.add(2, 1, 0.0, 0)
    t.solve(0.9, tol=1e-10)
    assert np.allclose(t.q, [19, 45, 20, 0, 100, 40.5], atol=1e-7), t.q
    assert [t.greedy(s) for s in (0, 1, 2, None)] == [(1, 2), (0, 1), (0, 2), (None, 0)]
    assert t.solve(0.9)["sweeps"] == 1, "warm start"
    st = t.stats()
    assert st["pairs"] == 5 and st["visits"] == 8
    assert np.isclose(st["next_distinct"], (6 * 1 + 2 * 2) / 8) and np.isclose(st["next_entropy_bits"], 2 * 1 / 8)
    rng = np.random.default_rng(0)
    assert t.explore_action(1, 0.0, rng) == 1, "the untried action"
    assert t.explore_action(0, 0.0, rng) == 1
    b = CellTable.from_arrays(t.arrays()).arrays()
    assert all(np.array_equal(v, b[k]) for k, v in t.arrays().items())

    # random table against a dense solver
    S = 30
    t, P, R = CellTable(), np.zeros((2 * S, S)), np.zeros(2 * S)
    for s in range(S):
        t.cell(s)
    for sa in range(2 * S):
        for s2 in rng.integers(S, size=4):
            r, end = float(rng.normal()), rng.random() < 0.1
            t.add(sa // 2, sa % 2, r, None if end else int(s2))
            R[sa] += r / 4
            if not end:
                P[sa, s2] += 0.25
    t.solve(0.9, tol=1e-11)
    q = np.zeros(2 * S)
    for _ in range(500):
        q = R + 0.9 * P @ q.reshape(S, 2).max(axis=1)
    assert np.allclose(t.q, q, atol=1e-9)

    big, S = CellTable(), 100_000
    for s in range(S):
        big.cell(s)
    for s, per_action in enumerate(rng.integers(S, size=(S, 2, 2)).tolist()):
        for a in range(2):
            for s2 in per_action[a]:
                big.add(s, a, 10.0 * a, s2)
    t0 = time.perf_counter()
    info = big.solve(0.9)
    return {**info, "solve_100k_cells_s": round(time.perf_counter() - t0, 2)}


def _ram(x=288, y=176, page=1, float_state=0, vx=28, vy=0, a=0, enemies=()):
    ram = np.zeros(2048, dtype=np.uint8)
    ram[0x6D], ram[0x86], ram[0xB5], ram[0xCE] = x // 256, x % 256, page, y
    ram[0x1D], ram[0x57], ram[0x9F], ram[0x0A] = float_state, vx % 256, vy % 256, 0x80 * a
    for i, ex in enumerate(enemies):
        ram[0x0F + i], ram[0x6E + i], ram[0x87 + i] = 1, ex // 256, ex % 256
    return ram


def check_cells() -> dict:
    f = features(_ram(x=300, vy=-4, float_state=1, vx=-3, a=1, enemies=(290, 400, 350)))
    assert f == (300, 256 + 176, 1, -3, 1, 50), f
    assert features(_ram(float_state=2, vy=4)).vertical == 2 and features(_ram(vy=4)).vertical == 0

    def same(size, p, q):
        return cell_key(features(_ram(**p)), size) == cell_key(features(_ram(**q)), size)

    # (change, same cell in coarse / medium / fine?) against x 288, y 176, full speed on the ground
    cases = [
        ({"x": 295}, (1, 1, 1)), ({"x": 296}, (1, 1, 0)), ({"x": 304}, (1, 0, 0)), ({"x": 320}, (0, 0, 0)),
        ({"y": 183}, (1, 1, 1)), ({"y": 184}, (1, 1, 0)), ({"y": 160}, (1, 0, 0)), ({"y": 100}, (0, 0, 0)),
        ({"page": 2}, (0, 0, 0)), ({"float_state": 1, "vy": 1}, (0, 0, 0)), ({"a": 1}, (1, 0, 0)),
        ({"vx": 24}, (1, 1, 1)), ({"vx": 12}, (1, 0, 0)),
        ({"enemies": (288 + 100,)}, (1, 1, 1)), ({"enemies": (288 + 80,)}, (1, 1, 0)),
        ({"enemies": (288 + 60,)}, (1, 0, 0)), ({"enemies": (280,)}, (1, 1, 1)),
    ]
    for change, expect in cases:
        got = tuple(int(same(s, {}, change)) for s in ("coarse", "medium", "fine"))
        assert got == expect, (change, got, expect)
    up, down = {"float_state": 1, "vy": -3}, {"float_state": 1, "vy": 3}
    assert same("coarse", up, down) and not same("medium", up, down) and not same("fine", up, down)
    d2, d20, d40 = ({"enemies": (288 + d,)} for d in (2, 20, 40))
    assert same("medium", d2, d20) and not same("medium", d20, d40) and not same("fine", d2, d20)
    return {"cases": len(cases)}


def check_ram() -> dict:
    from shaping.rewards import make_shaped_env

    env, full = train.make_ram_env(), make_shaped_env(level="1-1", variant="default")
    rng = np.random.default_rng(1)
    env.reset()
    full.reset()
    prev, presses, jumps, deaths, steps = None, 0, 0, [], 1500
    for _ in range(steps):
        a = int(rng.random() < 0.6)
        _, r, done, trunc, info = env.step(a)
        _, r2, done2, _, info2 = full.step(a)
        ram = env.unwrapped.ram
        assert (r, done, info["x_pos"]) == (r2, done2, info2["x_pos"]), "pixel-free env differs"
        assert np.array_equal(ram, full.unwrapped.ram), "pixel-free env differs"
        f = features(ram)
        assert f.x == info["x_pos"] and f.a_held == a, (f, info["x_pos"], a)
        assert f.y // 256 != 1 or f.y % 256 == 255 - info["y_pos"], (f, info["y_pos"])
        if done and f.y // 256 == 1 and f.y % 256 > 150 and f.enemy_dx is not None:
            deaths.append(f.enemy_dx)  # killed near the ground by an enemy: its x must be next to Mario's
        elif not done and prev and prev.vertical == 0 and a == 1 and not prev.a_held:
            presses += 1  # fresh press on the ground = jump (unless Mario walks off a ledge on that frame)
            jumps += f.vertical == 1 and f.y < prev.y
        prev = f
        if done or trunc:
            env.reset()
            full.reset()
            prev = None
    env.close()
    full.close()
    assert presses > 20 and jumps >= 0.95 * presses and deaths and np.median(deaths) <= 16, (presses, jumps, deaths)
    return {"steps": steps, "presses": presses, "jumps": jumps, "deaths": len(deaths),
            "enemy_dx_at_death_median": float(np.median(deaths))}


def _rows(path: Path, drop: str | None) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: v for k, v in r.items() if k != drop} for r in csv.DictReader(f)]


def check_resume(tmp: Path) -> dict:
    def run(out, *extra):
        return train.main(["--out", str(out), "--cells", "fine", "--seed", "3", "--total-steps", "2400",
                           "--solve-every", "800", "--eps-steps", "1500", "--eval-episodes", "2", *extra])

    def summary():
        return json.loads((parts / "summary.json").read_text(encoding="utf-8"))

    whole, parts = tmp / "whole", tmp / "parts"
    assert run(whole) == 0
    # 1) STOP after the first episode  2) crash in the second evaluation  3) resume to the end
    parts.mkdir()
    (parts / "STOP").touch()
    assert run(parts) == 0 and summary()["status"] == "stopped"
    (parts / "STOP").unlink()
    real, calls = train.evaluate, []

    def crashing(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    train.evaluate = crashing
    try:
        run(parts)
        raise AssertionError("the simulated crash did not happen")
    except RuntimeError:
        assert summary()["status"] == "failed"
    finally:
        train.evaluate = real
    assert run(parts, "--resume") == 0 and summary()["status"] == "finished"
    resumed = [r["from_step"] for r in summary()["resumes"]]
    assert len(resumed) == 2 and 0 < resumed[0] < 800 <= resumed[1] < 1600, resumed
    with np.load(whole / "table_final.npz") as a, np.load(parts / "table_final.npz") as b:
        assert sorted(a.files) == sorted(b.files)
        for k in a.files:
            assert np.array_equal(a[k], b[k]), k
        cells = len(a["fine.keys"])
    for name, drop in (("metrics.csv", "wall_time"), ("eval.csv", None), ("solve.csv", "solve_s")):
        assert _rows(whole / name, drop) == _rows(parts / name, drop), name
    assert run(parts, "--resume") == 0  # already finished: nothing to do
    return {"cells": cells, "resumed_from": resumed}


def check_existing(tmp: Path) -> dict:
    for module in ("mario_common.selfcheck", "baseline_ddqn.selftest"):
        r = subprocess.run([sys.executable, "-m", module], cwd=SRC, capture_output=True, text=True,
                           env={**os.environ, "MARIO_OUT": str(tmp / module)})
        assert r.returncode == 0, f"{module}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return {"mario_common.selfcheck": "pass", "baseline_ddqn.selftest": "pass"}


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="cell_solver_selfcheck_") as d:
        tmp = Path(d)
        for name, fn in (("vi", check_vi), ("cells", check_cells), ("ram", check_ram),
                         ("resume", lambda: check_resume(tmp)), ("existing", lambda: check_existing(tmp))):
            print(f"[cell_solver.selfcheck] {name}: OK {fn()}", flush=True)
    print("[cell_solver.selfcheck] ALL OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
