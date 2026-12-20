"""Checks of goals.py: python -m baseline_ddqn.goals_check --out <empty folder> [--reference <src folder of the code before goals.py>]"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .agent import DDQNConfig
from .goals import GOALS, GoalAgent, PartsMeter

BASE = ("--total-steps 2600 --burnin 600 --sync-every 500 --buffer-size 2000 --eps-schedule linear --eps-linear-frac 0.2 --eps-min 0.05 --obs-type grid "
        "--n-step 3 --dueling --device cpu --torch-threads 1 --print-every 1000 --save-every 0 --eval-every 1300 --eval-episodes 2 --max-steps-per-episode 120").split()


def agent(goals: str, **kw) -> GoalAgent:
    torch.manual_seed(0)
    cfg = DDQNConfig(n_step=3, dueling=True, obs_type="grid", goals=goals, burnin=32, buffer_size=700, **kw)
    return GoalAgent((4, 13, 16), 12, cfg, torch.device("cpu"), seed=0)


def fill(ag: GoalAgent, steps: int) -> None:
    """Random play of the real game into the agent's memory; the parts must add up to every reward."""
    from shaping.rewards import make_shaped_env

    env, rng, meter = make_shaped_env("1-1", "default", obs_type="grid"), np.random.default_rng(1), PartsMeter()
    worst, deaths, s = 0.0, 0, None
    for _ in range(steps):
        if s is None:
            s, info = env.reset()
            meter.begin(info)
        a = int(rng.choice([2, 3, 4, 4, 4, rng.integers(12)]))
        s2, r, term, trunc, info = env.step(a)
        parts, dead = meter.step(info)
        worst, deaths = max(worst, abs(parts.sum() - r)), deaths + dead
        ag.cache(s, s2, a, r, term)
        ag.cache_parts(parts, dead)
        s = None if term or trunc else s2
    env.close()
    assert worst < 1e-9 and deaths > 3, (worst, deaths)
    print(f"PASS parts add up to the reward: {steps} decisions, {deaths} deaths, largest error {worst:.1e}")


def train(out: Path, *extra: str, src: Path | None = None, stop_at: int | None = None) -> Path:
    src = src or Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src), "MARIO_ACTIONS": "complex12"}
    run = subprocess.Popen([sys.executable, "-m", "baseline_ddqn.train", "--out", str(out), *BASE, *extra], env=env, cwd=src,
                           stdout=subprocess.DEVNULL)
    while run.poll() is None:
        time.sleep(0.2)
        if stop_at and (out / "metrics.csv").is_file():
            rows = list(csv.DictReader(open(out / "metrics.csv", encoding="utf-8")))
            if rows and int(rows[-1]["steps"]) >= stop_at:
                (out / "STOP").touch()
                stop_at = None
    assert run.returncode == 0, (out, run.returncode)
    return out


def same(a: Path, b: Path, what: str) -> None:
    rows = []
    for p in (a, b):
        for f in ("metrics.csv", "eval.csv"):
            rows.append([{k: v for k, v in r.items() if k not in ("wall_time",)} for r in csv.DictReader(open(p / f, encoding="utf-8"))])
    assert rows[0] == rows[2] and rows[1] == rows[3], f"{what}: logs differ"
    x, y = (torch.load(p / "checkpoint_final.pt", map_location="cpu", weights_only=True)["model"] for p in (a, b))
    assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), f"{what}: weights differ"
    print(f"PASS {what}: every game, test and weight identical")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="the src folder before goals.py: default runs must not change")
    a = p.parse_args()
    ag = agent("split", goal_gammas="0.9,0.9,0.9,0.9")
    fill(ag, 1500)      # more than the memory holds: it wraps around
    mem = ag.memory
    t0 = np.arange(mem.n_added - mem.size, mem.n_added)
    # labels and returns against a plain loop over the stored episodes
    for k in (1, 4, 16):
        dead, known = mem.dead_within(t0, k)
        for i, t in enumerate(t0):
            ep = [u for u in range(t, min(t + k, mem.n_added)) if mem.start_of[u % mem.capacity] == mem.start_of[t % mem.capacity]]
            d = any(mem.deaths[u % mem.capacity] for u in ep)
            ended = any(mem.dones[u % mem.capacity] for u in ep) or (t + len(ep) < mem.n_added)
            assert dead[i] == d and known[i] == (d or len(ep) == k or ended or t + len(ep) < mem.n_added), (k, i)
    g = (0.9, 0.97, 0.5, 0.9)
    ret, disc = mem.goal_returns(t0, 3, g)
    for i, t in enumerate(t0):
        for j, gam in enumerate(g):
            r, d, u = 0.0, 1.0, t
            for _ in range(3):
                if u >= mem.n_added or mem.start_of[u % mem.capacity] != mem.start_of[t % mem.capacity]:
                    break
                r, d = r + d * float(mem.parts[u % mem.capacity, j]), d * gam
                if mem.dones[u % mem.capacity]:
                    break
                u += 1
            assert abs(r - ret[i, j]) < 1e-5 and abs(d - disc[i, j]) < 1e-9
    print("PASS death labels and per-goal returns equal a plain loop, also after the memory wraps")
    # equal discounts: the goals' targets add up to the ordinary Double DQN target
    s, s2, act, total, done, dsc = mem.sample_nstep(64, ag.device, 3, 0.9)
    ret, disc = mem.goal_returns(mem.last_t0, 3, ag.gammas)
    tgt = ag.split_target(s2, done, torch.tensor(ret, dtype=torch.float32), torch.tensor(disc, dtype=torch.float32)).sum(1)
    with torch.no_grad():
        best = ag.net(s2).argmax(1, keepdim=True)
        plain = total + (1 - done.float()) * dsc * ag.net(s2, model="target").gather(1, best).squeeze(1)
    assert torch.allclose(tgt, plain, atol=1e-3), (tgt - plain).abs().max()
    print(f"PASS with equal discounts the targets add up to the ordinary target (largest error {(tgt - plain).abs().max():.1e})")
    for _ in range(30):      # some learning, then the saved ordinary network must be the sum of the goals
        ag.curr_step += 3
        ag.learn()
    from baseline_ddqn.net import MarioNet

    net = MarioNet((4, 13, 16), 12, dueling=True)
    net.load_state_dict(ag.checkpoint()["model"])
    with torch.no_grad():
        d = (net(s) - ag.net(s)).abs().max()
        assert d < 1e-3 and torch.equal(net(s).argmax(1), ag.net(s).argmax(1)), d
    print(f"PASS the saved ordinary network presses the same buttons (largest error {d:.1e})")
    split = ("--goals", "split", "--goal-gammas", "0.9,0.97,0.9,0.9")
    ref = train(a.out / "default")
    if a.reference:
        same(ref, train(a.out / "before", src=a.reference), "default run = the code before goals.py")
    for mode in ("danger", "random"):
        same(ref, train(a.out / f"{mode}0", "--goals", mode, "--danger-k", "8", "--helper-weight", "0"), f"{mode} helper with weight 0 = the default run")
    for name, extra in (("split", split), ("danger", ("--goals", "danger", "--danger-k", "8", "--helper-weight", "0.5")),
                        ("random", ("--goals", "random", "--danger-k", "8", "--helper-weight", "0.5")),
                        ("split-mse", (*split, "--td-loss", "mse")), ("mse", ("--td-loss", "mse"))):
        whole = train(a.out / name, *extra)
        cut = a.out / f"{name}-resumed"
        train(cut, *extra, "--snapshot-every", "5000", stop_at=1400)      # in the middle of learning: saves and exits
        at = json.loads((cut / "summary.json").read_text(encoding="utf-8"))["totals"]["steps"]
        assert 1400 <= at < 2600, at
        (cut / "STOP").unlink()
        same(whole, train(cut, *extra, "--snapshot-every", "5000"), f"{name}: stopped at {at} and resumed = in one piece")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
