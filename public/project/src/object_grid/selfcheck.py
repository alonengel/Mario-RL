"""Checks of the object-grid observation (about a minute on CPU, nothing kept).

    python public/project/src/object_grid/selfcheck.py

1. fixtures: read_grid on real RAM dumps (fixtures.npz: 1-1, 1-2, 1-3, each looked at with overlay.py
   and found to line up) gives the frozen grids, and does not write to the RAM.
2. rules: hand-made RAM for every classification rule in grid.py's docstring.
3. env: the grid env differs from the pixel env ONLY in the observation (same rewards, ends and info
   for the same actions); observations are stacked copies, not views of the emulator's memory.
4. nets: one-hot, no /255, --fast-layers does nothing, DDQN and PPO have the same body.
5. defaults: pixels adds nothing to DDQNConfig.to_dict() or to the resume hash; grid does.
6. checkpoints: DDQN and PPO grid checkpoints load with obs_type "grid" and evaluate the same twice;
   a pixel checkpoint loads as "pixels"; a checkpoint whose obs_type and shape disagree is refused.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from object_grid.grid import EMPTY, ENEMY, MARIO, SOLID, read_grid

FIXTURES = Path(__file__).with_name("fixtures.npz")


def check_fixtures() -> str:
    z = np.load(FIXTURES)
    for name, ram, want in zip(z["name"], z["ram"], z["grid"]):
        before = ram.copy()
        got = read_grid(ram)
        assert got.dtype == np.uint8 and got.shape == (13, 16)
        assert np.array_equal(got, want), f"{name}:\n{got}\nexpected\n{want}"
        assert np.array_equal(ram, before), name
    return f"{len(z['name'])} frames"


def blank(left: int = 0) -> np.ndarray:
    """Empty level, small Mario parked below the screen."""
    ram = np.zeros(2048, dtype=np.uint8)
    ram[0x71A], ram[0x71C] = divmod(left, 256)
    ram[0xB5], ram[0x754] = 2, 1
    return ram


def put_tile(ram, level_col: int, row: int, v: int) -> None:
    ram[0x500 + (level_col // 16 % 2) * 208 + row * 16 + level_col % 16] = v


def put_enemy(ram, i: int, kind: int, x: int, y: int, state: int = 0) -> None:
    ram[0x0F + i], ram[0x16 + i], ram[0x1E + i], ram[0xB6 + i], ram[0xCF + i] = 1, kind, state, 1, y
    ram[0x6E + i], ram[0x87 + i] = divmod(x, 256)


def put_mario(ram, x: int, y: int, small: bool = True, page: int = 1) -> None:
    ram[0x6D], ram[0x86] = divmod(x, 256)
    ram[0xCE], ram[0xB5], ram[0x754] = y, page, int(small)


def check_rules() -> str:
    n = 0

    def same(ram, cells: dict, what: str):
        nonlocal n
        want = np.zeros((13, 16), np.uint8)
        for rc, v in cells.items():
            want[rc] = v
        got = read_grid(ram)
        assert np.array_equal(got, want), f"{what}:\n{got}\nexpected\n{want}"
        n += 1

    same(blank(), {}, "empty")
    for v in (0x10, 0x15, 0x16, 0x1C, 0x21, 0x23, 0x51, 0x54, 0x5D, 0x61, 0x67, 0x68, 0x89, 0xC0, 0xC1, 0xC4):
        ram = blank()
        put_tile(ram, 3, 10, v)
        same(ram, {(10, 3): SOLID}, f"tile {v:02X}")
    for v in (0x24, 0x25, 0x26, 0x5F, 0x60, 0xC2, 0xC3, 0xC5):
        ram = blank()
        put_tile(ram, 3, 10, v)
        same(ram, {}, f"tile {v:02X}")
    for left, col in ((0, 5), (7, 5), (8, 4), (23, 4), (24, 3)):  # the window snaps at half a tile
        ram = blank(left)
        put_tile(ram, 5, 11, 0x54)
        same(ram, {(11, col): SOLID}, f"scroll {left}")
    ram = blank(600)  # level columns 38..53: both pages, wrapping
    for c in (37, 38, 47, 48, 53):
        put_tile(ram, c, 2, 0x52)
    same(ram, {(2, 0): SOLID, (2, 9): SOLID, (2, 10): SOLID, (2, 15): SOLID}, "page wrap")

    for kind, shown in ((0x06, 1), (0x00, 1), (0x0D, 1), (0x12, 1), (0x33, 1),
                        (0x2E, 0), (0x30, 0), (0x31, 0), (0x32, 0), (0x34, 0), (0x35, 0), (0x1B, 0), (0x18, 0)):
        ram = blank()
        put_enemy(ram, 4, kind, 100, 184)  # on the ground: feet at 208
        same(ram, {(10, 6): ENEMY} if shown else {}, f"type {kind:02X}")
    for kind, state, shown in ((0x06, 4, 0), (0x06, 0x22, 0), (0x00, 0x20, 0), (0x00, 4, 1), (0x06, 1, 1), (0x00, 0x84, 1)):
        ram = blank()
        put_enemy(ram, 0, kind, 100, 184, state)
        same(ram, {(10, 6): ENEMY} if shown else {}, f"type {kind:02X} state {state:02X}")
    ram = blank()
    put_enemy(ram, 0, 0x0D, 100, 184)
    put_tile(ram, 6, 10, 0x14)
    same(ram, {(10, 6): SOLID}, "piranha inside its pipe")
    ram = blank()
    put_enemy(ram, 0, 0x06, 100, 184)
    ram[0x0F] = 0
    same(ram, {}, "inactive slot")
    ram = blank()
    put_enemy(ram, 1, 0x26, 64, 128)
    same(ram, {(6, 4): SOLID, (6, 5): SOLID, (6, 6): SOLID}, "lift")
    ram[0x74E] = 3
    same(ram, {(6, 4): SOLID, (6, 5): SOLID}, "castle lift")

    for y, page, small, cells in ((176, 1, True, [10]), (176, 1, False, [9, 10]), (0, 1, True, [0]), (250, 0, True, [0]),
                                  (200, 1, True, [12]), (240, 1, True, []), (10, 2, True, [])):
        ram = blank()
        put_mario(ram, 40, y, small, page)
        same(ram, {(r, 3): MARIO for r in cells}, f"Mario y {y} page {page} small {small}")
    ram = blank()
    put_mario(ram, 40, 176)
    put_enemy(ram, 0, 0x06, 44, 184)
    same(ram, {(10, 3): MARIO}, "Mario over enemy")
    return f"{n} cases"


def check_env() -> str:
    from baseline_ddqn.env import make_env

    a, b = make_env("1-1", obs_type="pixels"), make_env("1-1", obs_type="grid")
    assert b.observation_space.shape == (4, 13, 16) and b.observation_space.dtype == np.uint8
    rng = np.random.default_rng(0)
    a.reset(seed=0)
    prev, _ = b.reset(seed=0)
    assert (prev == prev[0]).all() and (prev == MARIO).any() and (prev == SOLID).any()
    ends = 0
    for _ in range(150):
        act = int(rng.integers(2))
        saved = prev.copy()
        _, *ra = a.step(act)
        obs, *rb = b.step(act)
        assert ra[:3] == rb[:3] and ra[3]["x_pos"] == rb[3]["x_pos"] and ra[3]["score"] == rb[3]["score"]
        assert np.array_equal(prev, saved), "an observation changed after it was returned"
        assert np.array_equal(obs[:-1], prev[1:]) and b.observation_space.contains(np.asarray(obs))
        prev = np.asarray(obs)
        if rb[1] or rb[2]:
            ends += 1
            a.reset()
            prev, _ = b.reset()
    a.close()
    b.close()
    return f"150 steps, {ends} episode ends"


def check_nets() -> str:
    import torch
    from gymnasium.spaces import Box

    from baseline_ddqn.net import MarioNet
    from object_grid.net import OneHotGrid
    from ppo_sb3.features import GridCNN

    x = torch.randint(0, 4, (3, 4, 13, 16), dtype=torch.uint8)
    hot = OneHotGrid()(x)
    assert hot.shape == (3, 16, 13, 16)
    for f in range(4):
        for k in range(4):
            assert torch.equal(hot[:, 4 * f + k], (x[:, f] == k).float())
    counts = {}
    for dueling in (False, True):
        torch.manual_seed(0)
        net = MarioNet((4, 13, 16), 2, dueling=dueling)
        torch.manual_seed(0)
        fast = MarioNet((4, 13, 16), 2, dueling=dueling, fast_layers=True)
        q = net(x)
        assert torch.equal(q, net.online(x)) and torch.equal(q, net(x.float())) and torch.equal(q, fast(x))
        assert torch.equal(q, net(x, model="target"))
        counts["ddqn dueling" if dueling else "ddqn"] = sum(p.numel() for p in net.online.parameters())
    torch.manual_seed(0)
    ppo = GridCNN(Box(0, 3, (4, 13, 16), np.uint8))
    torch.manual_seed(0)
    single = MarioNet((4, 13, 16), 2)
    assert torch.equal(ppo(x.float()), single.online[:-1](x)), "PPO and DDQN bodies differ"
    counts["ppo"] = sum(p.numel() for p in ppo.parameters()) + 512 * 2 + 2 + 512 + 1
    try:
        MarioNet((4, 42, 42), 2)
    except ValueError:
        return f"parameters {counts}"
    raise AssertionError("a 42x42 input was accepted")


def check_defaults() -> str:
    import baseline_ddqn.train as ddqn
    import ppo_sb3.train as ppo
    from baseline_ddqn.agent import DDQNConfig

    assert "obs_type" not in DDQNConfig().to_dict()
    assert DDQNConfig(obs_type="grid").to_dict()["obs_type"] == "grid"
    for mod in (ddqn, ppo):
        assert "obs_type" in mod.novelty_hash_exclude(mod.parse_args(["--out", "x"]))
        grid = mod.parse_args(["--out", "x", "--obs-type", "grid"])
        assert "obs_type" not in mod.novelty_hash_exclude(grid) and "_grid_" in grid.run_name
    return "ok"


def check_checkpoints() -> str:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from baseline_ddqn.agent import DDQNAgent, DDQNConfig
    from baseline_ddqn.env import make_env
    from generalization.loaders import load_checkpoint
    from mario_common.evaluate import evaluate
    from ppo_sb3.features import GridCNN

    cpu = torch.device("cpu")

    def play(path):
        pol = load_checkpoint(path, "cpu")
        assert pol.obs_type == "grid", pol.obs_type
        pol.begin_eval(0)
        return evaluate(pol, episodes=1, level="1-2", max_steps_per_episode=60, obs_type=pol.obs_type)["rows"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for dueling in (False, True):
            agent = DDQNAgent((4, 13, 16), 2, DDQNConfig(obs_type="grid", dueling=dueling, buffer_size=100), cpu)
            torch.save(agent.checkpoint(), tmp / "g.pt")
            assert play(tmp / "g.pt") == play(tmp / "g.pt")
        torch.save(DDQNAgent((4, 84, 84), 2, DDQNConfig(buffer_size=100), cpu).checkpoint(), tmp / "p.pt")
        assert load_checkpoint(tmp / "p.pt").obs_type == "pixels"
        torch.save(DDQNAgent((4, 13, 16), 2, DDQNConfig(buffer_size=100), cpu).checkpoint(), tmp / "bad.pt")
        try:
            load_checkpoint(tmp / "bad.pt")
        except ValueError:
            pass
        else:
            raise AssertionError("a grid network recorded as pixels was accepted")
        venv = DummyVecEnv([lambda: make_env("1-1", obs_type="grid")])
        model = PPO("CnnPolicy", venv, n_steps=8, batch_size=8, device="cpu", seed=0, policy_kwargs={
            "features_extractor_class": GridCNN, "net_arch": [], "normalize_images": False})
        model.obs_type = "grid"
        model.save(tmp / "g.zip")
        venv.close()
        assert play(tmp / "g.zip") == play(tmp / "g.zip")
    return "ok"


def main() -> int:
    for fn in (check_fixtures, check_rules, check_env, check_nets, check_defaults, check_checkpoints):
        print(f"PASS {fn.__name__[6:]}: {fn()}", flush=True)
    print("object_grid.selfcheck: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
