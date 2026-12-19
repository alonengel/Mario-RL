"""Are the goals' values the right size? For finished --goals split runs: the mean value of the pressed button per goal against the discounted reward
of that goal that really followed (1-1, games of its own). 1.0 = right size, 0.2 = five times too small.

    python public/project/scripts/goal_calibration.py --actions complex12 --networks <run>/checkpoint_final.pt ... --out <file.csv>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import action_set  # noqa: E402

if __name__ == "__main__":
    action_set.take_flag(sys.argv)
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=30)
    a = p.parse_args()
    from baseline_ddqn.goals import GOALS, PartsMeter, SplitDuelingHead
    from baseline_ddqn.net import MarioNet
    from shaping.rewards import make_shaped_env

    torch.set_num_threads(1)
    rows = []
    for path in a.networks:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = MarioNet(tuple(ck["state_dim"]), ck["n_actions"], dueling=True)
        for m in (net.online, net.target):
            m[-1] = SplitDuelingHead(m[-1], len(GOALS))
        net.load_state_dict(ck["goals"]["model"])
        gam = np.array(ck["goals"]["gammas"])
        env = make_shaped_env("1-1", "default", obs_type="grid")
        said, real, deaths = [], [], 0
        for seed in range(70_000, 70_000 + a.games):
            rng, meter = np.random.default_rng([seed, 77]), PartsMeter()
            obs, info = env.reset()
            meter.begin(info)
            start, v, r = int(rng.integers(31)), [], []
            for step in range(2000 + start):
                act = int(rng.integers(env.action_space.n))
                if step >= start:
                    with torch.no_grad():
                        q = net.online[-1].parts(net.online[:-1](torch.from_numpy(np.asarray(obs, np.uint8))[None]))[0].numpy()
                    if rng.random() >= 0.05:
                        act = int(q.sum(0).argmax())
                obs, _, term, trunc, info = env.step(act)
                part, dead = meter.step(info)
                deaths += dead
                if step >= start:
                    v.append(q[:, act])
                    r.append(part)
                if term or trunc or info["flag_get"]:
                    break
            g, out = np.zeros(len(GOALS)), []
            for x in reversed(r):
                g = x + gam * g
                out.append(g)
            said += v
            real += out[::-1]
        env.close()
        s, t = np.mean(said, 0), np.mean(real, 0)
        for k, name in enumerate(GOALS):
            rows.append({"network": path.parent.name, "goal": name, "games": a.games, "deaths": deaths, "decisions": len(said),
                         "predicted": round(float(s[k]), 4), "followed": round(float(t[k]), 4), "ratio": round(float(s[k] / t[k]), 3) if t[k] else ""})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
