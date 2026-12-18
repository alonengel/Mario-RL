"""Which goal decides the button? For finished --goals split runs (train_baseline_ddqn.py).

    python public/project/scripts/goal_votes.py --actions complex12 --networks <run>/checkpoint_final.pt ... --out <folder>

The agent plays as in predict_goals.py (random start 0-30, 5% random presses, its own seeds). At every decision, for every goal k:
    spread   max - min over the buttons of Q_k: how much the goal cares which button is pressed
    changes  the best button is another one when goal k is left out of the sum
    agrees   goal k alone would press the same button
Checked at every decision: the goals add up to the saved ordinary network.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_set  # noqa: E402

if __name__ == "__main__":
    action_set.take_flag(sys.argv)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from predict_goals import NEW, play  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=30)
    a = p.parse_args()
    from baseline_ddqn.goals import GOALS, SplitDuelingHead
    from baseline_ddqn.net import MarioNet

    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in a.networks:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net, split = (MarioNet(tuple(ck["state_dim"]), ck["n_actions"], dueling=True) for _ in range(2))
        net.load_state_dict(ck["model"])
        for m in (split.online, split.target):
            m[-1] = SplitDuelingHead(m[-1], len(GOALS))
        split.load_state_dict(ck["goals"]["model"])
        net.eval(), split.eval()
        for lv in ("1-1", *NEW):
            games = play(net, lv, range(60_000, 60_000 + a.games))
            maps = np.concatenate([np.stack(g["maps"]) for g in games])
            # decisions before the end of a game that ended in death (1 = the last one)
            left = np.concatenate([np.arange(len(g["x"]), 0, -1) if g["died"] else np.full(len(g["x"]), 10**6) for g in games])
            with torch.no_grad():
                q = torch.cat([split.online[-1].parts(split.online[:-1](torch.from_numpy(maps[i:i + 512]))) for i in range(0, len(maps), 512)])
                whole = torch.cat([net(torch.from_numpy(maps[i:i + 512])) for i in range(0, len(maps), 512)])
            gap = float((q.sum(1) - whole).abs().max())
            if gap > 1e-2:
                raise ValueError(f"{path} {lv}: the goals do not add up to the network ({gap})")
            q, whole = q.numpy().astype(np.float64), whole.numpy()
            best = q.sum(1).argmax(1)
            for when, mask in (("all", np.ones(len(left), bool)), ("last 8 before a death", left <= 8)):
                if not mask.any():
                    continue
                for k, g in enumerate(GOALS):
                    rest = q.sum(1) - q[:, k]
                    rows.append({"network": path.parent.name, "level": lv, "when": when, "goal": g, "decisions": int(mask.sum()),
                                 "spread": round(float((q[:, k].max(1) - q[:, k].min(1))[mask].mean()), 4),
                                 "changes": round(float((rest.argmax(1) != best)[mask].mean()), 4),
                                 "agrees": round(float((q[:, k].argmax(1) == best)[mask].mean()), 4), "max_gap": round(gap, 6)})
        print(path.parent.name, {(r["goal"]): (r["spread"], r["changes"], r["agrees"]) for r in rows if r["network"] == path.parent.name and r["level"] == "1-1" and r["when"] == "all"}, flush=True)
        with open(a.out / "votes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
