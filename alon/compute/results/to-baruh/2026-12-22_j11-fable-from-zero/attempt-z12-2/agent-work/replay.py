"""Runs forward() of a network on the maps recorded in a scoring call (to check a design; nothing is fitted).

    python work/replay.py NET.npz CALL            how often the action differs from the recorded one, by situation
    python work/replay.py NET.npz CALL EP A B     actions of NET next to the recorded ones, steps A..B of game EP
"""
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402


def stacks(t, e):
    m = np.flatnonzero(t["episode"] == e)
    pic = t["picture"][m]
    idx = np.arange(3, len(m))
    x = np.stack([pic[idx - 3], pic[idx - 2], pic[idx - 1], pic[idx]], axis=1)
    return m[idx], x


def main():
    w = {k: torch.from_numpy(v) for k, v in np.load(sys.argv[1]).items()}
    t = np.load(ROOT / "log" / "calls" / f"{int(sys.argv[2]):03d}" / "trace.npz")
    if len(sys.argv) > 3:
        e, a, b = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        j, x = stacks(t, e)
        q, _ = forward(w, torch.from_numpy(x))
        act = q.argmax(dim=1).numpy()
        for jj, aa in zip(j, act):
            if a <= t["step"][jj] <= b:
                print(f"step {t['step'][jj]} x {t['x_before'][jj]} recorded {t['action'][jj]}{'*' if t['random'][jj] else ' '} net {aa}")
        return
    diff = tot = 0
    for e in np.unique(t["episode"]):
        j, x = stacks(t, e)
        q, _ = forward(w, torch.from_numpy(x))
        act = q.argmax(dim=1).numpy()
        keep = ~t["random"][j]
        diff += int((act[keep] != t["action"][j][keep]).sum())
        tot += int(keep.sum())
    print("decisions", tot, "different", diff)


if __name__ == "__main__":
    main()
