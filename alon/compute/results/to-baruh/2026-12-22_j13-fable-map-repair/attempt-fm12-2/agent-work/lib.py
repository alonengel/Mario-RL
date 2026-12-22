"""Helpers for looking at traces (no game playing here)."""
import json

import numpy as np

CH = np.array([".", "#", "E", "M"])
ACT = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load(call):
    d = f"log/calls/{int(call):03d}"
    res = json.load(open(f"{d}/result.json"))
    t = dict(np.load(f"{d}/trace.npz"))
    return res, t


def show(pic):
    return "\n".join("".join(CH[row]) for row in pic)


def show_many(pics, labels=None, gap="  "):
    """several maps side by side"""
    lines = []
    if labels:
        lines.append(gap.join(f"{l:<16s}"[:16] for l in labels))
    for r in range(13):
        lines.append(gap.join("".join(CH[p[r]]) for p in pics))
    return "\n".join(lines)


def mario_pos(pic):
    rc = np.argwhere(pic == 3)
    if len(rc) == 0:
        return None
    return tuple(rc[-1])  # lowest cell


def stacks(t):
    """Rebuild the (N, 4, 13, 16) network inputs from the newest pictures of a trace.
    Only exact from the 4th decision of an episode on (earlier frames come from the random start)."""
    pic, ep = t["picture"], t["episode"]
    n = len(pic)
    out = np.zeros((n, 4, 13, 16), np.uint8)
    for k in range(4):
        sh = 3 - k
        idx = np.arange(n) - sh
        idx = np.maximum(idx, 0)
        ok = ep[idx] == ep
        # where the earlier frame is from another episode, repeat the earliest frame of this episode
        out[:, k] = pic[idx]
        bad = ~ok
        if bad.any():
            first = np.array([np.argmax(ep == e) for e in ep[bad]])
            out[bad, k] = pic[first]
    return out
