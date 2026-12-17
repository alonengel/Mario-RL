"""Offline check of an edited network on the recorded states of a scoring call.
python offline_eval.py EDITED.npz [--call C] [--ref REF.npz]
Compares greedy actions of EDITED vs REF (default: the weights used in that call) on the exact recorded states.
This only describes what the edit changes at the first deviation; it is not a score."""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def qvals(w, feat):
    h = np.maximum(feat @ w["7.weight"].T + w["7.bias"], 0)
    return h @ w["9.weight"].T + w["9.bias"], h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("--call", type=int, default=0)
    p.add_argument("--ref", default="")
    a = p.parse_args()
    folder = ROOT / "log" / "calls" / f"{a.call:03d}"
    t = np.load(folder / "trace.npz")
    c = np.load(ROOT / "work" / "cache" / f"feat{a.call:03d}.npz")
    feat, exact = c["feat"].astype(np.float32), c["exact"]
    ref = dict(np.load(a.ref)) if a.ref else dict(np.load(folder / "weights.npz"))
    new = dict(np.load(a.npz))
    q0, h0 = qvals(ref, feat)
    q1, h1 = qvals(new, feat)
    a0, a1 = q0.argmax(1), q1.argmax(1)
    x = t["x_before"]
    mq = q0.max(1)
    cats = {"stuck(<5)": mq < 5, "mid(5-40)": (mq >= 5) & (mq <= 40), "normal(>40)": mq > 40}
    print(f"exact states: {exact.sum()} / {len(exact)}")
    for name, m in cats.items():
        m = m & exact
        ch = m & (a0 != a1)
        print(f"{name:12s} n={m.sum():6d} changed={ch.sum():6d} ({100 * ch.sum() / max(1, m.sum()):.1f}%)")
        if ch.sum():
            pairs = {}
            for i in np.flatnonzero(ch):
                k = (NAMES[a0[i]], NAMES[a1[i]])
                pairs[k] = pairs.get(k, 0) + 1
            top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
            print("   ", ", ".join(f"{u}->{v}:{n}" for (u, v), n in top))
    print("changed decisions by x bin (all categories):")
    for b0 in range(0, 3400, 100):
        m = exact & (x >= b0) & (x < b0 + 100)
        if m.sum() == 0:
            continue
        ch = m & (a0 != a1)
        if ch.sum():
            print(f"  x {b0:4d}-{b0 + 100:4d}: {ch.sum():5d} / {m.sum():5d}")
    new_hist = np.bincount(a1[exact], minlength=12)
    print("new greedy histogram:", {NAMES[i]: int(new_hist[i]) for i in range(12) if new_hist[i]})


if __name__ == "__main__":
    main()
