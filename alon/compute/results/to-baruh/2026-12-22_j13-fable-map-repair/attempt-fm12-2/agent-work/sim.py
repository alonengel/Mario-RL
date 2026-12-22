"""Offline check of an edited head on the recorded baseline states (no game is played):
how often and where would the chosen action change?   python work/sim.py FILE.npz [CALL]"""
import sys

import numpy as np

from conv import conv_feats, head, trace_stacks
from feat import labels
from lib import ACT, load

np.set_printoptions(linewidth=220, precision=2, suppress=True)


def report(wnew, call=0, quiet=False):
    base = dict(np.load("base.npz"))
    res, t = load(call)
    st, valid = trace_stacks(t)
    f = conv_feats(base, st)
    q0, h0 = head(dict(np.load(f"log/calls/{int(call):03d}/weights.npz")), f)
    q1, h1 = head(wnew, f)
    L = labels(t)
    non = (h0 > 0.05).sum(1)
    a0, a1 = q0.argmax(1), q1.argmax(1)
    A = np.isin(a1, [2, 4, 5, 7, 9])
    A0 = np.isin(a0, [2, 4, 5, 7, 9])
    left1, left0 = np.isin(a1, [6, 7, 8, 9]), np.isin(a0, [6, 7, 8, 9])
    ok = valid
    groups = {
        "silent (<=4 on)": ok & (non <= 4), "semi (5-39 on)": ok & (non >= 5) & (non < 40), "alive (>=40 on)": ok & (non >= 40),
        "alive ground": ok & (non >= 40) & L["below"] & (L["drow"] >= 0), "alive rising": ok & (non >= 40) & (L["drow"] < 0),
        "alive falling/air": ok & (non >= 40) & ~L["below"] & (L["drow"] >= 0),
        "alive ground enemy<=2": ok & (non >= 40) & L["below"] & (L["edist"] <= 2),
    }
    print(f"{'group':24s} {'n':>5s} changed | A before->after | left before->after | action histogram after")
    for k, m in groups.items():
        if m.sum() == 0:
            continue
        print(f"{k:24s} {m.sum():5d} {np.mean(a0[m] != a1[m]):7.3f} |   {A0[m].mean():.2f} -> {A[m].mean():.2f}    |   {left0[m].mean():.2f} -> {left1[m].mean():.2f}      | {np.bincount(a1[m], minlength=12)}")
    return q0, q1, non, L, valid


if __name__ == "__main__":
    report(dict(np.load(sys.argv[1])), sys.argv[2] if len(sys.argv) > 2 else 0)
