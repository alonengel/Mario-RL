"""Decompose Q differences of the current network (s2) into hidden-unit contributions for selected states.
python decomp.py CALL EP STEP [STEP...] --pair A B   (default pair: R+A+B vs best action)"""
import argparse

import numpy as np

from common import NAMES, feats, net, qh, trace

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("steps", type=int, nargs="+")
p.add_argument("--a", type=int, default=4)
p.add_argument("--b", type=int, default=-1, help="-1 = best action")
p.add_argument("--net", default="s2")
p.add_argument("--top", type=int, default=8)
a = p.parse_args()
w = net(a.net)
f, ex, _ = feats(a.call)
t = trace(a.call)
for s in a.steps:
    i = np.flatnonzero((t["episode"] == a.ep) & (t["step"] == s))[0]
    q, h, z = qh(w, f[i:i + 1])
    q, h = q[0], h[0]
    b = int(q.argmax()) if a.b < 0 else a.b
    W9 = w["9.weight"]
    contrib = h * (W9[a.a] - W9[b])
    order = np.argsort(contrib)
    tot = q[a.a] - q[b]
    print(f"c{a.call} e{a.ep} s{s} x {t['x_before'][i]} act {NAMES[t['action'][i]]}: Q[{NAMES[a.a]}]-Q[{NAMES[b]}] = {tot:+.2f}"
          f" (bias {w['9.bias'][a.a] - w['9.bias'][b]:+.2f})")
    print("   most negative:", ", ".join(f"{u}:{contrib[u]:+.2f}(h{h[u]:.1f})" for u in order[:a.top]))
    print("   most positive:", ", ".join(f"{u}:{contrib[u]:+.2f}(h{h[u]:.1f})" for u in order[::-1][:a.top]))
