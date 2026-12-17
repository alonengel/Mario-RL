"""Offline check of an edit relative to the current network (log/steps/02) on calls 0-2:
every exact, non-random recorded decision whose greedy action changes, with x, step, old -> new, margins.
Also: for call 2 (played by the current network) the FIRST changed decision of each episode, i.e. where a replay of
that game would diverge. python diffcheck.py EDIT.npz [--ref REF.npz] [--all]"""
import argparse

import numpy as np

from common import CUR, NAMES, load_net, qh, trace

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("--ref", default=str(CUR))
p.add_argument("--all", action="store_true")
a = p.parse_args()
ref, new = load_net(a.ref), load_net(a.npz)
regions = [(0, 240), (240, 340), (340, 600), (600, 735), (735, 810), (810, 905), (905, 1400), (1400, 1480),
           (1480, 1540), (1540, 3300)]
for call in (0, 1, 2):
    t = trace(call)
    q0, h0, _ = qh(ref, t["feat"])
    q1, h1, _ = qh(new, t["feat"])
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ok = t["exact"] & ~t["random"]
    ch = ok & (a0 != a1)
    x = t["x_before"]
    print(f"\n=== call {call}: {ch.sum()} changed of {ok.sum()} exact non-random decisions")
    for (x0, x1) in regions:
        m = ch & (x >= x0) & (x < x1)
        if m.sum():
            pairs = {}
            for i in np.flatnonzero(m):
                k = f"{NAMES[a0[i]]}->{NAMES[a1[i]]}"
                pairs[k] = pairs.get(k, 0) + 1
            print(f"  x {x0:4d}-{x1:4d}: {m.sum():4d} changed / {(ok & (x >= x0) & (x < x1)).sum():5d}  "
                  + ", ".join(f"{k}:{v}" for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])))
    lim = None if a.all else 60
    for i in np.flatnonzero(ch)[:lim]:
        s0 = np.sort(q0[i])[::-1]
        s1 = np.sort(q1[i])[::-1]
        print(f"    ep {t['episode'][i]:2d} s{t['step'][i]:4d} x{x[i]:5d} {NAMES[a0[i]]:6s}-> {NAMES[a1[i]]:6s} "
              f"(played {NAMES[t['action'][i]]}) ref gap {s0[0] - s0[1]:.2f} new gap {s1[0] - s1[1]:.2f}")
    if call == 2:
        print("  first divergence per episode (call 2 was played by the current network):")
        for e in range(30):
            m = np.flatnonzero(ch & (t["episode"] == e))
            if len(m):
                i = m[0]
                print(f"    ep {e:2d}: s{t['step'][i]} x{x[i]} {NAMES[a0[i]]} -> {NAMES[a1[i]]} (game max {t['res']['episodes'][e]['max_x']})")
