"""List every recorded greedy decision (exact, non-random rows; unique states across calls 000-002, i.e. rows whose
action prefix is not repeated in a later call) that changes between the current network and an edited one.
python evalchanges.py EDITED.npz [--all]   (--all: also count duplicated rows)"""
import sys

import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, pre, qfrom

new = load_net(sys.argv[1])
ref = load_net(NETS[2])
use_all = "--all" in sys.argv
tot = 0
summary = {}
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    tr = np.load(ME / f"track{c:03d}.npz")
    m = d["exact"] & ~d["random"].astype(bool) & (use_all | ~cl["dup"])
    idx = np.flatnonzero(m)
    q0 = qfrom(ref, pre(ref, d["feat"][idx]))
    q1 = qfrom(new, pre(new, d["feat"][idx]))
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ch = np.flatnonzero(a0 != a1)
    print(f"== call {c}: {len(idx)} rows checked, {len(ch)} greedy changes")
    for k in ch:
        i = idx[k]
        s0 = np.sort(q0[k])[::-1]
        key = (str(cl["cls"][i]), SHORT[a0[k]], SHORT[a1[k]])
        summary[key] = summary.get(key, 0) + 1
        print(f"  ep{d['episode'][i]:2d} s{d['step'][i]:4d} x{d['x_before'][i]:5d} h{tr['height'][i]:6.1f} {cl['cls'][i]:6s} "
              f"prevA={'A' if cl['prevA'][i] else '-'} {SHORT[a0[k]]:4s}->{SHORT[a1[k]]:4s} maxQ {q0[k].max():6.1f} "
              f"old gap {s0[0] - s0[1]:.2f}  A-change {'press/hold' if HAS_A[a1[k]] and not HAS_A[a0[k]] else ('release' if HAS_A[a0[k]] and not HAS_A[a1[k]] else 'same')}")
    tot += len(ch)
print("total changes:", tot)
for k, v in sorted(summary.items(), key=lambda kv: -kv[1]):
    print(f"  {k[0]:6s} {k[1]}->{k[2]}: {v}")
