"""Face waits at pipe 3 (x == 722, on the ground) in calls 000-002, unique states:
arrival with A held or free, decisions until the first release (and whether it was random), outcome.
python facestats.py"""
import numpy as np

from common import HAS_A, ME, SHORT, load_call

for c in (0, 1, 2):
    d = load_call(c, feat=False)
    cl = np.load(ME / f"classes{c:03d}.npz")
    ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
    print(f"== call {c}")
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        k = 0
        while k < len(m):
            if 717 <= x[m[k]] <= 724 and (k == 0 or x[m[k - 1]] < 717):
                k0 = k
                k1 = k
                while k1 + 1 < len(m) and 717 <= x[m[k1 + 1]] <= 724:
                    k1 += 1
                if cl["dup"][m[k0]]:
                    k = k1 + 1
                    continue
                prevA = HAS_A[a[m[k0 - 1]]] if k0 > 0 else False
                # first non-A decision during the wait
                rel = [kk for kk in range(k0, k1 + 1) if not HAS_A[a[m[kk]]]]
                after = "PASS" if x[m].max() >= 770 and np.flatnonzero(x[m] >= 770)[0] > k1 else (
                    "died here" if k1 == len(m) - 1 else f"left (next x {x[m[k1 + 1]]})")
                if rel:
                    r0 = rel[0]
                    rs = f"first release after {r0 - k0} dec ({SHORT[a[m[r0]]]}{'*' if rnd[m[r0]] else ''})"
                else:
                    rs = "no release"
                acts = "".join(SHORT[a[m[kk]]][0] for kk in range(k0, min(k1 + 1, k0 + 12)))
                print(f"  ep {e:2d} s{st[m[k0]]:4d}: {k1 - k0 + 1:4d} dec at face, arrived A {'held' if prevA else 'free'}; {rs}; {after}")
                k = k1 + 1
            else:
                k += 1
