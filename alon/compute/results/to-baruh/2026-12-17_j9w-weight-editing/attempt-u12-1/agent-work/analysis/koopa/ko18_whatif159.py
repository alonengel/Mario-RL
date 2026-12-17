"""What-if (no weight file): a capped ramp on unit 159 (the only unit above every protected row at a Koopa F2 landing).
h = relu(pre159 - T1) - relu(pre159 - T2) (two thresholded copies), form A: veto V on all A actions (-V/(T2-T1) per unit),
form B: R+B push P (+P/(T2-T1) per unit). Exact on the cached step-4 pre-activations (the copies' pre = pre159 - T).
Reports, for calls 0-5: every recorded decision whose try4 greedy action would change (non-random rows), with zone, state,
dK, before -> after, and the rows outside the Koopa zone where the ramp is active at all.
Usage: python work/analysis/koopa/ko18_whatif159.py T1 T2 V P > work/analysis/koopa/out_ko18_whatif159.txt
"""
import sys
import numpy as np
from kolib import HERE, short, zone_of

T1, T2, V, P = map(float, sys.argv[1:5])
S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"][:, 159].astype(np.float64)
ramp = np.maximum(pre - T1, 0) - np.maximum(pre - T2, 0)
frac = ramp / (T2 - T1)
print(f"unit 159 ramp T1 {T1} T2 {T2}: active rows {int((ramp > 0).sum())}; full (>= T2) {int((pre >= T2).sum())}")
act = np.flatnonzero(ramp > 0)
outside = [p for p in act if not (1540 <= S["x"][p] < 1700)]
print(f"active rows outside x 1540-1700: {len(outside)}")
for p in outside:
    print(f"   c{S['call'][p]} e{S['ep'][p]} s{S['step'][p]} x{S['x'][p]} {zone_of(S['x'][p])} pre159 {pre[p]:+.2f} "
          f"frac {frac[p]:.2f} g4 {short(S['g4'][p])} ap4 {S['ap4'][p]:+.2f}")
# need Q: rebuild from the cache files per call
from kolib import cache  # noqa: E402
for form, name in ((0, f"A-veto V={V}"), (1, f"R+B push P={P}")):
    print(f"\n=== form {name}")
    n = 0
    off = 0
    for call in range(6):
        c = cache(call)
        q = c["q4"].astype(np.float64)
        k = len(q)
        fr = frac[off:off + k]
        q2 = q.copy()
        if form == 0:
            q2[:, [2, 4, 5, 7, 9]] -= V * fr[:, None]
        else:
            q2[:, 3] += P * fr
        g, g2 = q.argmax(1), q2.argmax(1)
        for j in np.flatnonzero((g != g2) & ~S["rnd"][off:off + k].astype(bool)):
            p = off + j
            n += 1
            print(f"   c{call} e{S['ep'][p]:2d} s{S['step'][p]:4d} x{S['x'][p]:5d} {zone_of(S['x'][p]):6s} ft{S['feet'][p]:3d} "
                  f"Ah{S['ah'][p]:+d} dK {S['dK'][p]:+4.0f} pre159 {pre[p]:+6.2f} {short(g[j])} -> {short(g2[j])}")
        off += k
    print(f"   total changed non-random decisions: {n}")
