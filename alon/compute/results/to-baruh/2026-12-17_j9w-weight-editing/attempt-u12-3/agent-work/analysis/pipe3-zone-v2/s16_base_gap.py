"""Settled-base stalls in call 001 (standing within 2 px of 594/722/898, recorded Qmax <= 10): the sequence of
d = Q[RAB] - Q[best non-A action] (try1 = recorded Q). How variable is it from one decision to the next? Would a
constant shift produce release->press pairs quickly? (Counterfactual on recorded states only: while Mario stands at the
base the pictures do not depend on whether A is held, so the recorded rows stay valid until the first real jump.)"""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace

t, res = load_trace(1)
P = np.load(HERE / "lab_001.npz")
L = np.load(HERE / "loc_001.npz")
ep, x, q, act = t["episode"], t["x_before"], t["q"], t["action"]
stalls = []
for e in range(30):
    r = np.flatnonzero(ep == e)
    ok = np.zeros(len(r), bool)
    for k, i in enumerate(r):
        ok[k] = (min(abs(x[i] - b) for b in (594, 722, 898)) <= 2) and P["phase"][i] == 0 and q[i].max() <= 10
    k = 0
    while k < len(r):
        if ok[k]:
            j = k
            while j + 1 < len(r) and ok[j + 1]:
                j += 1
            if j - k + 1 >= 3:
                stalls.append((e, k, j, r[k:j + 1]))
            k = j + 1
        else:
            k += 1
print(f"{len(stalls)} settled stalls (>= 3 rows)")
allg = []
for e, k0, k1, rr in stalls:
    qq = q[rr]
    d = qq[:, 4] - np.max(qq[:, ~HAS_A], axis=1)
    allg.append(d)
    off = []
    for i in rr[-3:]:
        o = L["gx"][i][np.isfinite(L["gx"][i])] - x[i]
        o = o[(o > -60) & (o < 0)]
        off.append(int(round(o.max())) if len(o) else None)
    end = "dies" if k1 == len(np.flatnonzero(ep == e)) - 1 else "->" + SHORT[act[rr[-1] + 1]] + ("*" if t["random"][rr[-1] + 1] else "")
    print(f"ep {e:2d} x {x[rr[0]]} pos {k0}-{k1} ({k1 - k0 + 1} rows) {end:6s}| d median {np.median(d):5.2f} min {d.min():5.2f} "
          f"max {d.max():5.2f} | |step| median {np.median(np.abs(np.diff(d))):.2f} | first 8: " + " ".join(f"{v:.1f}" for v in d[:8])
          + f" | goomba behind (last 3) {off}")
g = np.concatenate(allg)
print(f"\nall settled rows {len(g)}: d percentiles 5/25/50/75/95: {np.percentile(g, [5, 25, 50, 75, 95]).round(2)}")
dd = np.concatenate([np.diff(a) for a in allg])
print(f"successive differences |d(t+1)-d(t)| percentiles 50/75/90/95: {np.percentile(np.abs(dd), [50, 75, 90, 95]).round(2)}")
for s in (4.0, 5.0, 5.5, 6.0, 6.5, 7.0):
    waits = []
    for a in allg:
        dec = a - s  # >0 -> RAB (A), <0 -> non-A
        w = None
        held = True  # A held on arrival
        for t_, v in enumerate(dec):
            if held and v < 0:
                held = False
            elif not held and v > 0:
                w = t_
                break
        waits.append(w)
    got = [w for w in waits if w is not None]
    print(f"shift {s:.1f}: stalls with a release->press inside the recorded stall {len(got)}/{len(waits)}; "
          f"decisions to the press: {sorted(got)}")
