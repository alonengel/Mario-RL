"""Task 4: offline effect of three hand edits of Linear 9 (each alone) on the 13053 rebuilt rows of call 000.
Hidden activations do not change under Linear-9 edits, so exact base hidden (hidden_exact.npz) is used.

E1a: m = W9.mean(0); b9[4] += 3; W9[4] -= (3/90)*m      (R+A+B bonus 3*(1 - v/90), v = m.h)
E1b: the same for action 3 (R+B)
E1c: for u in {349, 367}: W9[4,u] = W9[:,u].mean()
"""
import numpy as np

from lr_common import HERE, NAMES, basic, regime

d = basic()
z = np.load(HERE / "hidden_exact.npz")
rows, q0, h = z["rows"], z["q"].astype(np.float64), z["h"].astype(np.float64)
sub_all = np.load(HERE / "sub.npy", allow_pickle=False)
W9 = d["w"]["9.weight"].astype(np.float64)
b9 = d["w"]["9.bias"].astype(np.float64)
qbase = h @ W9.T + b9
assert np.abs(qbase - q0).max() < 1e-3
qmax = qbase.max(1)
reg = regime(qmax)
sub = sub_all[rows]
ep, x, pos, rnd = d["ep"][rows], d["x"][rows], d["pos"][rows], d["rnd"][rows]
a0 = qbase.argmax(1)
m = W9.mean(0)
v = h @ m
print("value readout v = m.h by regime: " + "; ".join(
    f"{r}: p5 {np.percentile(v[reg == r], 5):.1f} med {np.median(v[reg == r]):.1f} p95 {np.percentile(v[reg == r], 95):.1f}"
    for r in ("low", "mid", "high")))
print("=> E1a/E1b bonus 3*(1-v/90) by regime: " + "; ".join(
    f"{r}: p5 {3 * (1 - np.percentile(v[reg == r], 95) / 90):.2f} med {3 * (1 - np.median(v[reg == r]) / 90):.2f} "
    f"p95 {3 * (1 - np.percentile(v[reg == r], 5) / 90):.2f}" for r in ("low", "mid", "high")))


def edit(name):
    W, b = W9.copy(), b9.copy()
    if name == "E1a":
        b[4] += 3.0
        W[4] -= (3.0 / 90.0) * m
    elif name == "E1b":
        b[3] += 3.0
        W[3] -= (3.0 / 90.0) * m
    elif name == "E1c":
        for u in (349, 367):
            W[4, u] = W9[:, u].mean()
    return W, b


REGS = [("Qmax<=5", reg == "low"), ("5-50", reg == "mid"), (">50", reg == "high")]
SUBS = ["pipe", "edge", "retreat-move", "death", "other"]
summary = {}
for name in ("E1a", "E1b", "E1c"):
    W, b = edit(name)
    q1 = h @ W.T + b
    a1 = q1.argmax(1)
    ch = a1 != a0
    print(f"\n================ {name}: argmax changes in {ch.sum()} of {len(rows)} rebuilt rows ({ch.mean():.1%})")
    for rn, rm in REGS:
        print(f"  regime {rn:8s}: {ch[rm].sum():5d}/{rm.sum():5d} = {ch[rm].mean():6.1%}   by sub-situation: " + "  ".join(
            f"{s}:{ch[rm & (sub == s)].sum()}/{(rm & (sub == s)).sum()}" for s in SUBS if (rm & (sub == s)).sum()))
    # transitions in low regime
    lo = reg == "low"
    pairs = {}
    for o, n_ in zip(a0[lo & ch], a1[lo & ch]):
        pairs[(o, n_)] = pairs.get((o, n_), 0) + 1
    print("  low-regime transitions old->new: " + " ".join(f"{NAMES[o]}->{NAMES[n_]}:{c}" for (o, n_), c in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]))
    for s in SUBS:
        mm = lo & (sub == s)
        if mm.sum():
            h0 = np.bincount(a0[mm], minlength=12)
            h1 = np.bincount(a1[mm], minlength=12)
            print(f"  low/{s:12s} argmax hist old: " + " ".join(f"{NAMES[i]}:{h0[i]}" for i in np.argsort(-h0) if h0[i])
                  + "  | new: " + " ".join(f"{NAMES[i]}:{h1[i]}" for i in np.argsort(-h1) if h1[i]))
    for rn, rm in REGS:
        h0 = np.bincount(a0[rm], minlength=12)
        h1 = np.bincount(a1[rm], minlength=12)
        print(f"  {rn:8s} histogram old: " + " ".join(f"{NAMES[i]}:{h0[i]}" for i in range(12) if h0[i]))
        print(f"  {'':8s} histogram new: " + " ".join(f"{NAMES[i]}:{h1[i]}" for i in range(12) if h1[i]))
    hall = np.bincount(a1, minlength=12)
    print("  new action histogram, all rebuilt rows: " + " ".join(f"{NAMES[i]}:{hall[i]}" for i in range(12) if hall[i]))
    # margin of the new argmax in the low regime (how robust is the flip)
    srt = np.sort(q1[lo], 1)
    print(f"  low regime: new top-1 minus top-2 margin: median {np.median(srt[:, -1] - srt[:, -2]):.2f}, "
          f"p10 {np.percentile(srt[:, -1] - srt[:, -2], 10):.2f}")
    hi = (reg == "high") & ch
    print(f"  changed rows with Qmax > 50: {hi.sum()}")
    for i in np.flatnonzero(hi):
        gap = qbase[i, a0[i]] - qbase[i, a1[i]]
        print(f"    ep {ep[i]:2d} pos {pos[i]:4d} x {x[i]:4d} Qmax {qmax[i]:6.1f} v {v[i]:6.1f} sub {sub[i]:12s} "
              f"{NAMES[a0[i]]}->{NAMES[a1[i]]} old gap {gap:.3f}{' (random row)' if rnd[i] else ''}")
    mid = (reg == "mid") & ch
    print(f"  changed rows with 5 < Qmax <= 50: {mid.sum()} (listing up to 40)")
    for i in np.flatnonzero(mid)[:40]:
        gap = qbase[i, a0[i]] - qbase[i, a1[i]]
        print(f"    ep {ep[i]:2d} pos {pos[i]:4d} x {x[i]:4d} Qmax {qmax[i]:6.1f} sub {sub[i]:12s} {NAMES[a0[i]]}->{NAMES[a1[i]]} old gap {gap:.3f}")
    np.save(HERE / f"edit_{name}_argmax.npy", a1)
np.savez(HERE / "edit_rows.npz", rows=rows, a0=a0, reg=reg.astype(str), sub=sub.astype(str))
