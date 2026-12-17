"""How large must an R+B veto on unit 7 (relu(pre367 - 6), 'blocked by a tall pipe') be to cancel unit 10's false R+B
push at the pipe-4 base under camera offsets? And what does such a veto change on the recorded data?
need(row) = (Q[R+B] - max_{b != R+B} Q[b]) / h7 for camscan rows (k = +1..+3, any plausibility) where unit 10 decides
the greedy action in x 840-950; the veto must exceed that for every row with h7 > 0. Rows with h7 = 0 cannot be gated.
Second part: on the unshifted recorded rows of calls 0-3, the rows where a veto of size V on unit 7 changes the try2
greedy action, for V = 0.5, 1.0, 2.0 (listed by zone and transition).
Usage: python work/analysis/critic/c18_gate_need.py"""
import numpy as np

from crlib import HERE, load, nets, ZNAMES, SH, HA

w = nets()["try2"]
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (0, 1, 2, 3)}
call, idx = S[0]["call"], S[0]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
x = np.concatenate([D[c]["x_before"][idx[call == c]] for c in (0, 1, 2, 3)])
zone = np.concatenate([D[c]["zone"][idx[call == c]] for c in (0, 1, 2, 3)])
rnd = np.concatenate([D[c]["random"][idx[call == c]] for c in (0, 1, 2, 3)])
needs, nogate = [], 0
for k in (1, 2, 3):
    p = S[k]["pre"].astype(np.float64)
    h = np.maximum(p, 0)
    q = h @ W9.T + b9
    q0 = q - h[:, [10]] * W9[:, 10][None, :]
    dec = (q.argmax(1) != q0.argmax(1)) & (x >= 840) & (x < 950)
    for i in np.flatnonzero(dec):
        oth = q[i].copy()
        oth[3] = -np.inf
        excess = q[i, 3] - oth.max()
        if h[i, 7] <= 0:
            nogate += 1
            continue
        needs.append(excess / h[i, 7])
needs = np.array(needs)
print(f"camscan rows where unit 10 decides at x 840-950: {len(needs) + nogate}; with h7 = 0 (cannot be gated): {nogate}")
if len(needs):
    print(f"veto needed per unit of h7: max {needs.max():.3f}, q90 {np.quantile(needs, .9):.3f}, median "
          f"{np.median(needs):.3f}")
# collateral of the veto on recorded rows (unshifted)
p0 = S[0]["pre"].astype(np.float64)
h0 = np.maximum(p0, 0)
q_base = h0 @ W9.T + b9
g_base = q_base.argmax(1)
for V in (0.5, 1.0, 2.0):
    q = q_base.copy()
    q[:, 3] -= V * h0[:, 7]
    g = q.argmax(1)
    ch = (g != g_base) & ~rnd
    zc = np.bincount(zone[ch], minlength=len(ZNAMES))
    trans = {}
    for i in np.flatnonzero(ch):
        key = f"{SH[g_base[i]]}->{SH[g[i]]}"
        trans[key] = trans.get(key, 0) + 1
    aflip = (ch & (HA[g] != HA[g_base])).sum()
    print(f"V {V}: recorded non-random decisions changed {ch.sum()} (A-status flips {aflip}; by call "
          f"{np.bincount(call[ch], minlength=4).tolist()}): " + " ".join(f"{ZNAMES[z]}:{n}" for z, n in enumerate(zc) if n)
          + " | " + " ".join(f"{a}:{b}" for a, b in sorted(trans.items(), key=lambda kv: -kv[1])))
    if V == 1.0:
        for i in np.flatnonzero(ch & (HA[g] != HA[g_base])):
            c, j = int(call[i]), int(idx[i])
            d = D[c]
            st = "gnd" if d["on_ground"][j] else ("asc" if d["ascending"][j] else ("desc" if d["descending"][j] else "air"))
            print(f"   A-flip: c{c} ep{d['episode'][j]} s{d['step'][j]} x{d['x_before'][j]} {st} h7 {h0[i, 7]:.2f} "
                  f"{SH[g_base[i]]}->{SH[g[i]]}")
