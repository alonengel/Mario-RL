"""First decision where call 001 differs from call 000, per episode, and which edited weight flipped it.
Step 1 changed W9[4,367] += 0.90 and W9[4,122] -= 0.18 (R+A+B row only), so Q1[4] - Q0[4] = 0.90*h367 - 0.18*h122.
For each divergence: both calls' choices, top Q values, h367, h122, and whether each edit alone flips the argmax.
Also prints call 000's next ~12 decisions after the divergence (what the baseline did instead)."""
import numpy as np

from p3c import HERE, SHORT, load_trace, weights, exact_hidden

t0, r0 = load_trace(0)
t1, r1 = load_trace(1)
rows0, h0, q0 = exact_hidden(0)
w0 = weights(0)
W9, b9 = w0["9.weight"].astype(np.float64), w0["9.bias"].astype(np.float64)
pos_in_h0 = {r: j for j, r in enumerate(rows0)}
L0 = np.load(HERE / "loc_000.npz")
P0 = np.load(HERE / "lab_000.npz")
for e in range(30):
    a = np.flatnonzero(t0["episode"] == e)
    b = np.flatnonzero(t1["episode"] == e)
    n = min(len(a), len(b))
    same = (t0["action"][a[:n]] == t1["action"][b[:n]])
    if same.all():
        print(f"ep {e:2d}: no divergence ({len(a)} vs {len(b)} rows); max_x {r0['episodes'][e]['max_x']} -> {r1['episodes'][e]['max_x']}")
        continue
    k = int(np.argmin(same))
    i0, i1 = a[k], b[k]
    assert (t0["picture"][i0] == t1["picture"][i1]).all()
    j = pos_in_h0.get(i0)
    h = h0[j].astype(np.float64)
    q = h @ W9.T + b9
    qa = q.copy(); qa[4] += 0.90 * h[367]
    qb = q.copy(); qb[4] -= 0.18 * h[122]
    qab = q.copy(); qab[4] += 0.90 * h[367] - 0.18 * h[122]
    ph = "GUDA?"[P0["phase"][i0]]
    print(f"ep {e:2d}: diverge pos {k} x {t0['x_before'][i0]} ph {ph} f{P0['f'][i0]}  call0 {SHORT[t0['action'][i0]]}{'*' if t0['random'][i0] else ''}"
          f" call1 {SHORT[t1['action'][i1]]}{'*' if t1['random'][i1] else ''} | h367 {h[367]:.2f} h122 {h[122]:.2f} | "
          f"Q0 max {q.max():.2f} RAB gap {q.max() - q[4]:.2f} | u367 alone -> {SHORT[qa.argmax()]}, u122 alone -> {SHORT[qb.argmax()]}, both -> {SHORT[qab.argmax()]}"
          f" | max_x {r0['episodes'][e]['max_x']} -> {r1['episodes'][e]['max_x']}")
    seq = []
    for p in range(k, min(k + 14, len(a))):
        i = a[p]
        seq.append(f"{p}:{t0['x_before'][i]}:{SHORT[t0['action'][i]]}{'*' if t0['random'][i] else ''}:{'GUDA?'[P0['phase'][i]]}")
    print("      call0 after:", " ".join(seq))
