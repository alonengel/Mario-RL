"""Clean Q-collapse events at the pipe-3/4 bases: Qmax(pre) >= 20 three decisions earlier, Qmax(post) < 5, x(post) within
6 px of the block. Units switching on/off, per-unit contributions to D1 = Q[L+A+B]-Q[R+A+B], D2 = Q[A]-Q[R+A+B],
D3 = Q[R+A]-Q[R+A+B] and to the value readout v = mean_a Q[a] (bias excluded).
python work/analysis/pipe-zone/collapse2.py"""
import numpy as np

from pz import HERE, ROOT, SHORT, load_trace, load_weights

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"], w["9.bias"]
mp = np.load(HERE / "mario_pos.npz")
H = t["hidden"].astype(np.float32)
Q, X, A = t["q"], t["x_before"], t["action"]
c = {"D1 L+A+B-R+A+B": W9[9] - W9[4], "D2 A-R+A+B": W9[5] - W9[4], "D3 R+A-R+A+B": W9[2] - W9[4], "value": W9.mean(0)}
bias = {"D1 L+A+B-R+A+B": b9[9] - b9[4], "D2 A-R+A+B": b9[5] - b9[4], "D3 R+A-R+A+B": b9[2] - b9[4], "value": b9.mean()}
ev = []
for e in range(30):
    rows = np.flatnonzero(t["episode"] == e)
    qm = Q[rows].max(1)
    for p in range(3, len(rows)):
        i = rows[p]
        if qm[p] < 5 <= qm[p - 1] and qm[p - 3] >= 20 and any(abs(X[i] - b) <= 6 for b in (722, 898)):
            ev.append((e, p, rows[p - 3], i))
print(f"{len(ev)} clean collapse events:")
for e, p, a, b in ev:
    print(f"  ep {e:2d} pos {p:4d}: x {X[a]}->{X[b]}  top {mp['top'][a]}->{mp['top'][b]}  Qmax {Q[a].max():.1f}->{Q[b].max():.1f}"
          f"  action {SHORT[A[a]]}->{SHORT[A[b]]}  argmax(post) {SHORT[int(Q[b].argmax())]}")
pre = np.array([v[2] for v in ev])
post = np.array([v[3] for v in ev])
on = (H[pre] <= 0) & (H[post] > 0)
off = (H[pre] > 0) & (H[post] <= 0)
print("\nunits switching ON (pre 0 -> post >0) in >= 3 events:", [(int(u), int(on[:, u].sum())) for u in np.argsort(-on.sum(0)) if on[:, u].sum() >= 3])
print("units switching OFF (pre >0 -> post 0) in >= 3 events:", [(int(u), int(off[:, u].sum())) for u in np.argsort(-off.sum(0)) if off[:, u].sum() >= 3])
for name, cv in c.items():
    pre_tot = (H[pre] @ cv).mean() + bias[name]
    post_tot = (H[post] @ cv).mean() + bias[name]
    dcon = ((H[post] - H[pre]) * cv).mean(0)
    o = np.argsort(-np.abs(dcon))[:10]
    print(f"\n{name}: mean pre {pre_tot:+.2f} -> post {post_tot:+.2f} (change {post_tot - pre_tot:+.2f}); biggest unit changes:")
    print("   " + "  ".join(f"u{u}:{dcon[u]:+.2f}" for u in o))
    pc = (H[post] * cv).mean(0)
    o2 = np.argsort(-np.abs(pc))[:10]
    print("   level at post: " + "  ".join(f"u{u}:{pc[u]:+.2f}" for u in o2) + f"  bias:{bias[name]:+.2f}")
print("\nmean activation pre/post of key units:")
for u in (349, 367, 322, 432, 379, 129, 137, 463, 335, 244, 148, 446, 267, 471, 313, 280, 102, 153, 170, 189, 93, 343):
    print(f"  u{u}: {H[pre, u].mean():6.2f} -> {H[post, u].mean():6.2f}   W9 col (centered) R+A+B {W9[4, u] - W9[:, u].mean():+.2f}"
          f" L+A+B {W9[9, u] - W9[:, u].mean():+.2f} A {W9[5, u] - W9[:, u].mean():+.2f} R+A {W9[2, u] - W9[:, u].mean():+.2f}")
