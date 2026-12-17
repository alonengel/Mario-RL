"""Q collapse near pipes: first decision with Qmax < 5 after Qmax >= 5, with x within 40 px before a pipe block.
For each event compare the hidden layer at 'pre' (3 decisions earlier) and 'post' (the collapse decision):
per-unit contributions to D1 = Q[L+A+B]-Q[R+A+B] and D2 = Q[A]-Q[R+A+B], and to the value readout.
Also aggregates over events, and over ALL low-Q decisions at the pipe bases.
python work/analysis/pipe-zone/collapse.py"""
import numpy as np

from pz import HERE, NAMES, ROOT, SHORT, load_trace, load_weights

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"], w["9.bias"]
mp = np.load(HERE / "mario_pos.npz")
gb = np.load(HERE / "goombas.npz")
H = t["hidden"].astype(np.float32)
Q = t["q"]
X = t["x_before"]
A = t["action"]
RAB, LAB, AA, RB, RA = 4, 9, 5, 3, 2
c1 = W9[LAB] - W9[RAB]
c2 = W9[AA] - W9[RAB]
m = W9.mean(0)
BLOCKS = {594: "P2", 722: "P3", 898: "P4"}

events = []
for e in range(30):
    rows = np.flatnonzero(t["episode"] == e)
    qm = Q[rows].max(1)
    for p in range(4, len(rows)):
        if qm[p] < 5 <= qm[p - 1]:
            xb = next((b for b in BLOCKS if b - 40 <= X[rows[p]] <= b + 2), None)
            if xb is None:
                continue
            events.append((e, p, rows[p - 3], rows[p], xb))
print(f"{len(events)} collapse events near pipe bases")
print("ep  pos  pipe  x_pre->x_post  top_pre->top_post  Qmax_pre->post  act_pre->post   D1 pre->post   D2 pre->post  nearest goomba")
for e, p, ipre, ipost, xb in events:
    o = gb["off"][ipost][np.isfinite(gb["off"][ipost])]
    og = int(o[np.argmin(np.abs(o))]) if len(o) else None
    d1 = lambda i: Q[i, LAB] - Q[i, RAB]
    d2 = lambda i: Q[i, AA] - Q[i, RAB]
    tp = lambda i: "?" if not np.isfinite(mp["top"][i]) else int(mp["top"][i])
    print(f"{e:2d} {p:4d}  {BLOCKS[xb]}  {X[ipre]:4d}->{X[ipost]:4d}   {tp(ipre):>3}->{tp(ipost):<3}   {Q[ipre].max():6.1f}->{Q[ipost].max():5.1f}"
          f"   {SHORT[A[ipre]]:>4}->{SHORT[A[ipost]]:<4}  {d1(ipre):6.2f}->{d1(ipost):6.2f}  {d2(ipre):6.2f}->{d2(ipost):6.2f}  {og}")

pre = np.array([ev[2] for ev in events])
post = np.array([ev[3] for ev in events])
dh = H[post] - H[pre]
print("\nMean hidden change pre->post over events (units with |mean change| > 2), with mean contributions at post:")
print("unit  h_pre  h_post   dh   | contrib@post: D1(LAB-RAB)  D2(A-RAB)  value m.h | change in D1, D2, value")
order = np.argsort(-np.abs(dh.mean(0)))
for u in order[:30]:
    if abs(dh.mean(0)[u]) < 2:
        break
    hp, hq = H[pre, u].mean(), H[post, u].mean()
    print(f"{u:4d} {hp:6.2f} {hq:6.2f} {hq - hp:6.2f} | {hq * c1[u]:10.3f} {hq * c2[u]:10.3f} {hq * m[u]:9.3f} | "
          f"{(hq - hp) * c1[u]:7.3f} {(hq - hp) * c2[u]:7.3f} {(hq - hp) * m[u]:7.3f}")

tot_pre = (H[pre] @ c1).mean() + b9[LAB] - b9[RAB]
tot_post = (H[post] @ c1).mean() + b9[LAB] - b9[RAB]
print(f"\nD1 mean pre {tot_pre:.3f} post {tot_post:.3f};  D2 mean pre {(H[pre] @ c2).mean() + b9[AA] - b9[RAB]:.3f}"
      f" post {(H[post] @ c2).mean() + b9[AA] - b9[RAB]:.3f}; bias part D1 {b9[LAB] - b9[RAB]:.3f}, D2 {b9[AA] - b9[RAB]:.3f}")

# All low-Q decisions standing at the pipe-3/4 base (x within 3 of block, Qmax<5) vs high-Q decisions approaching
base_low = np.flatnonzero(np.isin(X, [719, 720, 721, 722, 895, 896, 897, 898]) & (Q.max(1) < 5))
print(f"\nAll low-Q decisions at the pipe-3/4 bases: n={len(base_low)}")
print("Top contributors (mean over those decisions) to D1 = Q[L+A+B]-Q[R+A+B] and D2 = Q[A]-Q[R+A+B]:")
cd1 = (H[base_low] * c1).mean(0)
cd2 = (H[base_low] * c2).mean(0)
fr = (H[base_low] > 0).mean(0)
for name, cd in (("D1", cd1), ("D2", cd2)):
    o = np.argsort(-np.abs(cd))[:14]
    print(f" {name}: total {cd.sum() + (b9[LAB] - b9[RAB] if name == 'D1' else b9[AA] - b9[RAB]):.3f} = units {cd.sum():.3f} + bias "
          f"{(b9[LAB] - b9[RAB] if name == 'D1' else b9[AA] - b9[RAB]):.3f}")
    print("   " + "  ".join(f"u{u}:{cd[u]:+.3f}(on {fr[u]:.2f}, h {H[base_low, u].mean():.1f})" for u in o))
qb = Q[base_low]
print("median Q relative to max at base (low):", {NAMES[a]: round(float(np.median(qb[:, a] - qb.max(1))), 2) for a in range(12)})
np.save(HERE / "collapse_events.npy", np.array([(e, p, ipre, ipost, xb) for e, p, ipre, ipost, xb in events]))
