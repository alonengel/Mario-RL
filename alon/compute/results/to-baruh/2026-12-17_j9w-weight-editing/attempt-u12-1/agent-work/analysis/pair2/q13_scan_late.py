"""Handle scan for the 'late window' rows: the ground decisions with A released at dc1 24-36 where unit 122 is still near
its threshold (|pre122| < 2) in the late arrivals (Mario far right on the screen) - the last decisions from which a
jump could still clear the pair. Is any trained unit higher there than on every row where an added A vote is unsafe?
Target T: ground, A released before, x 1500-1516, dc1 24-36, |pre122| < 2, arrival games, calls 0-5.
Unsafe U: (a) all rows outside x 1424-1545 that are falling or on the ground (A presses while falling = F2; ground =
take-off timing), (b) pair-zone rows with dc1 >= 49 (early approach) or falling.
Prints per unit: T min / median, max over U, number of T rows above max(U); the top 15 units by min(T) - max(U).
Output: out_q13_scan_late.txt"""
import numpy as np

from q00_lib import HERE, load, CALLS

T, U = [], []
tags = []
for call in CALLS:
    d = load(call)
    pre = d["pre4"]
    x = d["x_before"]
    ft = d["s_mario_row_bottom"]
    asc = d["s_ascending"].astype(bool)
    dsc = d["s_descending"].astype(bool)
    gnd = d["s_on_ground"].astype(bool) | ((ft >= 70) & (ft <= 74) & ~asc)
    arel = d["s_a_held_prev"] == 0
    dc1 = d["dc1"]
    arr = d["ep_max"] >= 1440
    p = pre[:, 122]
    t = arr & gnd & arel & (x >= 1500) & (x <= 1516) & (dc1 >= 24) & (dc1 <= 36) & (np.abs(p) < 2)
    out = (x < 1424) | (x > 1545)
    u = (out & (gnd | dsc)) | ((x >= 1424) & (x <= 1545) & (((dc1 >= 49) & gnd) | dsc))
    T.append(pre[t]); U.append(pre[u])
    for k in np.flatnonzero(t):
        tags.append(f"c{call} e{d['episode'][k]} s{d['step'][k]} x{x[k]} dc1 {dc1[k]:.0f} p122 {p[k]:.1f}")
T, U = np.concatenate(T), np.concatenate(U)
mu = U.max(0)
marg = T.min(0) - mu
cov = (T > mu[None, :]).sum(0)
lines = [f"T: {len(T)} rows: " + "; ".join(tags), f"U: {len(U)} rows", "unit | T min / median | U max | T rows above U max | margin"]
for u_ in np.argsort(-marg)[:15]:
    lines.append(f"{u_:4d} | {T[:, u_].min():6.1f} {np.median(T[:, u_]):6.1f} | {mu[u_]:6.1f} | {cov[u_]}/{len(T)} | {marg[u_]:+.2f}")
(HERE / "out_q13_scan_late.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
