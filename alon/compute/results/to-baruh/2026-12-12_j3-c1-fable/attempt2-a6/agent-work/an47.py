import numpy as np
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]
pc = np.load("work/pipecol_002.npy"); h = np.load("work/h_002.npy")
for name, px, lo in (("pipe2", 608, 500), ("pipe3", 736, 640), ("pipe4", 912, 810)):
    sx = px - 14
    print(name, "(stall x ~", sx, ")")
    rows = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & (x >= lo) & (x <= sx + 1))
        if m.size == 0: continue
        nst = int(((x[m] >= sx - 2) & (x[m] <= sx + 1)).sum())
        app = m[x[m] < sx - 2]
        # approach decisions with world distance D = px - x in [18, 66]  (pipe col ~ mc+6 .. mc+21.6)
        z = app[(px - x[app] >= 18) & (px - x[app] <= 66)]
        s = "".join((("J" if a[i] else "o") if r[i] else str(a[i])) for i in z)
        mind = dq[z][~r[z]].min() if (~r[z]).any() else float("nan")
        rows.append((nst, e, s, mind))
    for nst, e, s, mind in sorted(rows):
        print(f"   ep{e:2d} stall {nst:3d} | actions for D in [66..18]: {s:12s} | min non-random dq there {mind:+.1f}")
