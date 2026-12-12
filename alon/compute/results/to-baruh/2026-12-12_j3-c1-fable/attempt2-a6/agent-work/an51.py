import numpy as np, sys
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]; H = t["hidden"]
for name, px, lo in (("pipe2", 608, 480), ("pipe3", 736, 640)):
    sx = px - 14
    print(name)
    rows = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & (x >= lo) & (x <= sx + 1))
        if m.size == 0: continue
        nst = int(((x[m] >= sx - 2) & (x[m] <= sx + 1)).sum())
        app = m[x[m] < sx - 2]
        z = app[(px - x[app] >= 18) & (px - x[app] <= 94)]
        s = "".join((("J" if a[i] else "o") if r[i] else str(a[i])) for i in z)
        d = " ".join(f"{dq[i]:+.1f}" for i in z)
        rows.append((nst, e, s, d))
    for nst, e, s, d in sorted(rows):
        if nst >= 5: print(f"   ep{e:2d} stall {nst:3d} | D 94..18: {s:12s} | {d}")
    print("   no-stall examples:")
    for nst, e, s, d in sorted(rows)[:4]: print(f"   ep{e:2d} stall {nst:3d} | D 94..18: {s:12s} | {d}")
