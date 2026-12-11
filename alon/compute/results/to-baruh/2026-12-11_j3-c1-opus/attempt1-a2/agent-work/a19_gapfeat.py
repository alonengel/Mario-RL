import numpy as np
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ground = feet >= 70
conds = {
 "flat 1150-1280": ground & (x >= 1150) & (x <= 1280),
 "gap far 1001-1022": ground & (x >= 1001) & (x <= 1022),
 "gap mid 1023-1046": ground & (x >= 1023) & (x <= 1046),
 "gap near 1047-1100": ground & (x >= 1047) & (x <= 1100),
 "p2 far 1290-1315": ground & (x >= 1290) & (x <= 1315),
 "p2 mid 1316-1335": ground & (x >= 1316) & (x <= 1335),
}
M = {k: Fe[c].mean(0) for k, c in conds.items()}
for k, c in conds.items(): print(k, c.sum())
# channels with the biggest change in row 6 / row 5 between flat and gap-mid
for r in (6, 5):
    diff = np.abs(M["gap mid 1023-1046"][:, r, :] - M["flat 1150-1280"][:, r, :]).sum(1)
    o = np.argsort(diff)[::-1][:8]
    print(f"\nrow {r}: channels with biggest |gap-mid - flat| summed over cols:", [(int(ch), round(float(diff[ch]), 2)) for ch in o])
    for ch in o[:6]:
        print(f" ch {ch}:")
        for k in conds:
            print(f"   {k:20s} " + " ".join(f"{v:5.2f}" for v in M[k][ch, r, :]))
