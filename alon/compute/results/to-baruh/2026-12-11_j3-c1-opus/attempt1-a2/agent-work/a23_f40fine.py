import numpy as np
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ground = feet >= 70; air = feet <= 67
for edge, name in ((1108, "pit1"), (1378, "pit2")):
    print(f"{name} (near edge {edge}): F40 row6 cols 0..6 vs distance to near edge (edge - x); ground | air")
    for dist in range(112, -50, -7):
        xs = edge - dist
        g = ground & (x > xs - 4) & (x <= xs + 3); a = air & (x > xs - 4) & (x <= xs + 3)
        gs = " ".join(f"{v:4.2f}" for v in Fe[g, 40, 6, :].mean(0)) if g.sum() else " " * 34
        as_ = " ".join(f"{v:4.2f}" for v in Fe[a, 40, 6, :].mean(0)) if a.sum() else ""
        print(f"  d={dist:4d} (x~{xs}) g{g.sum():2d}: {gs} | a{a.sum():2d}: {as_}")
