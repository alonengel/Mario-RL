"""Mean 7x7 maps of active channels, overall and per situation."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=1, suppress=True, linewidth=220)
d = load()
F = d["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
np.save(ME / "active_channels.npy", np.array(ACT))
q = d["q"]
sx, pd, x = d["sx"], d["pipe_dist"], d["x_before"]
fd = np.load(ME / "framediff.npy")
sit = {
    "all": np.ones(len(x), bool),
    "run(Qmax>40,sx>=90)": (q.max(1) > 40) & (sx >= 90),
    "pinned(sx<=6)": sx <= 6,
    "pipe_ahead(0<=pd<=12)": (pd >= 0) & (pd <= 12),
    "static(meandiff<0.2)": fd[:, 0] < 0.2,
}
for k, m in sit.items():
    print(k, int(m.sum()))
for c in ACT:
    print(f"\n===== channel {c}")
    maps = [F[m, c].mean(0) for m in sit.values()]
    for r in range(7):
        print("   ".join(" ".join(f"{v:4.1f}" for v in mp[r]) for mp in maps))
