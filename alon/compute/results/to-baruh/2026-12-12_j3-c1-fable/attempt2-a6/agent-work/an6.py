import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"].astype(float)
PITS = [(1104, 1136), (1376, 1424)]
MC = 39.6; S = 256/84
n = len(x)
I = np.zeros((n, 7), bool)
for (a, b) in PITS:
    pl = MC + (a - x)/S; pr = MC + (b - x)/S
    for c in range(7):
        lo, hi = 8*c+10, 8*c+26
        I[:, c] |= (pl < hi) & (pr > lo) & (pl < 84) & (pr > 0)
print("frames with pit in col c:", I[valid].sum(0))
for row in (6, 5):
    A = f[valid][:, :, row, :]  # n, 64, 7
    Iv = I[valid]
    on = np.array([[A[Iv[:, c], ch, c].mean() for c in range(7)] for ch in range(64)])
    off = np.array([[A[~Iv[:, c], ch, c].mean() for c in range(7)] for ch in range(64)])
    fr_on = np.array([[(A[Iv[:, c], ch, c] > 0.05).mean() for c in range(7)] for ch in range(64)])
    fr_off = np.array([[(A[~Iv[:, c], ch, c] > 0.05).mean() for c in range(7)] for ch in range(64)])
    score = (on - off)[:, 2:7].mean(1)
    print("row", row, "top channels by on-off (cols 2..6):")
    for ch in np.argsort(-score)[:10]:
        print(f" ch{ch:2d} on {on[ch]} off {off[ch]}")
        print(f"      fr_on {fr_on[ch]} fr_off {fr_off[ch]}")
