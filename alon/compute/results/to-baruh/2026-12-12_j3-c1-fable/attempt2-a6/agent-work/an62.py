import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz"); zf = np.load("work/feats_002.npz")
F = zf["f"].reshape(-1, 64, 7, 7); ep = t["episode"]; x = t["x_before"]; P = t["picture"].astype(int)
# long stalls: ep 1 at pipe 3 (x 722), ep 12 and 19 at pipe 2 (x 594)
for e, xx in ((1, 722), (12, 594), (19, 594)):
    m = np.flatnonzero((ep == e) & (x == xx))
    print(f"ep {e} stall at {xx}: {len(m)} decisions; timer pixel row 9 cols 71..75 over first 40 decisions:")
    print("   " + " ".join(str(P[i][9, 73]) for i in m[:40]))
    A = F[m][:, :, 0:2, 4:7].reshape(len(m), -1)       # rows 0-1, cols 4-6
    sd = A.std(0); order = np.argsort(-sd)[:6]
    for o in order:
        ch, rr, cc = o // 6, (o % 6) // 3, 4 + (o % 3)
        v = A[:, o]
        print(f"   ch{ch} r{rr} c{cc}: std {sd[o]:.2f} values: " + " ".join(f"{u:.1f}" for u in v[:40]))
