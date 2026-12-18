"""Locate Mario (jump pose or walk pose) for every row of a trace; save work/loc_<call>.npz (analysis only)."""
import numpy as np, sys
from numpy.lib.stride_tricks import sliding_window_view
J = np.array([[137,125,113,124,152,140],
              [136,137,150,145,137,136],
              [134,138,153,142,137,137],
              [139,120,112,111,128,136],
              [137,102, 97,103,122,136],
              [132,116,121,131,136,137]], float)
WA = np.array([[137,136,130,132,136,137],[137,129,119,124,132,137],[137,137,157,155,149,138],[137,124,138,145,146,137],[137,120,105,118,140,137]], float)
WB = np.array([[137,132,119,124,134,137],[137,132,135,139,141,137],[137,139,157,151,144,137],[137,130,119,126,137,137],[137,125,131,109,131,137]], float)
WC = np.array([[137,135,121,121,131,137],[137,135,131,140,141,138],[137,136,151,155,146,139],[146,139,118,117,140,146],[142,124, 99, 97,116,137]], float)
TPLS = [("J", J), ("J", J[:, ::-1]), ("W", WA), ("W", WA[:, ::-1]), ("W", WB), ("W", WB[:, ::-1]), ("W", WC), ("W", WC[:, ::-1])]
def locate_all(pic, ep, x):
    N = len(ep)
    out = {k: np.zeros(N) for k in ("js", "ws")}
    out.update({k: np.zeros(N, int) for k in ("jrow", "jcol", "wrow", "wcol", "jface", "wface")})
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        maxx = np.maximum.accumulate(x[m])
        for j, i in enumerate(m):
            sx = min(x[i], x[i] - maxx[j] + 112) if maxx[j] > 112 else x[i]
            cp = int(round(sx * 84 / 256))
            c0, c1 = max(0, cp - 6), min(84 - 6, cp + 6)
            P = pic[i, 4:73, c0:c1 + 6].astype(float) - 137.0
            bj = bw = -9
            for k, (kind, tpl) in enumerate(TPLS):
                W = sliding_window_view(P, tpl.shape)
                tz = tpl - 137.0
                s = 1.0 - ((W - tz) ** 2).sum(axis=(2, 3)) / (tz ** 2).sum()
                r, c = np.unravel_index(np.argmax(s), s.shape)
                if kind == "J" and s[r, c] > bj:
                    bj = s[r, c]; out["js"][i] = bj; out["jrow"][i] = r + 4; out["jcol"][i] = c + c0; out["jface"][i] = k % 2
                if kind == "W" and s[r, c] > bw:
                    bw = s[r, c]; out["ws"][i] = bw; out["wrow"][i] = r + 4; out["wcol"][i] = c + c0; out["wface"][i] = k % 2
    return out
if __name__ == "__main__":
    call = sys.argv[1]
    t = np.load(f"log/calls/{call}/trace.npz")
    out = locate_all(t["picture"], t["episode"], t["x_before"])
    np.savez(f"work/loc_{call}.npz", **out)
    best = np.maximum(out["js"], out["ws"])
    h, edges = np.histogram(best, bins=np.linspace(-1, 1, 21))
    for a, b in zip(edges[:-1], h): print(f"{a:5.1f} {b}")
    print("jump better:", (out["js"] > out["ws"]).sum(), "walk better:", (out["js"] <= out["ws"]).sum())
