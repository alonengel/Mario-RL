"""Which hidden units encode 'goomba close ahead'? Uses the located gap (Mario's right edge to the nearest goomba box
ahead) over calls 0-2 (exact rows, Mario not pinned at the screen edge). Prints, per gap bin, the mean activation of the
units that are most selective for gap 0-40 px versus no goomba within 120 px."""
import numpy as np

from common import ROOT, trace
from locate import COLPX, ROWPX

OUT = ROOT / "work" / "agents2" / "late-enemies"


def gaps(call):
    t = trace(call)
    L = np.load(OUT / f"loc_{call}.npz")
    N = len(t["episode"])
    gap = np.full(N, np.nan)
    for i in range(N):
        best = np.nan
        for k in range(min(L["ng"][i], 4)):
            g0, g1 = L["g"][i, k]
            if g1 >= L["mc"][i, 0]:
                d = (g0 - L["mc"][i, 1]) * COLPX
                if np.isnan(best) or d < best:
                    best = d
        gap[i] = best
    feet = np.where(L["mr"][:, 1] >= 0, (72 - L["mr"][:, 1] - 1) * ROWPX, np.nan)
    return gap, feet, L["mc"][:, 0]


if __name__ == "__main__":
    H, G, F, X, C = [], [], [], [], []
    for call in (0, 1, 2):
        t = trace(call)
        gap, feet, mc0 = gaps(call)
        ok = t["exact"] & (mc0 > 8)  # exclude Mario pinned at the left edge
        H.append(t["hidden"][ok].astype(np.float32))
        G.append(gap[ok])
        F.append(feet[ok])
        X.append(t["x_before"][ok])
        C.append(np.full(ok.sum(), call))
    H, G, F, X, C = map(np.concatenate, (H, G, F, X, C))
    np.savez(OUT / "gapunits.npz", G=G, F=F, X=X, C=C)
    close = (G >= -5) & (G <= 40)
    far = np.isnan(G) | (G > 120)
    alive = np.flatnonzero(H.max(0) > 0)
    mc, mf = H[close].mean(0), H[far].mean(0)
    pc, pf = (H[close] > 0).mean(0), (H[far] > 0).mean(0)
    score = (pc - pf)
    order = alive[np.argsort(-score[alive])][:15]
    print(f"close states {close.sum()}, far states {far.sum()}")
    print("unit  active%close active%far  mean_close mean_far")
    for u in order:
        print(f"{u:4d}  {100 * pc[u]:6.1f}  {100 * pf[u]:6.1f}  {mc[u]:7.2f}  {mf[u]:7.2f}")
    bins = [(-30, -5), (-5, 10), (10, 25), (25, 40), (40, 60), (60, 90), (90, 150)]
    for u in list(order[:8]) + [122, 139, 432]:
        s = f"unit {u:3d}: "
        for (a, b) in bins:
            m = (G >= a) & (G < b)
            s += f"[{a},{b}) {H[m, u].mean():5.1f}/{100 * (H[m, u] > 0).mean():3.0f}%  "
        m = far
        s += f"far {H[m, u].mean():5.1f}/{100 * (H[m, u] > 0).mean():3.0f}%"
        print(s)
