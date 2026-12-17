"""Phase labels GROUND / UP / DOWN (+ APEX, UNSURE) per row from the locator (loc.npz), plus physics checks.

Definitions (rows = picture rows, larger = lower on screen; f = feet row, c = (feet+top)/2 centre):
 - support map: ground level 72 at every x; elevated levels = intervals of x_before (+-3 px) over which Mario RESTED
   (>= 4 consecutive pictures with feet within +-1 of the run median; a jump apex is flat for at most ~3 decisions).
 - GROUND(k): for a support level L valid at Mario's x (72 everywhere, elevated levels from the support map):
       (a) L-1 <= f_k <= L+1 and f_k - f_{k-1} >= -1 (not rising; landing only happens while falling), or
       (b) L-3 <= f_k <= L+1 and |f_k - f_{k-1}| <= 2 and |top_k - top_{k-1}| <= 1 (static; feet read 1-3 rows
           high in front of hills because Mario's shoes have the hill's grey level), or
       (c) L-3 <= f_k <= L-2 and L-7 <= top_k <= L-4 and both moved down or stayed (landing in front of a hill)
 - otherwise in the air: d1 = c_k - c_{k-1}, d2 = c_k - c_{k-2}
       UP if d1 <= -0.75 or (|d1| < 0.75 and d2 <= -1.0); DOWN if d1 >= 0.75 or (|d1| < 0.75 and d2 >= 1.0)
       APEX otherwise (no clear vertical motion in the air); f_k >= 82 (falling into a pit) -> DOWN
 - UNSURE: locator confidence < 1.5 while not below the picture, or the track re-acquired (|f_k - f_{k-1}| > 10).
The label of a network row i is the phase at its newest picture i (inputs are pictures i-3..i); only rows with
>= 3 earlier rows in the episode are 'rebuilt rows'.
phase codes: 0 GROUND, 1 UP, 2 DOWN, 3 APEX, 4 UNSURE.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
PH = ["GROUND", "UP", "DOWN", "APEX", "UNSURE"]


def support_map(f, ep, x):
    """Ground level 72 everywhere; elevated supports = intervals of Mario's x_before (dilated +-3 px) over which he
    RESTED (>= 4 consecutive pictures with feet within +-1 of the run median, median <= 66) at a level L.
    Returns list of (L, x_lo, x_hi)."""
    n = len(f)
    pts = {}
    k = 0
    while k < n:
        j = k
        while j + 1 < n and ep[j + 1] == ep[k] and np.abs(f[k:j + 2] - np.median(f[k:j + 2])).max() <= 1:
            j += 1
        if j - k + 1 >= 4:
            L = int(round(np.median(f[k:j + 1])))
            if L <= 66:  # drop the run's last picture (Mario may already be walking off the edge)
                pts.setdefault(L, []).extend(x[k:j].tolist())
        k = j + 1
    sup = []
    for L, xs in pts.items():
        xs = np.unique(xs)
        a = xs[0]
        for p, q in zip(xs[:-1], xs[1:]):
            if q - p > 12:
                sup.append((L, a - 2, p + 2))
                a = q
        sup.append((L, a - 2, xs[-1] + 2))
    return sup


def main():
    t, _ = load_trace(0)
    Lc = np.load(OUT / "loc.npz")
    ep = t["episode"]
    x = t["x_before"].astype(int)
    act = t["action"]
    f = Lc["y"].astype(int)
    top = Lc["top"].astype(float)
    conf = Lc["conf"]
    c = (f + top) / 2.0
    n = len(f)
    idx, valid, pos = stack_index(t)
    sup = support_map(f, ep, x)
    phase = np.full(n, 4, int)
    first = np.r_[True, ep[1:] != ep[:-1]]
    for k in range(n):
        if first[k]:
            continue
        levels = {72} | {L for L, lo, hi in sup if lo <= x[k] <= hi}
        d1 = c[k] - c[k - 1]
        k2 = k - 2 if k >= 2 and ep[k - 2] == ep[k] else k - 1
        d2 = c[k] - c[k2]
        if abs(f[k] - f[k - 1]) > 10 or (conf[k] < 1.5 and f[k] < 82):
            phase[k] = 4
            continue
        df, dt = f[k] - f[k - 1], top[k] - top[k - 1]
        g = any((L - 1 <= f[k] <= L + 1 and df >= -1) or
                (L - 3 <= f[k] <= L + 1 and abs(df) <= 2 and abs(dt) <= 1) or
                (L - 3 <= f[k] <= L - 2 and L - 7 <= top[k] <= L - 4 and df >= 0 and dt >= 0) for L in levels)
        if g:
            phase[k] = 0
        elif f[k] >= 82:
            phase[k] = 2
        elif d1 <= -0.75 or (abs(d1) < 0.75 and d2 <= -1.0):
            phase[k] = 1
        elif d1 >= 0.75 or (abs(d1) < 0.75 and d2 >= 1.0):
            phase[k] = 2
        else:
            # no clear vertical motion in the air; if at a support level it is a 1-row locator glitch on the ground
            # (90 of 102 such rows: Mario at the left screen edge on pipe 2), else a genuine apex
            phase[k] = 0 if any(L - 3 <= f[k] <= L + 1 for L in levels) else 3
    nxt_same = np.r_[ep[1:] == ep[:-1], False]
    land = np.zeros(n, bool)  # last DOWN picture before a GROUND picture (the landing happens during decision k)
    land[:-1] = (phase[:-1] == 2) & (phase[1:] == 0) & nxt_same[:-1]
    np.savez(OUT / "labels.npz", phase=phase, valid=valid, f=f, c=c, land=land)
    rb = valid
    print("elevated support intervals (feet row: x_before range):")
    for L, lo, hi in sorted(sup):
        print(f"  {L}: {lo}-{hi}")
    cnt = np.bincount(phase[rb], minlength=5)
    print("rebuilt rows:", int(rb.sum()), " phase counts:", {PH[i]: int(cnt[i]) for i in range(5)})
    stuck = np.isin(ep, [3, 4, 15, 24, 28])
    cnt2 = np.bincount(phase[rb & ~stuck], minlength=5)
    print("  excluding the 5 time-out episodes:", int((rb & ~stuck).sum()), {PH[i]: int(cnt2[i]) for i in range(5)})
    # ---------------- physics checks ----------------
    nxt = np.r_[ep[1:] == ep[:-1], False]
    prv = np.r_[False, ep[1:] == ep[:-1]]
    k_all = np.flatnonzero(prv & nxt)
    G = phase == 0
    U = phase == 1
    D = phase == 2
    press = np.zeros(n, bool)
    press[k_all] = HAS_A[act[k_all]] & ~HAS_A[act[k_all - 1]]
    # (a) jump starts
    gk = k_all[G[k_all]]
    m_press = press[gk]
    up_next = U[gk + 1]
    print("\n(a) GROUND picture k with an A press at decision k (A in a_k, not in a_k-1):", int(m_press.sum()),
          " -> UP at k+1:", int((m_press & up_next).sum()),
          " GROUND at k+1:", int((m_press & G[gk + 1]).sum()))
    print("    GROUND k -> UP k+1 transitions:", int(up_next.sum()), " of which with an A press at k:",
          int((up_next & m_press).sum()))
    bad = gk[up_next & ~m_press]
    print("    GROUND->UP without A press (ep:pos act[k-1]->act[k]):",
          " ".join(f"{ep[k]}:{pos[k]}:{NAMES[act[k - 1]]}->{NAMES[act[k]]}" for k in bad[:25]))
    nopress_hold = gk[HAS_A[act[gk]] & HAS_A[act[gk - 1]]]
    print("    GROUND k with A held through (A in a_k-1 and a_k):", len(nopress_hold), " -> UP at k+1:",
          int(U[nopress_hold + 1].sum()))
    # (b) ascent / descent run lengths
    def runs(mask):
        out = []
        k = 0
        while k < n:
            if mask[k]:
                j = k
                while j + 1 < n and mask[j + 1] and ep[j + 1] == ep[k]:
                    j += 1
                out.append((k, j))
                k = j + 1
            else:
                k += 1
        return out
    up_runs = runs(U)
    lens = np.array([b - a + 1 for a, b in up_runs])
    allA = np.array([HAS_A[act[a - 1:b + 1]].all() if a > 0 else False for a, b in up_runs])
    print("\n(b) UP run lengths (decisions): all", np.bincount(lens).tolist())
    print("    UP runs whose decisions (incl. the launch decision) all hold A:", np.bincount(lens[allA]).tolist())
    print("    UP runs with A released at some point:", np.bincount(lens[~allA]).tolist())
    down_runs = runs(D)
    dl = np.array([b - a + 1 for a, b in down_runs])
    print("    DOWN run lengths:", np.bincount(dl).tolist())
    # (c) transitions
    tr = np.zeros((5, 5), int)
    for k in k_all:
        tr[phase[k], phase[k + 1]] += 1
    print("\n(c) transition counts phase(k) -> phase(k+1) rows=from:", PH)
    for a in range(5):
        print(f"    {PH[a]:7s} " + " ".join(f"{v:6d}" for v in tr[a]))
    # (d) per-step feet change by phase
    for p in range(4):
        m = (phase == p) & prv
        d1 = (f - np.r_[0, f[:-1]])[m]
        print(f"(d) {PH[p]:6s} feet change percentiles 5/25/50/75/95:", np.percentile(d1, [5, 25, 50, 75, 95]).tolist())


if __name__ == "__main__":
    main()
