"""Offline evaluator for hand-specified W9/b9 edits on the 13053 rebuilt baseline rows (exact hidden, float64).
Reports argmax changes by state and A-press/hold consequences. No game play; this is not a score prediction."""
import numpy as np
from syn_common import load, NAMES, HAS_A

D = load()
ROWS, H, Q0 = D["rows"], D["h"], D["q"]
W9b = D["w"]["9.weight"].astype(np.float64)
b9b = D["w"]["9.bias"].astype(np.float64)
A0 = Q0.argmax(1)
QMAX = Q0.max(1)
ep, x, ph = D["ep"][ROWS], D["x"][ROWS], D["phase"][ROWS]
prevA = np.array([HAS_A[a] if a >= 0 else False for a in D["prev"][ROWS]])
sub = D["sub"][ROWS]
PIPES = np.array([594, 722, 898])
dist_sig = (PIPES[None] - x[:, None]).astype(float)
dist_sig[dist_sig < -6] = 1e9
dnext = dist_sig.min(1)              # px to the next pipe block ahead (>= -6)
atbase = np.abs(dnext) <= 6
gk = np.full(len(ROWS), -1)
for i in range(len(ROWS)):
    if ph[i] == 0:
        gk[i] = gk[i - 1] + 1 if (i > 0 and ep[i - 1] == ep[i] and ph[i - 1] == 0 and gk[i - 1] >= 0) else 0
low, mid, high = QMAX <= 5, (QMAX > 5) & (QMAX <= 50), QMAX > 50
CATS = {
    "LOW base settled(G k>=3)": low & atbase & (gk >= 3),
    "LOW base first G (k0-2)": low & atbase & (gk >= 0) & (gk <= 2),
    "LOW base airborne": low & atbase & ((ph == 1) | (ph == 2)),
    "LOW edge x600-640": low & (sub == "edge") & (x >= 600) & (x <= 640),
    "LOW edge x800-830": low & (sub == "edge") & (x >= 800) & (x <= 830),
    "LOW retreat-move": low & (sub == "retreat-move"),
    "LOW other/death": low & ((sub == "other") | (sub == "death")) & ~atbase,
    "MID at base (|d|<=6)": mid & atbase,
    "MID approach (6<d<=80)": mid & (dnext > 6) & (dnext <= 80),
    "MID other": mid & ~atbase & ~((dnext > 6) & (dnext <= 80)),
    "HIGH approach (6<d<=80)": high & (dnext > 6) & (dnext <= 80),
    "HIGH ground": high & (ph == 0) & ~((dnext > 6) & (dnext <= 80)),
    "HIGH up": high & (ph == 1) & ~((dnext > 6) & (dnext <= 80)),
    "HIGH down": high & (ph == 2) & ~((dnext > 6) & (dnext <= 80)),
}


def new_q(delta_w=None, delta_b=None):
    W9 = W9b.copy() if delta_w is None else W9b + delta_w
    b9 = b9b.copy() if delta_b is None else b9b + delta_b
    return H @ W9.T + b9


def hist(a):
    c = np.bincount(a, minlength=12)
    o = np.argsort(-c)
    return " ".join(f"{NAMES[k]}:{c[k]}" for k in o if c[k] > 0)[:110]


def report(name, Qn, show_high=12):
    A1 = Qn.argmax(1)
    ch = A1 != A0
    srt = np.sort(Qn, 1)
    marg = srt[:, -1] - srt[:, -2]
    print(f"\n=== {name}: changed {ch.sum()}/{len(ch)}  LOW {ch[low].sum()}/{low.sum()} ({ch[low].mean():.1%})  "
          f"MID {ch[mid].sum()}/{mid.sum()} ({ch[mid].mean():.1%})  HIGH {ch[high].sum()}/{high.sum()} ({ch[high].mean():.1%})")
    for k, s in CATS.items():
        if s.sum() == 0:
            continue
        print(f"  {k:26s} n={s.sum():5d} chg {ch[s].mean():5.1%}  new: {hist(A1[s])}   | med margin {np.median(marg[s]):.2f}")
    # A consequences (prev decision's A state taken from the record)
    for lab, s in (("LOW", low), ("MID", mid), ("HIGH", high)):
        pa, a0, a1 = prevA[s], HAS_A[A0[s]], HAS_A[A1[s]]
        print(f"  {lab}: fresh press added {int(((~pa) & ~a0 & a1).sum())}, removed {int(((~pa) & a0 & ~a1).sum())}; "
              f"held A released {int((pa & a0 & ~a1).sum())}, release->held {int((pa & ~a0 & a1).sum())}")
    hs = np.flatnonzero(ch & high)
    if show_high and len(hs):
        print(f"  HIGH changes (first {min(show_high, len(hs))}): " + "; ".join(
            f"e{ep[i]}:x{x[i]}:{'GUDA?'[ph[i]] if ph[i] < 5 else '?'}:{NAMES[A0[i]]}>{NAMES[A1[i]]}:{Q0[i, A0[i]] - Q0[i, A1[i]]:.2f}" for i in hs[:show_high]))
    return A1


def baseline_table():
    print("baseline argmax by category")
    for k, s in CATS.items():
        print(f"  {k:26s} n={s.sum():5d}  {hist(A0[s])}")
