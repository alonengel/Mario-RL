"""Event extraction for the pipe-2 -> pipe-3 approach in calls 000-002.

Per decision: surface height s(x) (pipe 2 top = 48 px for 595 < x < 640, pipe 3 top = 64 px for 723 < x < 768,
else ground 0), tracker height h, on-surface flag |h - s| <= 6, A press / release edges (action vs previous action).
A jump start = press edge while on (or within 10 px of) a surface, followed by a rise of >= 5 px at the next picture.
Writes events{CALL}.npz with per-row arrays (s, onS, press, release, jstart, hold) and prints one line per episode.
hold[i] = number of consecutive decisions with A starting at i (only meaningful at jump starts).
python events.py CALL [--quiet]
"""
import sys

import numpy as np

from common import HAS_A, ME, SHORT, load_call


def surface(x):
    s = np.zeros(len(x))
    s[(x > 595) & (x < 640)] = 48
    s[(x > 723) & (x < 768)] = 64
    s[(x > 899) & (x < 944)] = 64
    s[(x > 435) & (x < 480)] = 32
    return s


def compute(c):
    d = load_call(c, feat=False)
    tr = np.load(ME / f"track{c:03d}.npz")
    ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
    h = tr["height"]
    N = len(x)
    s = surface(x)
    hs = h - s
    onS = np.isfinite(h) & (np.abs(hs) <= 6)
    same = np.r_[False, ep[1:] == ep[:-1]]
    pA = np.r_[False, HAS_A[a[:-1]]] & same
    A = HAS_A[a]
    press = A & ~pA
    release = ~A & pA
    nxt_same = np.r_[ep[1:] == ep[:-1], False]
    hn = np.r_[h[1:], np.nan]
    rise = nxt_same & np.isfinite(hn) & np.isfinite(h) & (hn - h >= 5)
    jstart = press & np.isfinite(h) & (hs <= 10) & (hs >= -6) & rise
    hold = np.zeros(N, int)
    for i in range(N - 1, -1, -1):
        if A[i]:
            hold[i] = 1 + (hold[i + 1] if (i + 1 < N and nxt_same[i]) else 0)
    return dict(d=d, h=h, s=s, hs=hs, onS=onS, pA=pA, A=A, press=press, release=release, jstart=jstart, hold=hold,
                ep=ep, st=st, x=x, a=a, rnd=rnd)


def approaches(E):
    """One record per episode that reaches x >= 600: decisions from the last surface contact before x 641
    (launch into the gap) to pass (x >= 770) or end."""
    ep, x = E["ep"], E["x"]
    out = []
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        k600 = np.flatnonzero(x[m] >= 600)
        if len(k600) == 0:
            continue
        kpass = np.flatnonzero(x[m] >= 770)
        kend = kpass[0] if len(kpass) else len(m) - 1
        out.append(dict(ep=int(e), rows=m, k600=int(k600[0]), kend=int(kend), passed=bool(len(kpass)),
                        maxx=int(x[m].max())))
    return out


def gap_story(E, ap):
    """Return list of (row, label) of key events in the gap phase (x 600..770)."""
    m = ap["rows"]
    x, h, s, onS = E["x"], E["h"], E["s"], E["onS"]
    lab = []
    for k in range(max(ap["k600"] - 12, 0), ap["kend"] + 1):
        i = m[k]
        if k > 0:
            j = m[k - 1]
            if onS[i] and not onS[j] and np.isfinite(h[j]):
                lab.append((i, "LAND" + ("(Aheld)" if E["pA"][i] else "(Afree)")))
        if E["jstart"][i]:
            lab.append((i, f"JUMP(hold{E['hold'][i]})"))
        elif E["press"][i]:
            lab.append((i, "press-air" if not onS[i] else "press-nojump"))
        if E["release"][i]:
            lab.append((i, "release" + ("-air" if not onS[i] else "-ground")))
    return lab


def main():
    c = int(sys.argv[1])
    E = compute(c)
    np.savez(ME / f"events{c:03d}.npz", s=E["s"], onS=E["onS"], press=E["press"], release=E["release"],
             jstart=E["jstart"], hold=E["hold"], pA=E["pA"])
    if "--quiet" in sys.argv:
        return
    for ap in approaches(E):
        lab = gap_story(E, ap)
        res = "PASS" if ap["passed"] else f"END x{ap['maxx']}"
        txt = "  ".join(f"{E['st'][i]}@{E['x'][i]}:{l}" for i, l in lab if E["x"][i] >= 560)
        print(f"ep {ap['ep']:2d} {res:9s} {txt}")


if __name__ == "__main__":
    main()
