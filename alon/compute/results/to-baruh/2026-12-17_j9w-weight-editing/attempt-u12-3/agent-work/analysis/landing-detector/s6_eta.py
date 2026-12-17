"""Event-triggered averages (statistics only) of selected conv features around SC ground landings and take-offs.
Landing-aligned: offset 0 = LAND row, +1 = FG row. Take-off aligned: offset 0 = first UP row (UP k=1).
Only events whose rows are all inside the same episode and at the scroll column (SC) are used. Also lists where the
SC-GND G3+ rows are (x, regime)."""
import numpy as np
from ld_common import load, categories, positions, levels, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
F = d["F"]
ep = d["ep"]
n = len(ep)
sc = P["SC"]
feats = ["c24(4,2)", "c24(5,2)", "c6(4,2)", "c6(4,3)", "c56(3,4)", "c56(4,3)", "c48(4,2)", "c51(4,1)", "c25(2,3)",
         "c46(2,3)", "c63(4,2)", "c4(5,2)", "c2(3,3)", "c38(4,4)", "c53(4,4)", "c54(5,4)"]


def fidx(s):
    c = int(s[1:s.index("(")])
    r, k = map(int, s[s.index("(") + 1:-1].split(","))
    return c * 49 + r * 7 + k


J = [fidx(s) for s in feats]
OFF = np.arange(-6, 7)
lines = []


def out(s=""):
    lines.append(s)
    print(s)


def eta(anchor_mask, name):
    anchors = np.flatnonzero(anchor_mask)
    good = []
    for a in anchors:
        lo, hi = a + OFF[0], a + OFF[-1]
        if lo < 0 or hi >= n or ep[lo] != ep[a] or ep[hi] != ep[a]:
            continue
        if not sc[lo:hi + 1].all():
            continue
        good.append(a)
    good = np.array(good)
    out(f"\n{name}: {len(good)} events (all 13 rows inside the episode and at the scroll column)")
    phs = np.stack([d["ph"][good + o] for o in OFF], 1)
    out("  phase mix per offset (G/U/D): " + " ".join(
        f"{o:+d}:{(phs[:, k] == 0).mean():.2f}/{(phs[:, k] == 1).mean():.2f}/{(phs[:, k] == 2).mean():.2f}"
        for k, o in enumerate(OFF)))
    ft = np.stack([d["feet"][good + o] for o in OFF], 1)
    out("  median feet per offset: " + " ".join(f"{o:+d}:{np.median(ft[:, k]):.0f}" for k, o in enumerate(OFF)))
    out("  feature       " + " ".join(f"{o:+5d}" for o in OFF))
    for s, j in zip(feats, J):
        v = np.stack([F[good + o, j].astype(np.float32) for o in OFF], 1)
        out(f"  {s:12s}  " + " ".join(f"{x:5.2f}" for x in v.mean(0)))
    return good


g1 = eta(C["LAND"] & L["GND"], "LANDING-aligned (LAND at 0), ground level")
g2 = eta(C["UP1-4"] & (d["uk"] == 1) & L["GND"], "TAKE-OFF-aligned (UP k=1 at 0), ground level")
s = np.flatnonzero(C["G3+"] & sc & L["GND"])
out(f"\nSC-GND G3+ rows: {len(s)}; regime LOW/MID/HIGH = {np.bincount(d['reg'][s], minlength=3).tolist()}")
h, e = np.histogram(d["x"][s], bins=np.arange(0, 2000, 50))
out("  x histogram (50 px bins): " + " ".join(f"{int(e[i])}:{h[i]}" for i in range(len(h)) if h[i]))
out("  episodes: " + str(np.unique(ep[s], return_counts=True)))
(HERE / "s6_eta.txt").write_text("\n".join(lines), encoding="utf-8")
