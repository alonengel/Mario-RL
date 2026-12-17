"""Step 3c: within-jump paired comparison (controls for place and context).
Jump = UP run of >= 2 rebuilt rows followed (directly) by a DOWN run of >= 2 rows.
Compare per unit: mean over the last 2 UP rows vs mean over the first 2 DOWN rows (similar height around the apex,
opposite vertical velocity), and last 2 UP vs the LAND row (last DOWN row before GROUND) when the DOWN run ends in GROUND.
Reports, per unit: number of jumps where the unit is active, fraction with DOWN > UP, median difference.
Also: the same paired comparison for GROUND (2 rows before take-off) vs first 2 UP rows. Writes units_paired.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import ROOT, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
alive = np.load(ROOT / "work" / "alive_units.npy")
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
h = t["hidden"].astype(np.float32)
qmax = t["q"].max(1)
ep = t["episode"]
n = len(ph)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


def runs(code):
    out = []
    k = 0
    while k < n:
        if ph[k] == code and valid[k]:
            j = k
            while j + 1 < n and ph[j + 1] == code and ep[j + 1] == ep[k] and valid[j + 1]:
                j += 1
            out.append((k, j))
            k = j + 1
        else:
            k += 1
    return out


ups = runs(1)
downs = {a: b for a, b in runs(2)}
jumps = []
for a, b in ups:
    if b - a + 1 >= 2 and (b + 1) in downs:
        d0, d1 = b + 1, downs[b + 1]
        if d1 - d0 + 1 >= 2:
            jumps.append((a, b, d0, d1))
P(f"jumps (UP run >=2 followed by DOWN run >=2): {len(jumps)}")
for rname, sel in (("ALL", lambda j: True), ("HIGH (Qmax>20 at apex)", lambda j: qmax[j[1]] > 20),
                   ("LOW (Qmax<=20 at apex)", lambda j: qmax[j[1]] <= 20)):
    J = [j for j in jumps if sel(j)]
    P(f"\n=== {rname}: {len(J)} jumps")
    upm = np.array([h[b - 1:b + 1].mean(0) for a, b, d0, d1 in J])
    dnm = np.array([h[d0:d0 + 2].mean(0) for a, b, d0, d1 in J])
    res = []
    for u in alive:
        act = (upm[:, u] > 0) | (dnm[:, u] > 0)
        if act.sum() < 10:
            continue
        d = dnm[act, u] - upm[act, u]
        res.append((u, int(act.sum()), float(np.mean(d > 0)), float(np.median(d)), float(np.mean(upm[act, u])),
                    float(np.mean(dnm[act, u]))))
    P(" last-2-UP vs first-2-DOWN: unit n_active frac(DOWN>UP) median(DOWN-UP) meanUP meanDOWN")
    for r in sorted(res, key=lambda r: -r[2])[:10]:
        P("  %4d %4d  %.2f  %+6.2f  %6.2f %6.2f" % r)
    P("  ... most UP-preferring:")
    for r in sorted(res, key=lambda r: r[2])[:6]:
        P("  %4d %4d  %.2f  %+6.2f  %6.2f %6.2f" % r)
    # land row vs last-2-UP
    JL = [j for j in J if land[j[3]]]
    if JL:
        upm2 = np.array([h[b - 1:b + 1].mean(0) for a, b, d0, d1 in JL])
        lm = np.array([h[d1] for a, b, d0, d1 in JL])
        res2 = []
        for u in alive:
            act = (upm2[:, u] > 0) | (lm[:, u] > 0)
            if act.sum() < 10:
                continue
            d = lm[act, u] - upm2[act, u]
            res2.append((u, int(act.sum()), float(np.mean(d > 0)), float(np.median(d))))
        P(f" LAND row vs last-2-UP ({len(JL)} jumps ending on GROUND): top DOWN-side units")
        for r in sorted(res2, key=lambda r: -r[2])[:6]:
            P("  %4d %4d  %.2f  %+6.2f" % r)
(OUT / "units_paired.txt").write_text("\n".join(lines), encoding="utf-8")
