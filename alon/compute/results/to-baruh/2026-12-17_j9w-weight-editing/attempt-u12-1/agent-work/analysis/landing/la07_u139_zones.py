"""Unit 139 (and other units given on the command line) decomposed into grid-cell blocks, per situation set and zone.

For each unit: total pre-activation and block sums of the cell contributions:
  MARIO  = rows 5-6 x cols 1-4 (Mario's cells when he stands on the ground at picture col ~36-43)
  M23    = rows 5-6 x cols 2-3 (the two central Mario cells)
  TOP    = rows 0-4 (all cols)  (scene above Mario: ?-blocks, bricks, pipes tops, HUD at row 0-1)
  REST   = everything else
Sets: ground-level LAND_AH, LAND_AR, PRE, POST1, POST2, K1, K2, K3, RUN (not stuck); per zone medians, and pooled
quantiles. Also the paired per-event differences LAND - POST1 and LAND - PRE of the MARIO block (same scene).
Usage: python work/analysis/landing/la07_u139_zones.py [U ...]   (default 139)"""
import sys

import numpy as np

from lalib import HERE, CALLS, feats, load_weights, NETS, ZNAMES

units = [int(a) for a in sys.argv[1:]] or [139]
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
w = load_weights(NETS["try3"])
offs = np.cumsum([0] + [len(np.load(HERE / f"cache_{c:03d}.npz")["rows"]) for c in CALLS])
st, gl = S["set"], S["level"] == 0
nonstuck = ~S["stuck"].astype(bool)
sel = np.flatnonzero(np.isin(st, [sid[k] for k in ("LAND", "PRE", "POST1", "POST2", "K1", "K2", "K3", "RUN")]) & gl & nonstuck)
F = np.zeros((len(sel), 3136), np.float32)
for ci, c in enumerate(CALLS):
    fc = feats(c)
    m = (sel >= offs[ci]) & (sel < offs[ci + 1])
    F[m] = fc[sel[m] - offs[ci]]
F = F.reshape(-1, 64, 7, 7).astype(np.float64)
BL = {"MARIO": (slice(5, 7), slice(1, 5)), "M23": (slice(5, 7), slice(2, 4)), "TOP": (slice(0, 5), slice(0, 7))}
out = []
for u in units:
    Wu = w["7.weight"][u].astype(np.float64).reshape(64, 7, 7)
    C = np.einsum("ncij,cij->nij", F, Wu)
    tot = C.sum((1, 2)) + float(w["7.bias"][u])
    blk = {k: C[:, r, c].sum((1, 2)) for k, (r, c) in BL.items()}
    blk["REST"] = tot - float(w["7.bias"][u]) - blk["MARIO"] - (blk["TOP"])
    blk["TOTAL"] = tot
    out.append(f"\n================ unit {u} (bias {float(w['7.bias'][u]):.3f}) ================")
    groups = [("LAND_AH", (st[sel] == sid["LAND"]) & (S["ahp"][sel] == 1)), ("LAND_AR", (st[sel] == sid["LAND"]) & (S["ahp"][sel] == 0))]
    groups += [(k, st[sel] == sid[k]) for k in ("PRE", "POST1", "POST2", "K1", "K2", "K3", "RUN")]
    for bname in ("TOTAL", "MARIO", "M23", "TOP", "REST"):
        v = blk[bname]
        out.append(f"-- {bname}: pooled q10 / median / q90 / max per set")
        for gname, gm in groups:
            x = v[gm]
            out.append(f"   {gname:8s} n {gm.sum():5d}  {np.quantile(x, .1):7.2f} {np.median(x):7.2f} {np.quantile(x, .9):7.2f} {x.max():7.2f}")
    out.append("-- MARIO block median per zone (LAND_AH | LAND_AR | PRE | POST1 | K1 | K2 | RUN)   and TOTAL median")
    z = S["zone"][sel]
    for zi, zn in enumerate(ZNAMES):
        zm = z == zi
        if not (zm & (st[sel] == sid["LAND"])).any():
            continue
        parts, parts2 = [], []
        for gname, gm in groups:
            if gname in ("POST2", "K3"):
                continue
            mm = gm & zm
            parts.append(f"{np.median(blk['MARIO'][mm]):6.1f}({mm.sum():3d})" if mm.any() else "   -       ")
            parts2.append(f"{np.median(blk['TOTAL'][mm]):6.1f}" if mm.any() else "   -  ")
        out.append(f"   {zn:8s} " + " ".join(parts) + "  | " + " ".join(parts2))
    # paired differences within events: LAND vs POST1 / PRE (same call, same episode, consecutive steps)
    key = {(int(S["call"][g]), int(S["ep"][g]), int(S["step"][g])): j for j, g in enumerate(sel)}
    dLP, dLR = [], []
    for j, g in enumerate(sel):
        if st[g] != sid["LAND"]:
            continue
        c, e, s = int(S["call"][g]), int(S["ep"][g]), int(S["step"][g])
        if (c, e, s + 1) in key and st[sel[key[(c, e, s + 1)]]] == sid["POST1"]:
            dLP.append(blk["MARIO"][j] - blk["MARIO"][key[(c, e, s + 1)]])
        if (c, e, s - 1) in key and st[sel[key[(c, e, s - 1)]]] == sid["PRE"]:
            dLR.append(blk["MARIO"][j] - blk["MARIO"][key[(c, e, s - 1)]])
    dLP, dLR = np.array(dLP), np.array(dLR)
    out.append(f"-- paired MARIO-block differences within an event: LAND - POST1 (n {len(dLP)}): q10 {np.quantile(dLP, .1):.2f} "
               f"median {np.median(dLP):.2f} q90 {np.quantile(dLP, .9):.2f}; share > 0: {(dLP > 0).mean():.2f}")
    out.append(f"   LAND - PRE (n {len(dLR)}): q10 {np.quantile(dLR, .1):.2f} median {np.median(dLR):.2f} q90 {np.quantile(dLR, .9):.2f}; "
               f"share > 0: {(dLR > 0).mean():.2f}")
txt = "\n".join(out)
print(txt)
(HERE / f"out_la07_units_{'_'.join(str(u) for u in units)}.txt").write_text(txt, encoding="utf-8")
