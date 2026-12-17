"""Extra per-unit evidence: motion test, occlusion summary, stuck-loop activation vs Mario screen column,
activation vs A-held streak, x-bin table. Writes extra.json, extra.txt, xbins.tsv. Run from the packet folder."""
import json

import numpy as np

from alib import HERE, NAMES, UNITS, load_all

d = load_all()
t, h, ep, x, qmax, scr, stuck, low, high = d["t"], d["h"], d["ep"], d["x"], d["qmax"], d["scr_col"], d["stuck"], d["low"], d["high"]
ast = d["a_streak"]
picks = json.loads((HERE / "picks.json").read_text())
pr = np.load(HERE / "probe.npz")
prow = list(pr["rows"])
out, L = {}, []
P = L.append
for ui, u in enumerate(UNITS):
    o = {}
    pk = picks[str(u)]
    top = pk["top"]
    k = [prow.index(r) for r in top]
    base = pr["base"][k, ui]
    st = pr["static"][k, ui]
    rv = pr["rev"][k, ui]
    o["static_ratio_med"] = float(np.median(st / base))
    o["rev_ratio_med"] = float(np.median(rv / base))
    o["static_ratio_all"] = [round(float(v), 2) for v in st / base]
    # occlusion: best patch per top row, fraction of pre-activation removed, location vs estimated Mario column
    best = []
    for j, r in zip(k, top):
        dr = pr["base"][j, ui] - pr["occl"][j, :, ui]
        kk = int(np.argmax(dr))
        gy, gx = divmod(kk, 12)
        best.append((gy * 7 + 3, gx * 7 + 3, float(dr[kk] / pr["base"][j, ui]), float(gx * 7 + 3 - scr[r])))
    best = np.array(best)
    o["occ_best_row_med"], o["occ_best_col_med"] = float(np.median(best[:, 0])), float(np.median(best[:, 1]))
    o["occ_best_frac_med"] = float(np.median(best[:, 2]))
    o["occ_best_dcol_mario_med"] = float(np.median(best[:, 3]))
    o["occ_best"] = best.round(2).tolist()
    # mean occlusion drop map (fraction of base pre-activation), 12x12, over the top rows
    m = np.zeros(144)
    for j in k:
        m += (pr["base"][j, ui] - pr["occl"][j, :, ui]) / pr["base"][j, ui]
    m /= len(k)
    o["occ_map"] = m.reshape(12, 12).round(3).tolist()
    # band summary of the mean occlusion map: top (HUD/sky rows 0-20), middle (21-55), bottom (56-83)
    mm = m.reshape(12, 12)
    o["occ_band"] = [float(mm[0:3].clip(0).sum()), float(mm[3:8].clip(0).sum()), float(mm[8:12].clip(0).sum())]
    # stuck rows: activation vs Mario screen column
    hu = h[:, u]
    sc = []
    for lo_, hi_ in [(0, 6), (6, 14), (14, 24), (24, 32), (32, 50)]:
        s = stuck & (scr >= lo_) & (scr < hi_)
        sc.append((lo_, hi_, int(s.sum()), float(hu[s].mean()) if s.any() else None, float((hu[s] > 0).mean()) if s.any() else None))
    o["stuck_by_scr"] = sc
    # non-stuck rows by screen column
    ns = []
    for lo_, hi_ in [(0, 10), (10, 20), (20, 30), (30, 36), (36, 42), (42, 84)]:
        s = ~stuck & (scr >= lo_) & (scr < hi_)
        ns.append((lo_, hi_, int(s.sum()), float(hu[s].mean()) if s.any() else None))
    o["nonstuck_by_scr"] = ns
    # A-held streak before the decision (HIGH and LOW separately)
    ab = []
    for name, s0 in (("high", high), ("low", low)):
        for lo_, hi_ in [(0, 0), (1, 3), (4, 8), (9, 10 ** 6)]:
            s = s0 & (ast >= lo_) & (ast <= hi_)
            ab.append((name, lo_, hi_, int(s.sum()), float(hu[s].mean()) if s.any() else None, float((hu[s] > 0).mean()) if s.any() else None))
    o["by_astreak"] = ab
    out[u] = o
    P(f"=== {u}: static/real med {o['static_ratio_med']:.2f} (all {o['static_ratio_all']}) reversed/real med {o['rev_ratio_med']:.2f}")
    P(f"  occl best patch: med row {o['occ_best_row_med']:.0f} col {o['occ_best_col_med']:.0f} removes med {o['occ_best_frac_med']:.2f} of pre-act; "
      f"col - Mario col med {o['occ_best_dcol_mario_med']:+.0f}; bands(top,mid,bottom) {np.round(o['occ_band'], 2).tolist()}")
    P("  best patches (row,col,frac,dcol): " + " ".join(f"({int(a)},{int(b)},{c:.2f},{dd:+.0f})" for a, b, c, dd in best))
    P("  stuck rows by Mario scr col: " + " ".join(f"[{a},{b}) n{n} m{'-' if v is None else format(v, '.2f')} f{'-' if f is None else format(f, '.2f')}" for a, b, n, v, f in sc))
    P("  non-stuck by scr col: " + " ".join(f"[{a},{b}) n{n} m{'-' if v is None else format(v, '.2f')}" for a, b, n, v in ns))
    P("  by A-streak: " + " ".join(f"{nm}[{a}-{b if b < 10**6 else 'inf'}] n{n} m{'-' if v is None else format(v, '.2f')} f{'-' if f is None else format(f, '.2f')}" for nm, a, b, n, v, f in ab))
(HERE / "extra.json").write_text(json.dumps(out, indent=1))
(HERE / "extra.txt").write_text("\n".join(L))
# x-bin table (mean activation per 50-x bin over all rows; plus stuck-row share)
stats = json.loads((HERE / "stats.json").read_text())
bins = [b["bin"] for b in stats[str(UNITS[0])]["xbins"]]
with open(HERE / "xbins.tsv", "w") as f:
    f.write("unit\tkind\t" + "\t".join(str(b) for b in bins) + "\n")
    f.write("n_rows\tall\t" + "\t".join(str(b["n"]) for b in stats[str(UNITS[0])]["xbins"]) + "\n")
    f.write("n_stuck\tall\t" + "\t".join(str(b["n_stuck"]) for b in stats[str(UNITS[0])]["xbins"]) + "\n")
    for u in UNITS:
        xb = stats[str(u)]["xbins"]
        f.write(f"{u}\tmean_all\t" + "\t".join(f"{b['mean']:.2f}" for b in xb) + "\n")
        f.write(f"{u}\tmean_nonTO\t" + "\t".join("" if b["mean_nonTO"] is None else f"{b['mean_nonTO']:.2f}" for b in xb) + "\n")
        f.write(f"{u}\tmean_stuck\t" + "\t".join("" if b["mean_stuck"] is None else f"{b['mean_stuck']:.2f}" for b in xb) + "\n")
print("\n".join(L))
