"""Unit atlas B: statistics, spatial maps and montages for a list of Linear-7 hidden units (baseline trace, call 000).

Run from the packet folder:  python work/analysis/unit-atlas-B/analyze.py
Only reads recorded data (trace + cached conv features) and base.npz. No game play, no fitting.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from common import NAMES, ROOT, cached_features, load_trace, load_weights, stack_index  # noqa: E402
from font import draw_text  # noqa: E402
from png import save_png, upscale  # noqa: E402

UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
rows_f, feat = cached_features(0)
F = feat.astype(np.float32)
H = t["hidden"].astype(np.float32)
ep, x, q, act, rnd, pics = t["episode"], t["x_before"].astype(int), t["q"], t["action"], t["random"], t["picture"]
qmax = q.max(1)
N = len(ep)
low, high = qmax <= 5, qmax > 50
mid = ~low & ~high
sidx, valid, pos = stack_index(t)
fidx = np.full(N, -1)
fidx[rows_f] = np.arange(len(rows_f))

# stuck-loop rows: time-limit episodes after they first got within 10 of their final max x
stuck = np.zeros(N, bool)
for r in res["episodes"]:
    if r["end"] == "time_limit":
        rr = np.flatnonzero(ep == r["episode"])
        f0 = np.flatnonzero(x[rr] >= r["max_x"] - 10)[0]
        stuck[rr[f0:]] = True

# visible speed over the 4-frame stack (x units per decision)
v3 = np.full(N, np.nan)
ok = pos >= 3
v3[ok] = (x[ok] - x[np.flatnonzero(ok) - 3]) / 3.0

alive = np.flatnonzero((H > 0).any(0))
Hc = H[:, alive]
C = np.corrcoef(Hc.T)
xb = x // 50
nbins = xb.max() + 1

# Q margin context (top1 - top2) per regime
qs = np.sort(q, 1)
margin = qs[:, -1] - qs[:, -2]


def cellmap(v):
    """3136 vector -> (7,7) per-cell sums over channels."""
    return v.reshape(64, 7, 7).sum(0)


def pick(cands, k, maxper=3, dx=40, dpos=150):
    sel = []
    for i in cands:
        if sum(1 for j in sel if ep[j] == ep[i]) >= maxper:
            continue
        if any(ep[j] == ep[i] and abs(x[j] - x[i]) < dx and abs(pos[j] - pos[i]) < dpos for j in sel):
            continue
        sel.append(i)
        if len(sel) >= k:
            return sel
    for i in cands:  # relax: only avoid near-duplicate decisions
        if i in sel:
            continue
        if any(ep[j] == ep[i] and abs(pos[j] - pos[i]) < 15 for j in sel):
            continue
        sel.append(i)
        if len(sel) >= k:
            break
    return sel


def box(rgb, cr, cc, color, k=2, inset=0):
    y0, x0 = k * (8 * cr + 14) + inset, k * (8 * cc + 14) + inset
    s = 8 * k - 2 * inset
    rgb[y0, x0:x0 + s] = color
    rgb[y0 + s - 1, x0:x0 + s] = color
    rgb[y0:y0 + s, x0] = color
    rgb[y0:y0 + s, x0 + s - 1] = color


def header(text1, text2, color):
    hdr = np.zeros((26, 168, 3), np.uint8)
    hdr[:] = color
    draw_text(hdr, text1, 1, 2)
    draw_text(hdr, text2, 13, 2)
    return hdr


def row_tile(r, u, color):
    Wr = W7[u].reshape(64, 7, 7)
    cm = (Wr * F[fidx[r]].reshape(64, 7, 7)).sum(0)
    order = np.argsort(-cm.ravel())
    pos_cells = [divmod(int(i), 7) for i in order[:3] if cm.ravel()[i] > 0]
    neg_cells = [divmod(int(i), 7) for i in order[::-1][:2] if cm.ravel()[i] < 0]
    g = upscale(pics[r], 2)
    rgb = np.stack([g] * 3, -1).copy()
    for (cr, cc) in neg_cells:
        box(rgb, cr, cc, (0, 200, 255), inset=1)
    for rank, (cr, cc) in enumerate(pos_cells):
        box(rgb, cr, cc, [(255, 0, 0), (255, 150, 0), (255, 255, 0)][rank])
    a = NAMES[act[r]].upper() + ("*" if rnd[r] else "")
    hdr = header(f"E{ep[r]} P{pos[r]} X{x[r]}", f"H{H[r, u]:.1f} Q{qmax[r]:.0f} {a}", color)
    return np.concatenate([hdr, rgb], 0), cm, pos_cells, neg_cells


def grid7(m7):
    out = np.zeros((84, 84))
    for r in range(7):
        for c in range(7):
            out[8 * r + 14:8 * r + 22, 8 * c + 14:8 * c + 22] = m7[r, c]
    return out


def overlay(gray84, m84, scale):
    base = np.stack([gray84 * 0.55] * 3, -1)
    p = np.clip(m84 / scale, 0, 1)
    n = np.clip(-m84 / scale, 0, 1)
    base[..., 0] += 230 * p
    base[..., 2] += 230 * n
    base[..., 1] -= 50 * (p + n)
    return upscale(np.clip(base, 0, 255).astype(np.uint8), 2)


def diverging(d, scale):
    p = np.clip(d / scale, 0, 1)
    n = np.clip(-d / scale, 0, 1)
    rgb = np.zeros(d.shape + (3,))
    rgb[..., 0] = 255 * p
    rgb[..., 1] = 60 * (p + n)
    rgb[..., 2] = 255 * n
    return upscale(np.clip(rgb, 0, 255).astype(np.uint8), 2)


def mosaic(tiles, cols=6, pad=3, fill=(90, 90, 90)):
    h, wd = tiles[0].shape[:2]
    nr = (len(tiles) + cols - 1) // cols
    out = np.zeros((nr * (h + pad) + pad, cols * (wd + pad) + pad, 3), np.uint8)
    out[:] = fill
    for i, tl in enumerate(tiles):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (wd + pad):pad + c * (wd + pad) + wd] = tl
    return out


def fmt7(m, prec=1):
    return "\n".join("      " + " ".join(f"{v:6.{prec}f}" for v in row) for row in m)


stats = {}
txt = []
xtxt = []
legend = []
glob_margin = {k: float(np.median(margin[m])) for k, m in [("all", np.ones(N, bool)), ("low", low), ("high", high)]}
txt.append(f"median Q margin top1-top2: {glob_margin}")
txt.append(f"rows: all {N}  low {low.sum()}  mid {mid.sum()}  high {high.sum()}  stuck {stuck.sum()}  valid {valid.sum()}")
pol = ~rnd
base_act = np.bincount(act[pol], minlength=12) / pol.sum()

for u in UNITS:
    h = H[:, u]
    a = h > 0
    tot = h.sum()
    s = dict(unit=u)
    s["rate_all"] = float(a.mean())
    s["rate_low"] = float(a[low].mean())
    s["rate_mid"] = float(a[mid].mean())
    s["rate_high"] = float(a[high].mean())
    s["rate_stuck"] = float(a[stuck].mean())
    s["rate_nonstuck"] = float(a[~stuck].mean())
    s["n_active"] = int(a.sum())
    s["mean_act"] = float(h[a].mean())
    s["median_act"] = float(np.median(h[a]))
    s["max_act"] = float(h.max())
    s["mean_act_low"] = float(h[a & low].mean()) if (a & low).any() else 0.0
    s["mean_act_high"] = float(h[a & high].mean()) if (a & high).any() else 0.0
    s["mass_low"] = float(h[low].sum() / tot)
    s["mass_high"] = float(h[high].sum() / tot)
    s["mass_stuck"] = float(h[stuck].sum() / tot)
    s["n_eps_active"] = int(len(np.unique(ep[a])))
    s["eps_active"] = {int(e): int((a & (ep == e)).sum()) for e in np.unique(ep[a])}
    s["mean_qmax_active"] = float(qmax[a].mean())
    s["corr_qmax"] = float(np.corrcoef(h, qmax)[0, 1])
    okv = ~np.isnan(v3)
    s["v3_active"] = float(np.nanmean(v3[a & okv]))
    s["v3_inactive"] = float(np.nanmean(v3[~a & okv]))
    s["corr_v3_nonstuck"] = float(np.corrcoef(h[okv & ~stuck], v3[okv & ~stuck])[0, 1])
    # co-active partners
    k = int(np.flatnonzero(alive == u)[0])
    order = np.argsort(-C[k])
    s["partners"] = [(int(alive[j]), float(C[k, j])) for j in order if alive[j] != u][:4]
    s["anti"] = [(int(alive[j]), float(C[k, j])) for j in np.argsort(C[k])][:2]
    # actions when active (policy rows)
    aa = a & pol
    hist = np.bincount(act[aa], minlength=12) / max(aa.sum(), 1)
    s["actions_when_active"] = [(NAMES[i], float(hist[i]), float(base_act[i])) for i in np.argsort(-hist)[:3]]
    # x bins
    bins = []
    for b in range(nbins):
        m = xb == b
        if m.sum() == 0:
            continue
        ns = (m & ~stuck)
        bins.append(dict(x0=int(b * 50), n=int(m.sum()), n_stuck=int((m & stuck).sum()), mean=float(h[m].mean()),
                         rate=float(a[m].mean()),
                         mean_nonstuck=float(h[ns].mean()) if ns.any() else float("nan"), n_nonstuck=int(ns.sum())))
    s["xbins"] = bins
    # spatial analysis
    fa_mask = (a & valid)
    fi_mask = (~a & valid)
    fa = F[fidx[fa_mask]].mean(0)
    fi = F[fidx[fi_mask]].mean(0) if fi_mask.any() else np.zeros(3136, np.float32)
    fall = F.mean(0)
    wv = W7[u]
    M = cellmap(np.abs(wv) * fa)
    S = cellmap(wv * fa)
    D = cellmap(wv * (fa - fi))
    Mall = cellmap(np.abs(wv) * fall)
    Sall = cellmap(wv * fall)
    s["bias"] = float(b7[u])
    s["pre_active_mean"] = float(S.sum() + b7[u])
    s["pre_inactive_mean"] = float(cellmap(wv * fi).sum() + b7[u])
    s["wnorm"] = float(np.linalg.norm(wv))
    s["w_pos_frac"] = float((wv > 0).mean())
    top_m = np.argsort(-M.ravel())[:4]
    s["top_mass_cells"] = [(int(i // 7), int(i % 7), float(M.ravel()[i]), float(S.ravel()[i])) for i in top_m]
    top_mall = np.argsort(-Mall.ravel())[:4]
    s["top_mass_cells_allrows"] = [(int(i // 7), int(i % 7), float(Mall.ravel()[i]), float(Sall.ravel()[i])) for i in top_mall]
    top_d = np.argsort(-D.ravel())[:4]
    s["top_D_cells"] = [(int(i // 7), int(i % 7), float(D.ravel()[i])) for i in top_d]
    bot_d = np.argsort(D.ravel())[:3]
    s["bot_D_cells"] = [(int(i // 7), int(i % 7), float(D.ravel()[i])) for i in bot_d]
    top_s = np.argsort(-S.ravel())[:3]
    s["top_S_cells"] = [(int(i // 7), int(i % 7), float(S.ravel()[i])) for i in top_s]
    bot_s = np.argsort(S.ravel())[:3]
    s["bot_S_cells"] = [(int(i // 7), int(i % 7), float(S.ravel()[i])) for i in bot_s]
    # row / column marginals of S and D (where vertically / horizontally)
    s["S_rows"] = S.sum(1).tolist()
    s["S_cols"] = S.sum(0).tolist()
    s["D_rows"] = D.sum(1).tolist()
    s["D_cols"] = D.sum(0).tolist()
    # top channels by contribution difference
    dch = (wv * (fa - fi)).reshape(64, 49).sum(1)
    s["top_D_channels"] = [(int(c), float(dch[c])) for c in np.argsort(-dch)[:4]]
    # output effect
    col = W9[:, u] - W9[:, u].mean()
    s["W9_mean"] = float(W9[:, u].mean())
    s["W9_centered"] = col.tolist()
    fav = np.argsort(-col)[:2]
    dis = np.argsort(col)[:2]
    s["favours"] = [(NAMES[i], float(col[i]), float(col[i] * s["mean_act"])) for i in fav]
    s["disfavours"] = [(NAMES[i], float(col[i]), float(col[i] * s["mean_act"])) for i in dis]
    s["value_shift"] = float(W9[:, u].mean() * s["mean_act"])
    s["spread_contrib"] = float((col.max() - col.min()) * s["mean_act"])
    s["RAB_minus_RB"] = float(W9[4, u] - W9[3, u])
    s["RA_minus_R"] = float(W9[2, u] - W9[1, u])
    s["A_minus_noop"] = float(W9[5, u] - W9[0, u])
    s["LAB_minus_RAB"] = float(W9[9, u] - W9[4, u])

    # ---------- montage ----------
    cand_top = [int(i) for i in np.argsort(-h) if a[i] and valid[i]]
    top = pick(cand_top, 12)
    act_vals = h[a & valid]
    p25 = np.percentile(act_vals, 25)
    rng = np.random.default_rng(u)
    cand_weak = np.flatnonzero(a & valid & (h <= p25))
    cand_weak = [int(i) for i in rng.permutation(cand_weak)]
    weak = pick(cand_weak, 6, maxper=2)
    tiles = []
    legend.append(f"\n=== unit {u}: top rows (green header) then weak rows (blue header). "
                  f"Boxes = central 8x8 tile of the 7x7 cell; red/orange/yellow = 1st/2nd/3rd largest positive "
                  f"per-row contribution, cyan = largest negative.  weak = active rows with h <= p25 = {p25:.2f}")
    for kind, sel, color in [("top", top, (0, 85, 0)), ("weak", weak, (0, 0, 120))]:
        for i in sel:
            tl, cm, pc, nc = row_tile(i, u, color)
            tiles.append(tl)
            legend.append(f"{kind:4s} ep {ep[i]:2d} pos {pos[i]:4d} x {x[i]:4d} h {h[i]:6.2f} qmax {qmax[i]:7.2f} "
                          f"act {NAMES[act[i]]}{'*' if rnd[i] else ''}  stuck={int(stuck[i])}  "
                          f"pos-cells {[(r_, c_, round(float(cm[r_, c_]), 2)) for r_, c_ in pc]} "
                          f"neg-cells {[(r_, c_, round(float(cm[r_, c_]), 2)) for r_, c_ in nc]}")
        while len(tiles) % 6:
            tiles.append(np.full((194, 168, 3), 60, np.uint8))
    s["top_rows"] = [dict(ep=int(ep[i]), pos=int(pos[i]), x=int(x[i]), h=float(h[i]), qmax=float(qmax[i]),
                          act=NAMES[act[i]], stuck=bool(stuck[i])) for i in top]
    s["weak_rows"] = [dict(ep=int(ep[i]), pos=int(pos[i]), x=int(x[i]), h=float(h[i]), qmax=float(qmax[i]),
                           act=NAMES[act[i]], stuck=bool(stuck[i])) for i in weak]
    # prototype panels
    am = np.flatnonzero(a)
    mean_on = pics[am].astype(np.float32).mean(0)
    dom = low if s["mass_low"] >= s["mass_high"] else high
    off = np.flatnonzero(~a & dom)
    if len(off) == 0:
        off = np.flatnonzero(~a)
    mean_off = pics[off].astype(np.float32).mean(0) if len(off) else mean_on * 0
    dpic = mean_on - mean_off
    topn = [int(i) for i in np.argsort(-h)[:60] if a[i]]
    mean_topn = pics[topn].astype(np.float32).mean(0)
    mv = [i for i in am if pos[i] >= 3]
    motion = (pics[mv].astype(np.float32) - pics[sidx[mv, 0]].astype(np.float32)).mean(0) if mv else mean_on * 0
    sS = np.abs(S).max() + 1e-6
    sD = np.abs(D).max() + 1e-6
    proto = [
        np.concatenate([header("MEAN ON", f"N{len(am)}", (70, 40, 0)), np.stack([upscale(mean_on.astype(np.uint8), 2)] * 3, -1)], 0),
        np.concatenate([header("MEAN TOP60", "", (70, 40, 0)), np.stack([upscale(mean_topn.astype(np.uint8), 2)] * 3, -1)], 0),
        np.concatenate([header("ON - OFF PIC", "LOW OFF" if dom is low else "HIGH OFF", (70, 40, 0)), diverging(dpic, max(np.abs(dpic).max(), 1))], 0),
        np.concatenate([header("S MAP ON", f"MAX {sS:.2f}", (70, 40, 0)), overlay(mean_on, grid7(S), sS)], 0),
        np.concatenate([header("D MAP ON-OFF", f"MAX {sD:.2f}", (70, 40, 0)), overlay(mean_on, grid7(D), sD)], 0),
        np.concatenate([header("MOTION P0-P3", "", (70, 40, 0)), diverging(motion, max(np.abs(motion).max(), 1))], 0),
    ]
    tiles.extend(proto)
    save_png(IMG / f"u{u}.png", mosaic(tiles))
    stats[u] = s

    # ---------- text ----------
    txt.append(f"\n================ unit {u} ================")
    txt.append(f"rate all {s['rate_all']:.3f}  low {s['rate_low']:.3f}  mid {s['rate_mid']:.3f}  high {s['rate_high']:.3f}  "
               f"stuck {s['rate_stuck']:.3f} nonstuck {s['rate_nonstuck']:.3f}  n_active {s['n_active']}  eps {s['n_eps_active']}")
    txt.append(f"act when active: mean {s['mean_act']:.2f} median {s['median_act']:.2f} max {s['max_act']:.2f}  "
               f"(low {s['mean_act_low']:.2f}, high {s['mean_act_high']:.2f})")
    txt.append(f"activation mass: low {s['mass_low']:.2f} high {s['mass_high']:.2f} stuck {s['mass_stuck']:.2f}; "
               f"mean qmax when active {s['mean_qmax_active']:.1f}; corr(h,qmax) {s['corr_qmax']:.2f}")
    txt.append(f"speed v3 active {s['v3_active']:.2f} inactive {s['v3_inactive']:.2f}; corr(h,v3 | nonstuck) {s['corr_v3_nonstuck']:.2f}")
    txt.append(f"partners {[(p_, round(c_, 2)) for p_, c_ in s['partners']]}  anti {[(p_, round(c_, 2)) for p_, c_ in s['anti']]}")
    txt.append(f"actions when active: {[(n_, round(f_, 2), round(b_, 2)) for n_, f_, b_ in s['actions_when_active']]}")
    txt.append(f"episodes active (rows): {s['eps_active']}")
    txt.append(f"bias {s['bias']:.3f} pre(active) {s['pre_active_mean']:.2f} pre(inactive) {s['pre_inactive_mean']:.2f} "
               f"|w| {s['wnorm']:.3f}")
    txt.append(f"top mass cells (r,c,mass,signed S) {[(r_, c_, round(m_, 2), round(sg, 2)) for r_, c_, m_, sg in s['top_mass_cells']]}")
    txt.append(f"top mass cells all rows {[(r_, c_, round(m_, 2), round(sg, 2)) for r_, c_, m_, sg in s['top_mass_cells_allrows']]}")
    txt.append(f"top D cells {[(r_, c_, round(d_, 2)) for r_, c_, d_ in s['top_D_cells']]}  "
               f"bottom D cells {[(r_, c_, round(d_, 2)) for r_, c_, d_ in s['bot_D_cells']]}")
    txt.append(f"top S cells {[(r_, c_, round(d_, 2)) for r_, c_, d_ in s['top_S_cells']]}  "
               f"bottom S cells {[(r_, c_, round(d_, 2)) for r_, c_, d_ in s['bot_S_cells']]}")
    txt.append(f"top D channels {[(c_, round(d_, 2)) for c_, d_ in s['top_D_channels']]}")
    txt.append("S map (mean contribution per cell when active):\n" + fmt7(S, 2))
    txt.append("D map (contribution active - inactive):\n" + fmt7(D, 2))
    txt.append("centered W9: " + " ".join(f"{NAMES[i]}={col[i]:+.3f}" for i in range(12)) + f"  | mean {s['W9_mean']:+.3f}")
    txt.append(f"favours {[(n_, round(c_, 3), round(v_, 2)) for n_, c_, v_ in s['favours']]}  "
               f"disfavours {[(n_, round(c_, 3), round(v_, 2)) for n_, c_, v_ in s['disfavours']]}  "
               f"value shift {s['value_shift']:+.2f}  spread contrib {s['spread_contrib']:.2f}")
    txt.append(f"RAB-RB {s['RAB_minus_RB']:+.3f}  RA-R {s['RA_minus_R']:+.3f}  A-noop {s['A_minus_noop']:+.3f}  LAB-RAB {s['LAB_minus_RAB']:+.3f}")
    xtxt.append(f"\nunit {u}: x0 n n_stuck | mean(all) rate(all) | mean(nonstuck)")
    for b in bins:
        if b["n"] >= 5:
            xtxt.append(f"  {b['x0']:5d} {b['n']:5d} {b['n_stuck']:5d} | {b['mean']:7.2f} {b['rate']:5.2f} | {b['mean_nonstuck']:7.2f}")

(HERE / "stats.txt").write_text("\n".join(txt))
(HERE / "xbins.txt").write_text("\n".join(xtxt))
(HERE / "montage_legend.txt").write_text("\n".join(legend))
(HERE / "stats.json").write_text(json.dumps({str(k): v for k, v in stats.items()}, indent=1))
print("done")
