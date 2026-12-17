"""Unit atlas B, part 2: context profiles (jump age, pipe distance, speed), within-active modulation maps,
zoomed montages and 'regime-off' montages. Recorded data only (trace + cached conv features + base.npz).

python work/analysis/unit-atlas-B/analyze2.py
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

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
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
stuck = np.zeros(N, bool)
for r in res["episodes"]:
    if r["end"] == "time_limit":
        rr = np.flatnonzero(ep == r["episode"])
        f0 = np.flatnonzero(x[rr] >= r["max_x"] - 10)[0]
        stuck[rr[f0:]] = True
v3 = np.full(N, np.nan)
ok = pos >= 3
v3[ok] = (x[ok] - x[np.flatnonzero(ok) - 3]) / 3.0

# --- jump age: decisions since the last A onset (A pressed in decision j, not in j-1), counting actions up to i-1
hasA = np.isin(act, [2, 4, 5, 7, 9])
onset = np.zeros(N, bool)
onset[1:] = hasA[1:] & ~hasA[:-1] & (ep[1:] == ep[:-1])
age = np.full(N, 99)
last = -10 ** 6
for i in range(N):
    if pos[i] == 0:
        last = -10 ** 6
    if i - last < 99:
        age[i] = i - last
    if onset[i]:
        last = i  # affects rows i+1 ...
aheld_prev = np.zeros(N, bool)
aheld_prev[1:] = hasA[:-1] & (ep[1:] == ep[:-1])
AGE_BINS = [(1, 2), (3, 5), (6, 9), (10, 15), (16, 99)]

# --- distance to the next pipe ahead (blocking x of pipes 1-4 = 434, 594, 722, 898)
BLOCK = np.array([434, 594, 722, 898])
dpipe = np.full(N, 9999)
for b in BLOCK[::-1]:
    m = x <= b + 2
    dpipe[m] = b - x[m]
DP_BINS = [(-5, 4), (5, 24), (25, 59), (60, 119), (120, 299), (300, 9999)]


def prof(h, mask, key, bins):
    out = []
    for lo, hi in bins:
        m = mask & (key >= lo) & (key <= hi)
        out.append((int(m.sum()), float(h[m].mean()) if m.any() else float("nan"), float((h[m] > 0).mean()) if m.any() else float("nan")))
    return out


def cellmap(v):
    return v.reshape(64, 7, 7).sum(0)


def header(text1, text2, color, width):
    hdr = np.zeros((26, width, 3), np.uint8)
    hdr[:] = color
    draw_text(hdr, text1, 1, 2)
    draw_text(hdr, text2, 13, 2)
    return hdr


def mosaic(tiles, cols, pad=3, fill=(90, 90, 90)):
    h, wd = tiles[0].shape[:2]
    nr = (len(tiles) + cols - 1) // cols
    out = np.zeros((nr * (h + pad) + pad, cols * (wd + pad) + pad, 3), np.uint8)
    out[:] = fill
    for i, tl in enumerate(tiles):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (wd + pad):pad + c * (wd + pad) + wd] = tl
    return out


Y0, Y1 = 20, 84  # zoom crop rows (below the HUD); full width
ZK = 3


def zoom_tile(r, u, color):
    """Crop rows Y0..Y1 of the newest picture, 3x, with the per-row top contributing cells outlined."""
    Wr = W7[u].reshape(64, 7, 7)
    cm = (Wr * F[fidx[r]].reshape(64, 7, 7)).sum(0)
    order = np.argsort(-cm.ravel())
    g = upscale(pics[r], ZK)
    rgb = np.stack([g] * 3, -1).copy()
    cols = [(255, 0, 0), (255, 150, 0), (255, 255, 0)]
    neg = [int(i) for i in order[::-1][:1] if cm.ravel()[i] < 0]
    for i in neg:
        cr, cc = divmod(i, 7)
        y0, x0 = ZK * (8 * cr + 14) + 1, ZK * (8 * cc + 14) + 1
        s = 8 * ZK - 2
        rgb[y0, x0:x0 + s] = (0, 200, 255); rgb[y0 + s - 1, x0:x0 + s] = (0, 200, 255)
        rgb[y0:y0 + s, x0] = (0, 200, 255); rgb[y0:y0 + s, x0 + s - 1] = (0, 200, 255)
    for k, i in enumerate([int(i) for i in order[:3] if cm.ravel()[i] > 0]):
        cr, cc = divmod(i, 7)
        y0, x0 = ZK * (8 * cr + 14), ZK * (8 * cc + 14)
        s = 8 * ZK
        rgb[y0, x0:x0 + s] = cols[k]; rgb[y0 + s - 1, x0:x0 + s] = cols[k]
        rgb[y0:y0 + s, x0] = cols[k]; rgb[y0:y0 + s, x0 + s - 1] = cols[k]
    crop = rgb[ZK * Y0:ZK * Y1]
    a = NAMES[act[r]].upper() + ("*" if rnd[r] else "")
    hdr = header(f"E{ep[r]} P{pos[r]} X{x[r]} H{H[r, u]:.1f}", f"Q{qmax[r]:.0f} {a} AGE{min(age[r], 99)} V{v3[r]:.0f}", color, crop.shape[1])
    return np.concatenate([hdr, crop], 0)


def overlay(gray84, m7, scale):
    m = np.zeros((84, 84))
    for r in range(7):
        for c in range(7):
            m[8 * r + 14:8 * r + 22, 8 * c + 14:8 * c + 22] = m7[r, c]
    base = np.stack([gray84 * 0.55] * 3, -1)
    p = np.clip(m / scale, 0, 1)
    n = np.clip(-m / scale, 0, 1)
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


def pick(cands, k, maxper=2, dx=40, dpos=150):
    sel = []
    for i in cands:
        if sum(1 for j in sel if ep[j] == ep[i]) >= maxper:
            continue
        if any(ep[j] == ep[i] and abs(x[j] - x[i]) < dx and abs(pos[j] - pos[i]) < dpos for j in sel):
            continue
        sel.append(i)
        if len(sel) >= k:
            return sel
    for i in cands:
        if i in sel or any(ep[j] == ep[i] and abs(pos[j] - pos[i]) < 15 for j in sel):
            continue
        sel.append(i)
        if len(sel) >= k:
            break
    return sel


stats = json.loads((HERE / "stats.json").read_text())
out = {}
txt = []
txt.append("jump-age bins (decisions since last A onset, actions up to i-1): " + str(AGE_BINS))
txt.append("pipe-distance bins (blocking x - x, next pipe ahead among 434/594/722/898): " + str(DP_BINS))
ns = ~stuck & (pos >= 1)
txt.append("rows per age bin (nonstuck): " + str([int((ns & (age >= lo) & (age <= hi)).sum()) for lo, hi in AGE_BINS]))
txt.append("rows per dpipe bin (nonstuck): " + str([int((ns & (dpipe >= lo) & (dpipe <= hi)).sum()) for lo, hi in DP_BINS]))
for u in UNITS:
    s = stats[str(u)]
    h = H[:, u]
    a = h > 0
    o = {}
    o["pct_active"] = [float(v) for v in np.percentile(h[a], [10, 50, 90])]
    o["std_all"] = float(h.std())
    o["age_prof_nonstuck"] = prof(h, ns, age, AGE_BINS)
    o["age_prof_high"] = prof(h, ns & high, age, AGE_BINS)
    o["aheld_prev"] = [float(h[ns & aheld_prev].mean()), float(h[ns & ~aheld_prev].mean())]
    o["dpipe_prof_nonstuck"] = prof(h, ns, dpipe, DP_BINS)
    o["dpipe_prof_stuck"] = prof(h, stuck, dpipe, DP_BINS)
    # speed profile (nonstuck)
    VB = [(-99, -0.5), (-0.5, 0.5), (0.5, 4), (4, 8), (8, 99)]
    vp = []
    for lo, hi in VB:
        m = ns & ~np.isnan(v3) & (v3 > lo) & (v3 <= hi)
        vp.append((int(m.sum()), float(h[m].mean()) if m.any() else float("nan")))
    o["speed_prof_nonstuck"] = vp
    # within-active modulation: top quartile vs bottom quartile of active (valid) rows
    av = np.flatnonzero(a & valid)
    hv = h[av]
    q25, q75 = np.percentile(hv, [25, 75])
    top_r = av[hv >= q75]
    bot_r = av[hv <= q25]
    wv = W7[u]
    Mmod = cellmap(wv * (F[fidx[top_r]].mean(0) - F[fidx[bot_r]].mean(0)))
    o["mod_top_cells"] = [(int(i // 7), int(i % 7), float(Mmod.ravel()[i])) for i in np.argsort(-Mmod.ravel())[:4]]
    o["mod_bot_cells"] = [(int(i // 7), int(i % 7), float(Mmod.ravel()[i])) for i in np.argsort(Mmod.ravel())[:2]]
    o["mod_q"] = [float(q25), float(q75)]
    o["mod_top_xmed"] = float(np.median(x[top_r]))
    o["mod_bot_xmed"] = float(np.median(x[bot_r]))
    o["mod_top_qmax"] = float(qmax[top_r].mean())
    o["mod_bot_qmax"] = float(qmax[bot_r].mean())
    o["mod_top_v3"] = float(np.nanmean(v3[top_r]))
    o["mod_bot_v3"] = float(np.nanmean(v3[bot_r]))
    o["mod_top_stuck"] = float(stuck[top_r].mean())
    o["mod_bot_stuck"] = float(stuck[bot_r].mean())
    pic_top = pics[top_r].astype(np.float32).mean(0)
    pic_bot = pics[bot_r].astype(np.float32).mean(0)
    # regime-off rows: rows of the unit's dominant regime where it is off
    dom_high = s["mass_high"] >= s["mass_low"]
    dom = high if dom_high else low
    off_rows = np.flatnonzero(dom & ~a & valid)
    o["dom"] = "HIGH" if dom_high else "LOW"
    o["n_dom_off"] = int(len(off_rows))
    if len(off_rows):
        o["dom_off_x_hist"] = {int(k * 100): int(v) for k, v in zip(*np.unique(x[off_rows] // 100, return_counts=True))}
        o["dom_off_age"] = prof(np.ones(N), dom & ~a, age, AGE_BINS)
        o["dom_off_v3"] = float(np.nanmean(v3[off_rows]))
        o["dom_on_v3"] = float(np.nanmean(v3[dom & a]))
        o["dom_off_aheld"] = float(aheld_prev[off_rows].mean())
        o["dom_on_aheld"] = float(aheld_prev[dom & a].mean())
        o["dom_off_age_le9"] = float((age[off_rows] <= 9).mean())
        o["dom_on_age_le9"] = float((age[dom & a] <= 9).mean())
    out[str(u)] = o

    # ---- zoom montage: 8 top + 4 weak (from stats) + up to 4 dom-off rows ----
    def rows_from(lst):
        res_ = []
        for d in lst:
            rr = np.flatnonzero(ep == d["ep"])
            res_.append(int(rr[d["pos"]]))
        return res_
    top_rows = rows_from(s["top_rows"])[:8]
    weak_rows = rows_from(s["weak_rows"])[:4]
    tiles = [zoom_tile(r, u, (0, 85, 0)) for r in top_rows]
    tiles += [zoom_tile(r, u, (0, 0, 120)) for r in weak_rows]
    if len(off_rows):
        rng = np.random.default_rng(1000 + u)
        offc = [int(i) for i in rng.permutation(off_rows)]
        offsel = pick(offc, 4)
        tiles += [zoom_tile(r, u, (110, 0, 0)) for r in offsel]
        o["dom_off_rows"] = [dict(ep=int(ep[i]), pos=int(pos[i]), x=int(x[i]), qmax=float(qmax[i]), act=NAMES[act[i]],
                                  age=int(age[i]), v3=float(v3[i])) for i in offsel]
    save_png(IMG / f"u{u}_zoom.png", mosaic(tiles, cols=4))
    # ---- modulation panel ----
    sM = np.abs(Mmod).max() + 1e-6
    dpic = pic_top - pic_bot
    panel = [
        np.concatenate([header("MEAN TOPQ", f"H>={q75:.1f}", (70, 40, 0), 168), np.stack([upscale(pic_top.astype(np.uint8), 2)] * 3, -1)], 0),
        np.concatenate([header("MEAN BOTQ", f"H<={q25:.1f}", (70, 40, 0), 168), np.stack([upscale(pic_bot.astype(np.uint8), 2)] * 3, -1)], 0),
        np.concatenate([header("TOPQ-BOTQ PIC", "", (70, 40, 0), 168), diverging(dpic, max(np.abs(dpic).max(), 1))], 0),
        np.concatenate([header("MOD MAP", f"MAX {sM:.2f}", (70, 40, 0), 168), overlay(pic_top, Mmod, sM)], 0),
    ]
    save_png(IMG / f"u{u}_mod.png", mosaic(panel, cols=4))

    txt.append(f"\n===== unit {u} =====")
    txt.append(f"active pct10/50/90 {[round(v, 2) for v in o['pct_active']]}  std(all rows) {o['std_all']:.2f}")
    txt.append("age prof nonstuck (n, mean, rate): " + str([(n_, round(m_, 2), round(r_, 2)) for n_, m_, r_ in o["age_prof_nonstuck"]]))
    txt.append("age prof HIGH     (n, mean, rate): " + str([(n_, round(m_, 2), round(r_, 2)) for n_, m_, r_ in o["age_prof_high"]]))
    txt.append(f"A held prev / not (nonstuck mean): {o['aheld_prev'][0]:.2f} / {o['aheld_prev'][1]:.2f}")
    txt.append("dpipe prof nonstuck: " + str([(n_, round(m_, 2), round(r_, 2)) for n_, m_, r_ in o["dpipe_prof_nonstuck"]]))
    txt.append("dpipe prof stuck   : " + str([(n_, round(m_, 2), round(r_, 2)) for n_, m_, r_ in o["dpipe_prof_stuck"]]))
    txt.append("speed prof nonstuck (v<=-0.5, ~0, 0.5-4, 4-8, >8): " + str([(n_, round(m_, 2)) for n_, m_ in vp]))
    txt.append(f"modulation (top quartile >= {q75:.2f} vs bottom <= {q25:.2f}): x med {o['mod_top_xmed']:.0f} vs {o['mod_bot_xmed']:.0f}; "
               f"qmax {o['mod_top_qmax']:.1f} vs {o['mod_bot_qmax']:.1f}; v3 {o['mod_top_v3']:.2f} vs {o['mod_bot_v3']:.2f}; "
               f"stuck {o['mod_top_stuck']:.2f} vs {o['mod_bot_stuck']:.2f}")
    txt.append(f"  mod map top cells {[(r_, c_, round(v_, 2)) for r_, c_, v_ in o['mod_top_cells']]} bottom {[(r_, c_, round(v_, 2)) for r_, c_, v_ in o['mod_bot_cells']]}")
    txt.append(f"dominant regime {o['dom']}: off rows {o['n_dom_off']}")
    if len(off_rows):
        txt.append(f"  off x hist (per 100) {o['dom_off_x_hist']}")
        txt.append(f"  v3 off {o['dom_off_v3']:.2f} vs on {o['dom_on_v3']:.2f}; A held prev off {o['dom_off_aheld']:.2f} vs on {o['dom_on_aheld']:.2f}; "
                   f"age<=9 off {o['dom_off_age_le9']:.2f} vs on {o['dom_on_age_le9']:.2f}")
(HERE / "stats2.txt").write_text("\n".join(txt))
(HERE / "stats2.json").write_text(json.dumps(out, indent=1))
print("done")
