"""Unit atlas A: statistics, spatial attribution, output effects and montages for a list of Linear-7 units.
Analysis only (recorded baseline trace, call 000). No game play, no fitting.
Run from the packet folder: python work/analysis/unit-atlas-A/atlas.py [--no-img]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(HERE))
from common import NAMES, cached_features, load_trace, load_weights, stack_index  # noqa: E402
from png import save_png  # noqa: E402
import render as R  # noqa: E402

UNITS = [148, 432, 137, 244, 486, 267, 280, 102, 234, 248, 162, 447, 307, 273, 258, 181, 448, 70, 382, 399, 17, 122, 159]
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)
MAKE_IMG = "--no-img" not in sys.argv

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
h = t["hidden"].astype(np.float32)
q = t["q"].astype(np.float32)
qmax = q.max(1)
ep = t["episode"].astype(int)
x = t["x_before"].astype(int)
act = t["action"].astype(int)
rnd = t["random"].astype(bool)
pics = t["picture"]
n = len(ep)
_, valid, pos = stack_index(t)
rows_f, feat = cached_features(0)
F = feat.astype(np.float32).reshape(-1, 64, 7, 7)
frow = np.full(n, -1)
frow[rows_f] = np.arange(len(rows_f))

# --- sanity check: cached features reproduce recorded hidden activations
pre_chk = feat[:2000].astype(np.float32) @ W7[UNITS].T + b7[UNITS]
err = np.abs(np.maximum(pre_chk, 0) - h[rows_f[:2000]][:, UNITS]).max()
print(f"check: max |relu(feat@W7+b7) - hidden| over 2000 rows = {err:.4f}")

low, high = qmax <= 5, qmax > 50
mid = ~low & ~high
epinfo = {r["episode"]: r for r in res["episodes"]}
first = np.zeros(n, bool)
prev = np.full(n, -1)
for e in np.unique(ep):
    rr = np.flatnonzero(ep == e)
    first[rr[0]] = True
    prev[rr[1:]] = rr[:-1]
# loop rows: time-limit episodes, from the first time max_x - 10 is reached
loop = np.zeros(n, bool)
for e, r in epinfo.items():
    if r["end"] == "time_limit":
        rr = np.flatnonzero(ep == e)
        k = int(np.argmax(x[rr] >= r["max_x"] - 10))
        loop[rr[k:]] = True
# stall rows: >= 20 decisions since the running max x of the episode last increased
stall = np.zeros(n, bool)
for e in np.unique(ep):
    rr = np.flatnonzero(ep == e)
    rm = np.maximum.accumulate(x[rr])
    since = 0
    for k in range(len(rr)):
        if k > 0 and rm[k] > rm[k - 1]:
            since = 0
        elif k > 0:
            since += 1
        stall[rr[k]] = since >= 20
dxp = np.where(prev >= 0, x - x[np.maximum(prev, 0)], 0)
prevA = np.where(prev >= 0, HAS_A[act[np.maximum(prev, 0)]], False)
curA = HAS_A[act]
# consecutive decisions with A held, including this one
holdA = np.zeros(n, int)
for i in range(n):
    if curA[i]:
        holdA[i] = 1 + (holdA[prev[i]] if prev[i] >= 0 else 0)
print(f"rows {n}: LOW {low.sum()} HIGH {high.sum()} MID {mid.sum()} | loop rows {loop.sum()} (LOW among them "
      f"{(low & loop).sum()}) | stall rows {stall.sum()}")

BINS = np.arange(0, 1850, 50)
xb = np.digitize(x, BINS) - 1
nb = len(BINS) - 1

mf_all = F.mean(0)
out = {}
for u in UNITS:
    hu = h[:, u]
    a = hu > 0
    d = {"unit": u}
    d["f_all"], d["f_low"], d["f_high"], d["f_mid"] = (float(a.mean()), float(a[low].mean()), float(a[high].mean()),
                                                       float(a[mid].mean()))
    d["n_active"] = int(a.sum())
    d["mean_act_active"] = float(hu[a].mean()) if a.any() else 0.0
    d["median_act_active"] = float(np.median(hu[a])) if a.any() else 0.0
    d["max_act"] = float(hu.max())
    d["mean_low"], d["mean_high"], d["mean_mid"] = float(hu[low].mean()), float(hu[high].mean()), float(hu[mid].mean())
    d["mean_act_active_low"] = float(hu[a & low].mean()) if (a & low).any() else 0.0
    d["mean_act_active_high"] = float(hu[a & high].mean()) if (a & high).any() else 0.0
    tot = hu.sum()
    d["mass_from_loop"] = float(hu[loop].sum() / tot) if tot > 0 else 0.0
    d["mass_from_low"] = float(hu[low].sum() / tot) if tot > 0 else 0.0
    d["mass_from_stall"] = float(hu[stall].sum() / tot) if tot > 0 else 0.0
    d["f_loop"], d["f_nonloop"] = float(a[loop].mean()), float(a[~loop].mean())
    d["mean_loop"], d["mean_nonloop"] = float(hu[loop].mean()), float(hu[~loop].mean())
    d["episodes_active"] = int(len(np.unique(ep[a])))
    d["corr_qmax"] = float(np.corrcoef(hu, qmax)[0, 1]) if hu.std() > 0 else 0.0
    nl = ~loop
    d["corr_qmax_nonloop"] = float(np.corrcoef(hu[nl], qmax[nl])[0, 1]) if hu[nl].std() > 0 else 0.0
    d["corr_x_nonloop"] = float(np.corrcoef(hu[nl], x[nl])[0, 1]) if hu[nl].std() > 0 else 0.0
    d["x_active_p10_p50_p90"] = [int(v) for v in np.percentile(x[a], [10, 50, 90])] if a.any() else []
    d["dx_active"], d["dx_inactive"] = float(dxp[a & ~first].mean()) if a.any() else 0, float(dxp[~a & ~first].mean()) if (~a).any() else 0
    d["curA_active"], d["curA_inactive"] = float(curA[a].mean()) if a.any() else 0, float(curA[~a].mean()) if (~a).any() else 0
    d["prevA_active"], d["prevA_inactive"] = float(prevA[a].mean()) if a.any() else 0, float(prevA[~a].mean()) if (~a).any() else 0
    d["holdA_active"], d["holdA_inactive"] = float(holdA[a].mean()) if a.any() else 0, float(holdA[~a].mean()) if (~a).any() else 0
    d["qmax_active_median"] = float(np.median(qmax[a])) if a.any() else 0
    # chosen-action histogram when active (policy rows)
    pa = a & ~rnd
    hist = np.bincount(act[pa], minlength=12)
    d["actions_when_active"] = {NAMES[k]: int(hist[k]) for k in np.argsort(-hist)[:4] if hist[k]}
    # episodes contributing most activation mass
    em = np.bincount(ep, weights=hu, minlength=30)
    d["top_episodes_mass"] = {int(e): round(float(em[e] / tot), 3) for e in np.argsort(-em)[:5]} if tot > 0 else {}
    # x bins
    xb_all, xb_nl, xb_f, xb_n, xb_nnl = [], [], [], [], []
    for b in range(nb):
        s = xb == b
        snl = s & ~loop
        xb_n.append(int(s.sum()))
        xb_nnl.append(int(snl.sum()))
        xb_all.append(float(hu[s].mean()) if s.any() else float("nan"))
        xb_nl.append(float(hu[snl].mean()) if snl.any() else float("nan"))
        xb_f.append(float(a[s].mean()) if s.any() else float("nan"))
    d["xbin_mean_all"], d["xbin_mean_nonloop"], d["xbin_frac_active"] = xb_all, xb_nl, xb_f
    d["xbin_n"], d["xbin_n_nonloop"] = xb_n, xb_nnl
    # spatial attribution
    Wu = W7[u].reshape(64, 7, 7)
    d["mass_map"] = (np.abs(Wu) * mf_all).sum(0).tolist()
    d["net_map"] = (Wu * mf_all).sum(0).tolist()
    d["pos_map"] = (np.clip(Wu, 0, None) * mf_all).sum(0).tolist()
    d["neg_map"] = (np.clip(-Wu, 0, None) * mf_all).sum(0).tolist()
    contrib = np.einsum("rcij,cij->rij", F, Wu)  # per-row per-cell contribution to the pre-activation
    pre = contrib.reshape(len(F), -1).sum(1) + b7[u]
    af = hu[rows_f] > 0
    d["pre_check"] = float(np.abs(np.maximum(pre, 0) - hu[rows_f]).max())
    if af.mean() < 0.95:
        g1, g0 = af, ~af
        d["disc_groups"] = "active vs inactive"
    else:
        q75, q25 = np.percentile(hu[rows_f], [75, 25])
        g1, g0 = hu[rows_f] >= q75, hu[rows_f] <= q25
        d["disc_groups"] = "top quartile vs bottom quartile"
    d["disc_map"] = (contrib[g1].mean(0) - contrib[g0].mean(0)).tolist()
    d["active_contrib_map"] = contrib[af].mean(0).tolist() if af.any() else np.zeros((7, 7)).tolist()
    pc = pre - pre.mean()
    cc = contrib.reshape(len(F), -1) - contrib.reshape(len(F), -1).mean(0)
    d["var_share_map"] = ((cc * pc[:, None]).mean(0) / (pc.var() + 1e-9)).reshape(7, 7).tolist()
    d["pre_mean"], d["pre_std"] = float(pre.mean()), float(pre.std())
    d["b7"] = float(b7[u])
    # output effect
    col = W9[:, u] - W9[:, u].mean()
    d["w9_centered"] = col.tolist()
    d["w9_mean"] = float(W9[:, u].mean())
    order = np.argsort(-col)
    d["fav2"] = [NAMES[k] for k in order[:2]]
    d["dis2"] = [NAMES[k] for k in order[::-1][:2]]
    d["fav2_val"] = [float(col[k]) for k in order[:2]]
    d["dis2_val"] = [float(col[k]) for k in order[::-1][:2]]
    d["typ_contrib_fav2"] = [float(d["mean_act_active"] * col[k]) for k in order[:2]]
    d["typ_contrib_dis2"] = [float(d["mean_act_active"] * col[k]) for k in order[::-1][:2]]
    d["typ_value_shift"] = float(d["mean_act_active"] * W9[:, u].mean())
    # decisiveness: would removing this unit's contribution change the argmax? (statistic on recorded rows)
    pol = a & ~rnd
    if pol.any():
        qm = q[pol] - hu[pol, None] * W9[:, u][None, :]
        a0 = np.argmax(q[pol], 1)
        a1 = np.argmax(qm, 1)
        flip = a0 != a1
        d["decisive_frac"] = float(flip.mean())
        d["decisive_n"] = int(flip.sum())
        pairs = {}
        for f0, f1 in zip(a0[flip], a1[flip]):
            k = f"{NAMES[f1]}->{NAMES[f0]}"
            pairs[k] = pairs.get(k, 0) + 1
        d["decisive_pairs"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:4])
        d["decisive_frac_high"] = float(flip[high[pol]].mean()) if high[pol].any() else 0.0
        d["decisive_frac_low"] = float(flip[low[pol]].mean()) if low[pol].any() else 0.0
    out[u] = d

    if not MAKE_IMG:
        continue

    # --- montages: top 12 (distinct episodes / x preferred) and 6 weak
    def pick(cands, k):
        chosen = []
        for r in cands:  # pass 1: distinct episodes
            if len(chosen) >= k:
                break
            if all(ep[c] != ep[r] for c in chosen):
                chosen.append(r)
        for r in cands:  # pass 2: same episode allowed if x far apart or far in time
            if len(chosen) >= k:
                break
            if r in chosen:
                continue
            if all(ep[c] != ep[r] or abs(x[c] - x[r]) >= 40 or abs(pos[c] - pos[r]) >= 150 for c in chosen):
                chosen.append(r)
        for r in cands:  # pass 3: anything
            if len(chosen) >= k:
                break
            if r not in chosen:
                chosen.append(r)
        return chosen

    act_rows = np.flatnonzero(a & (frow >= 0))
    srt = act_rows[np.argsort(-hu[act_rows])]
    ncand = max(36, int(0.10 * len(srt)))
    top = pick(list(srt[:ncand]), 12)
    p20, p5 = np.percentile(hu[act_rows], [20, 5])
    thr = max(min(p20, 0.25 * hu.max()), p5)
    d["weak_threshold"] = float(thr)
    weak_c = act_rows[hu[act_rows] <= thr]
    rng = np.random.default_rng(u)
    weak_c = list(rng.permutation(weak_c))
    weak = pick(weak_c, 6)
    d["montage_top_rows"] = [int(r) for r in top]
    d["montage_weak_rows"] = [int(r) for r in weak]

    def pair_tile(r):
        cm = np.einsum("cij,cij->ij", F[frow[r]], Wu)
        raw = R.upscale(R.gray_rgb(pics[r]), 3)
        ov = R.upscale(R.overlay(pics[r], cm), 3)
        sep = np.full((raw.shape[0], 4, 3), 255, np.uint8)
        tile = np.concatenate([raw, sep, ov], axis=1)
        pa_ = NAMES[act[prev[r]]] if prev[r] >= 0 else "-"
        l1 = f"E{ep[r]} P{pos[r]} X{x[r]} H{hu[r]:.1f} Q{qmax[r]:.0f}"
        l2 = f"ACT {NAMES[act[r]]}{'*' if rnd[r] else ''} PREV {pa_} CMAX {np.abs(cm).max():.1f}"
        return R.labelled(tile, [l1, l2])

    for name, sel in (("top", top), ("weak", weak)):
        tiles = [pair_tile(r) for r in sel]
        hdr = R.text_img(f"UNIT {u} {name.upper()} ROWS (LEFT RAW, RIGHT PER-CELL CONTRIB RED+ BLUE-)", 3 * 512, 2,
                         fg=(255, 255, 0))
        g = R.grid(tiles, 3)
        hdr = hdr[:, :g.shape[1]] if hdr.shape[1] >= g.shape[1] else np.pad(hdr, ((0, 0), (0, g.shape[1] - hdr.shape[1]), (0, 0)))
        save_png(IMG / f"u{u:03d}_{name}.png", np.concatenate([hdr, g], 0))

# --- overview images
if MAKE_IMG:
    # spatial maps: net (|w|*meanfeat signed), variance share, discriminative
    tiles = []
    for u in UNITS:
        d = out[u]
        maps = [np.array(d["net_map"]), np.array(d["var_share_map"]), np.array(d["disc_map"])]
        ims = [R.heat7(m, 12) for m in maps]
        sep = np.full((84, 4, 3), 60, np.uint8)
        row = np.concatenate([ims[0], sep, ims[1], sep, ims[2]], 1)
        tiles.append(R.labelled(row, [f"U{u} NET VARSH DISC"]))
    save_png(IMG / "spatial_maps.png", R.grid(tiles, 4, pad=6))
    # mean of the top-50 frames per unit
    tiles = []
    for u in UNITS:
        hu = h[:, u]
        r50 = np.argsort(-hu)[:50]
        r50 = r50[hu[r50] > 0]
        m = pics[r50].astype(np.float32).mean(0)
        tiles.append(R.labelled(R.upscale(R.gray_rgb(m.astype(np.uint8)), 2), [f"U{u} TOP{len(r50)} MEAN"]))
    save_png(IMG / "top50_mean_frames.png", R.grid(tiles, 6))
    # x-bin heat strips (each unit normalised to its own max), all rows and non-loop rows
    cell = 14
    lab_w = 60
    blocks = []
    for key in ("xbin_mean_all", "xbin_mean_nonloop"):
        rows_img = [R.text_img(key.upper() + " (BINS OF 50, X 0..1800)", lab_w + nb * cell, 2, fg=(255, 255, 0))]
        for u in UNITS:
            v = np.array(out[u][key], np.float32)
            mx = np.nanmax(v) if np.isfinite(v).any() else 1
            strip = np.zeros((cell, nb * cell, 3), np.uint8)
            for b in range(nb):
                if np.isnan(v[b]):
                    strip[:, b * cell:(b + 1) * cell] = (40, 40, 90)
                else:
                    g_ = int(255 * v[b] / (mx + 1e-9))
                    strip[:, b * cell:(b + 1) * cell] = (g_, g_, g_)
                strip[:, b * cell] = (90, 90, 90) if b % 2 == 0 else strip[:, b * cell]
            lab = R.text_img(f"U{u}", lab_w, 2)[:cell]
            lab = np.pad(lab, ((0, cell - lab.shape[0]), (0, 0), (0, 0)))
            rows_img.append(np.concatenate([lab, strip], 1))
        blocks.append(np.concatenate(rows_img, 0))
        blocks.append(np.zeros((10, lab_w + nb * cell, 3), np.uint8))
    save_png(IMG / "xbin_strips.png", np.concatenate(blocks, 0))

with open(HERE / "atlas_data.json", "w") as f:
    json.dump({"units": UNITS, "bins": BINS.tolist(), "data": {str(k): v for k, v in out.items()}}, f)
print("saved", HERE / "atlas_data.json")
