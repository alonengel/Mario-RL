"""Per-unit statistics for the unit-atlas-C units. Writes stats.json and stats.txt in this folder.
Run from the packet folder: python work/analysis/unit-atlas-C/stats.py"""
import json

import numpy as np

from alib import HERE, NAMES, UNITS, load_all

d = load_all()
t, w, h, rows, feat = d["t"], d["w"], d["h"], d["rows"], d["feat"]
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
ep, x, qmax, low, high = d["ep"], d["x"], d["qmax"], d["low"], d["high"]
is_to, stuck = d["is_to"], d["stuck"]
rnd = t["random"]
q = d["q"]
alive = np.flatnonzero((h > 0).any(0))
featf = feat.astype(np.float32)  # (13053, 3136)
F_all = featf.mean(0).reshape(64, 7, 7)
hc = h[rows]  # hidden for cached rows

out = {}
lines = []
P = lines.append
P(f"rows {len(ep)}; LOW {low.sum()} HIGH {high.sum()} MID {(~low & ~high).sum()}; timeout eps {d['timeout_eps']} "
  f"({is_to.sum()} rows); stuck rows {stuck.sum()}")
nb = x.max() // 50 + 1
for u in UNITS:
    hu = h[:, u]
    a = hu > 0
    o = {"unit": u, "b7": float(b7[u]), "w7_norm": float(np.linalg.norm(W7[u]))}
    o["f_all"], o["f_low"], o["f_high"] = float(a.mean()), float(a[low].mean()), float(a[high].mean())
    mid = ~low & ~high
    o["f_mid"] = float(a[mid].mean())
    o["n_active"] = int(a.sum())
    o["mean_act"] = float(hu[a].mean()) if a.any() else 0.0
    o["max_act"] = float(hu.max())
    o["p50_act"], o["p90_act"] = (float(np.percentile(hu[a], 50)), float(np.percentile(hu[a], 90))) if a.any() else (0, 0)
    o["mean_act_low"] = float(hu[a & low].mean()) if (a & low).any() else 0.0
    o["mean_act_high"] = float(hu[a & high].mean()) if (a & high).any() else 0.0
    # where the activation comes from
    mass = hu.sum()
    o["mass_frac_timeout"] = float(hu[is_to].sum() / mass) if mass > 0 else 0.0
    o["mass_frac_stuck"] = float(hu[stuck].sum() / mass) if mass > 0 else 0.0
    o["mass_frac_low"] = float(hu[low].sum() / mass) if mass > 0 else 0.0
    o["mass_frac_high"] = float(hu[high].sum() / mass) if mass > 0 else 0.0
    eps_active = np.unique(ep[a])
    o["n_eps_active"] = int(len(eps_active))
    o["eps_rows_active"] = {int(e): int((a & (ep == e)).sum()) for e in eps_active}
    # x bins of 50
    xb = []
    for b in range(nb):
        s = (x // 50) == b
        if not s.any():
            continue
        sn = s & ~is_to
        st = s & stuck
        xb.append(dict(bin=int(b * 50), n=int(s.sum()), mean=float(hu[s].mean()), frac=float(a[s].mean()),
                       n_nonTO=int(sn.sum()), mean_nonTO=float(hu[sn].mean()) if sn.any() else None,
                       n_stuck=int(st.sum()), mean_stuck=float(hu[st].mean()) if st.any() else None))
    o["xbins"] = xb
    # correlates over all rows
    def corr(v):
        v = np.asarray(v, np.float64)
        if hu.std() == 0 or v.std() == 0:
            return 0.0
        return float(np.corrcoef(hu, v)[0, 1])
    o["corr_qmax"] = corr(qmax)
    o["corr_dx_next"] = corr(d["dx_next"])
    o["corr_dx_prev"] = corr(d["dx_prev"])
    o["corr_scrcol"] = corr(d["scr_col"])
    o["corr_astreak"] = corr(np.minimum(d["a_streak"], 10))
    o["corr_x"] = corr(x)
    # mean of derived variables when active vs not
    o["active_mean_scrcol"] = float(d["scr_col"][a].mean()) if a.any() else None
    o["active_mean_dxnext"] = float(d["dx_next"][a].mean()) if a.any() else None
    o["inactive_mean_dxnext"] = float(d["dx_next"][~a].mean())
    o["active_frac_astreak_ge1"] = float((d["a_streak"][a] >= 1).mean()) if a.any() else None
    o["all_frac_astreak_ge1"] = float((d["a_streak"] >= 1).mean())
    # partners among alive units
    cc = []
    for v in alive:
        if v == u or h[:, v].std() == 0:
            continue
        cc.append((float(np.corrcoef(hu, h[:, v])[0, 1]), int(v)))
    cc.sort(reverse=True)
    o["partners"] = cc[:4]
    o["anti_partners"] = sorted(cc)[:2]
    # spatial: where it looks
    W = W7[u].reshape(64, 7, 7)
    ac = hc[:, u] > 0
    F_act = featf[ac].mean(0).reshape(64, 7, 7) if ac.any() else F_all
    F_inact = featf[~ac].mean(0).reshape(64, 7, 7) if (~ac).any() else F_all
    top = np.argsort(-hc[:, u])[:100]
    F_top = featf[top].mean(0).reshape(64, 7, 7)
    mass_act = (np.abs(W) * F_act).sum(0)
    signed_act = (W * F_act).sum(0)
    signed_all = (W * F_all).sum(0)
    drive = (W * (F_act - F_inact)).sum(0)
    drive_top = (W * (F_top - F_all)).sum(0)
    o["mass_act"] = mass_act.round(4).tolist()
    o["signed_act"] = signed_act.round(4).tolist()
    o["signed_all"] = signed_all.round(4).tolist()
    o["drive"] = drive.round(4).tolist()
    o["drive_top"] = drive_top.round(4).tolist()
    o["preact_mean_active"] = float(signed_act.sum() + b7[u])
    o["preact_mean_all"] = float(signed_all.sum() + b7[u])
    def topcells(m, k=3, sign=1):
        idx = np.argsort(-sign * m.ravel())[:k]
        return [(int(i // 7), int(i % 7), float(m.ravel()[i])) for i in idx]
    o["mass_top"] = [(r, c, v, float(signed_act[r, c])) for r, c, v in topcells(mass_act)]
    o["drive_pos"] = topcells(drive)
    o["drive_neg"] = topcells(drive, 2, -1)
    o["drivetop_pos"] = topcells(drive_top)
    o["drivetop_neg"] = topcells(drive_top, 2, -1)
    # which channels carry the top drive cell
    r0, c0 = o["drive_pos"][0][:2]
    chc = W[:, r0, c0] * (F_act[:, r0, c0] - F_inact[:, r0, c0])
    o["drive_top_channels"] = [(int(ch), float(chc[ch])) for ch in np.argsort(-chc)[:4]]
    # output effect
    col = W9[:, u] - W9[:, u].mean()
    o["w9_mean"] = float(W9[:, u].mean())
    o["col"] = col.round(4).tolist()
    fav = np.argsort(-col)[:2]
    dis = np.argsort(col)[:2]
    o["fav"] = [(NAMES[i], float(col[i]), float(col[i] * o["mean_act"])) for i in fav]
    o["dis"] = [(NAMES[i], float(col[i]), float(col[i] * o["mean_act"])) for i in dis]
    o["RAB_minus_RB"] = float(col[4] - col[3])
    o["RA_minus_R"] = float(col[2] - col[1])
    o["LAB_minus_RAB"] = float(col[9] - col[4])
    o["value_shift_mean_act"] = float(W9[:, u].mean() * o["mean_act"])
    # decision relevance: does removing this unit's contribution change the argmax (policy rows where active)
    s = a & ~rnd
    if s.any():
        q0 = q[s]
        q1 = q0 - hu[s, None] * W9[:, u][None, :]
        a0, a1 = q0.argmax(1), q1.argmax(1)
        fl = a0 != a1
        o["flip_frac"] = float(fl.mean())
        o["n_flip"] = int(fl.sum())
        pairs = {}
        for i0, i1 in zip(a0[fl], a1[fl]):
            k = f"{NAMES[i0]}<-{NAMES[i1]}"
            pairs[k] = pairs.get(k, 0) + 1
        o["flips"] = sorted(pairs.items(), key=lambda kv: -kv[1])[:4]
        # gap between chosen and runner-up when active
        srt = np.sort(q0, 1)
        o["median_gap_active"] = float(np.median(srt[:, -1] - srt[:, -2]))
    else:
        o["flip_frac"], o["n_flip"], o["flips"], o["median_gap_active"] = 0.0, 0, [], None
    out[u] = o

    P("")
    P(f"=== unit {u}: b7 {o['b7']:.3f} |W7| {o['w7_norm']:.2f}  active {o['n_active']} rows in {o['n_eps_active']} eps")
    P(f"  freq all {o['f_all']:.3f} LOW {o['f_low']:.3f} MID {o['f_mid']:.3f} HIGH {o['f_high']:.3f} | act mean {o['mean_act']:.2f} "
      f"p50 {o['p50_act']:.2f} p90 {o['p90_act']:.2f} max {o['max_act']:.2f} | mean act LOW {o['mean_act_low']:.2f} HIGH {o['mean_act_high']:.2f}")
    P(f"  mass from timeout eps {o['mass_frac_timeout']:.2f} stuck {o['mass_frac_stuck']:.2f} LOW {o['mass_frac_low']:.2f} HIGH {o['mass_frac_high']:.2f}")
    P(f"  corr qmax {o['corr_qmax']:+.2f} dx_next {o['corr_dx_next']:+.2f} dx_prev {o['corr_dx_prev']:+.2f} scrcol {o['corr_scrcol']:+.2f} "
      f"astreak {o['corr_astreak']:+.2f} x {o['corr_x']:+.2f} | active: mean scrcol {o['active_mean_scrcol']} dxnext {o['active_mean_dxnext']} "
      f"(inactive {o['inactive_mean_dxnext']:.2f}) frac A-held-before {o['active_frac_astreak_ge1']} (all {o['all_frac_astreak_ge1']:.2f})")
    P("  partners " + " ".join(f"{v}:{c:.2f}" for c, v in o["partners"]) + " | anti " + " ".join(f"{v}:{c:.2f}" for c, v in o["anti_partners"]))
    eps_s = sorted(o["eps_rows_active"].items(), key=lambda kv: -kv[1])[:10]
    P("  eps (rows active): " + " ".join(f"e{e}:{n}" for e, n in eps_s))
    xs = [b for b in xb if b["mean"] > 0.02 * max(1e-9, max(bb["mean"] for bb in xb))]
    xs = sorted(xb, key=lambda b: -b["mean"])[:8]
    P("  top x bins: " + " | ".join(
        f"{b['bin']}: m{b['mean']:.2f} f{b['frac']:.2f} n{b['n']} nonTO {'-' if b['mean_nonTO'] is None else format(b['mean_nonTO'], '.2f')}(n{b['n_nonTO']}) "
        f"stuck {'-' if b['mean_stuck'] is None else format(b['mean_stuck'], '.2f')}(n{b['n_stuck']})" for b in xs))
    P("  mass top cells (r,c,mass,signed): " + " ".join(f"({r},{c}) {v:.2f} {sg:+.2f}" for r, c, v, sg in o["mass_top"]))
    P("  drive act-inact +: " + " ".join(f"({r},{c}) {v:+.2f}" for r, c, v in o["drive_pos"]) +
      "  -: " + " ".join(f"({r},{c}) {v:+.2f}" for r, c, v in o["drive_neg"]) + f"  chans {o['drive_top_channels']}")
    P("  drive top100-all +: " + " ".join(f"({r},{c}) {v:+.2f}" for r, c, v in o["drivetop_pos"]) +
      "  -: " + " ".join(f"({r},{c}) {v:+.2f}" for r, c, v in o["drivetop_neg"]))
    P(f"  preact mean (active rows) {o['preact_mean_active']:.2f} (all rows) {o['preact_mean_all']:.2f}")
    P("  W9 centered: " + " ".join(f"{NAMES[i]}={col[i]:+.2f}" for i in range(12)) + f" | mean {o['w9_mean']:+.3f}")
    P("  fav " + ", ".join(f"{n} {c:+.2f} (x act {v:+.2f})" for n, c, v in o["fav"]) + " | dis " +
      ", ".join(f"{n} {c:+.2f} (x act {v:+.2f})" for n, c, v in o["dis"]) +
      f" | RAB-RB {o['RAB_minus_RB']:+.2f} RA-R {o['RA_minus_R']:+.2f} LAB-RAB {o['LAB_minus_RAB']:+.2f}")
    P(f"  flip frac {o['flip_frac']:.3f} (n {o['n_flip']}) {o['flips']} median gap when active {o['median_gap_active']}")

(HERE / "stats.json").write_text(json.dumps(out, indent=1))
(HERE / "stats.txt").write_text("\n".join(lines))
print("\n".join(lines))
