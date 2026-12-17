"""Offline replay of a candidate against a reference (default step 3 = work/try3.npz) on the recorded observations of
calls 0-4 (exact mario_tool.forward via util.qh on every row whose 4 pictures are recorded). Nothing is played.
A 'changed decision' = the greedy action differs on a non-random row (random rows are counted apart: the game takes the
random action anyway).

Reports per call and pooled:
  * changed decisions by zone and vertical state; A-hold -> release and release -> A flips; Left flips
  * landing-specific counts (la02 events, ground level): F2w landings released at the landing, F2 landings released at
    the last falling decision (PRE), LFT take-offs delayed, jump-start rows (any) delayed, K1/K2/K3 holds cut
  * step-1/2/3 pivots: rows where an earlier edit decides try3's greedy action (copy units 0, 1, 2, 4, 7, 10; E1 =
    0.20 * h367 on R+A; step-3 P1 = 0.6 * h122 on A) -> kept or not by the candidate
  * pipe-2 apex brakes (gap23 definition: airborne rows at x 596-640, feet <= 50, in a flight that started with a
    ground jump at x 480-585) where the reference chooses Left -> kept or not
  * the first changed decision of every game (calls 0-4; call 4 in full detail)
Usage: python work/analysis/landing/la_replay.py CAND.npz [REF.npz] [--list N] [--out FILE]"""
import sys

import numpy as np

from lalib import HERE, ROOT, CALLS, load, load_weights, obs_for, qh, SH, HA, HL, ZNAMES, NETS

args = sys.argv[1:]
nlist, outf = 0, None
if "--list" in args:
    k = args.index("--list")
    nlist = int(args[k + 1])
    args = args[:k] + args[k + 2:]
if "--out" in args:
    k = args.index("--out")
    outf = args[k + 1]
    args = args[:k] + args[k + 2:]
cand_path = args[0]
ref_path = args[1] if len(args) > 1 else "work/try3.npz"
wc = load_weights(ROOT / cand_path)
wr = load_weights(ROOT / ref_path)
w3 = load_weights(NETS["try3"])
E = dict(np.load(HERE / "events.npz", allow_pickle=True))
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
lines = []


def P(*a):
    s = " ".join(str(v) for v in a)
    print(s)
    lines.append(s)


P(f"candidate {cand_path} vs reference {ref_path}")
COPY = {0: "C1(153-12 RAB)", 1: "T2(189-20 RB)", 2: "T3(37-16.5 -L)", 4: "P2(230-31 -L)", 7: "T1(367-6 RA)", 10: "T4(139-12 RB)"}
tot = {}
first4 = []
offs = 0
for call in CALLS:
    d = load(call)
    z = d["z_all"]
    rows = d["rows"]
    obs = obs_for(d["tr"], rows)
    qc, hc = qh(wc, obs)
    if ref_path.replace("\\", "/").endswith("work/try3.npz"):
        qr = d["Q3"].astype(np.float32)
        pr = d["pre3"]
    else:
        qr, _ = qh(wr, obs)
        pr = d["pre3"]
    gc, gr = qc.argmax(1), qr.argmax(1)
    rnd = d["random"]
    x = d["x_before"]
    ep, st = d["episode"], d["step"]
    ch = (gc != gr) & ~rnd
    og = d["s_on_ground"].astype(bool)
    asc = d["s_ascending"].astype(bool)
    dsc = d["s_descending"].astype(bool)
    aflip = ch & HA[gr] & ~HA[gc]
    pflip = ch & ~HA[gr] & HA[gc]
    lflip = ch & HL[gr] & ~HL[gc]
    nlflip = ch & ~HL[gr] & HL[gc]
    P(f"\n===== call {call}: {len(rows)} valid rows; greedy changed on {ch.sum()} non-random rows (+{((gc != gr) & rnd).sum()} "
      f"random rows); new units 3/5/6 active in {(hc[:, 3] > 0).sum()}/{(hc[:, 5] > 0).sum()}/{(hc[:, 6] > 0).sum()} rows")
    P(f"  A-hold -> release {aflip.sum()} (ground {(aflip & og).sum()}, rising {(aflip & asc).sum()}, falling {(aflip & dsc).sum()}), "
      f"release -> A {pflip.sum()}, Left -> non-Left {lflip.sum()}, non-Left -> Left {nlflip.sum()}")
    P("  by zone: changed (ground/rising/falling/other) | A->rel | rel->A | L->nonL | nonL->L")
    for zi, zn in enumerate(ZNAMES):
        m = d["zone"] == zi
        if not (ch & m).any():
            continue
        oth = ch & m & ~og & ~asc & ~dsc
        P(f"    {zn:8s} {(ch & m).sum():4d} ({(ch & m & og).sum()}/{(ch & m & asc).sum()}/{(ch & m & dsc).sum()}/{oth.sum()}) | "
          f"{(aflip & m).sum():3d} | {(pflip & m).sum():3d} | {(lflip & m).sum():3d} | {(nlflip & m).sum():3d}")
    # landing-specific
    me = E["call"] == call
    kk, kn, kp = E["k"][me], E["k_n"][me], E["k_p"][me]
    cls = E["cls"][me]
    gnd = (E["ft"][me] >= 69) & (E["ft"][me] <= 74)
    ok = (kk >= 0)
    f2w = ok & gnd & (cls == "F2w")
    lft = ok & gnd & (cls == "LFT")
    f2any = ok & gnd & np.isin(cls, ["F2w", "F2n"])
    rel_land = f2w & ~HA[gc[np.maximum(kk, 0)]]
    rel_pre = f2any & (kp >= 0) & HA[gr[np.maximum(kp, 0)]] & ~HA[gc[np.maximum(kp, 0)]]
    lft_del = lft & ~HA[gc[np.maximum(kk, 0)]]
    js = d["s_jump_start"].astype(bool)
    # rows where the reference would start a jump (on the ground, A not held before, reference greedy holds A)
    can = d["s_can_jump"].astype(bool) & HA[gr] & ~rnd
    js_del = can & ~HA[gc]
    # K1/K2/K3 holds cut
    cs = S["call"] == call
    kset = S["set"][cs]
    kh = np.isin(kset, [sid["K1"], sid["K2"], sid["K3"]]) & HA[gr] & ~rnd
    kcut = kh & ~HA[gc]
    P(f"  landings (ground level): F2w released at the landing {rel_land.sum()}/{f2w.sum()}; F2 released at PRE "
      f"{rel_pre.sum()}/{(f2any & (kp >= 0) & HA[gr[np.maximum(kp, 0)]]).sum()}; LFT take-offs delayed {lft_del.sum()}/{lft.sum()}")
    P(f"  any take-off decision (can_jump, reference presses A) delayed: {js_del.sum()}/{can.sum()}; K1-K3 holds cut: "
      f"{kcut.sum()}/{kh.sum()}")
    if rel_land.any() or lft_del.any() or rel_pre.any():
        for tag, mm in (("F2w released", rel_land), ("F2 released at PRE", rel_pre), ("LFT delayed", lft_del)):
            idx = np.flatnonzero(mm)
            if len(idx):
                P(f"    {tag}: " + "; ".join(
                    f"e{E['ep'][me][j]} s{E['step'][me][j]} x{E['x'][me][j]} {ZNAMES[E['zone'][me][j]]}" for j in idx[:40]))
    if js_del.any():
        idx = np.flatnonzero(js_del)
        P("    take-offs delayed: " + "; ".join(f"e{ep[k]} s{st[k]} x{x[k]} {SH[gr[k]]}->{SH[gc[k]]}" for k in idx[:40]))
    if kcut.any():
        idx = np.flatnonzero(kcut)
        P("    K1-K3 cuts: " + "; ".join(f"e{ep[k]} s{st[k]} x{x[k]} {SETS[kset[k]]} {SH[gr[k]]}->{SH[gc[k]]}" for k in idx[:40]))
    # pivots of the earlier edits (decided rows under try3, computed from try3 pre-activations)
    h3 = np.maximum(d["pre3"].astype(np.float64), 0)
    q3 = d["Q3"].astype(np.float64)
    g3 = q3.argmax(1)
    W9 = w3["9.weight"].astype(np.float64)
    piv = {}
    for u, nm in COPY.items():
        q0 = q3 - h3[:, u:u + 1] * W9[:, u][None, :]
        piv[nm] = (q0.argmax(1) != g3) & ~rnd
    e1 = np.zeros(12)
    e1[2] = 0.20
    piv["E1(367 RA)"] = ((q3 - h3[:, 367:368] * e1[None, :]).argmax(1) != g3) & ~rnd
    p1 = np.zeros(12)
    p1[5] = 0.6
    piv["P1(122 A)"] = ((q3 - h3[:, 122:123] * p1[None, :]).argmax(1) != g3) & ~rnd
    same_ref = (gr == g3)
    parts = []
    for nm, mm in piv.items():
        mm = mm & same_ref
        if mm.any():
            parts.append(f"{nm} {(mm & (gc == gr)).sum()}/{mm.sum()}")
    P("  step-1/2/3 pivots kept: " + ", ".join(parts))
    lost = []
    for nm, mm in piv.items():
        for k in np.flatnonzero(mm & same_ref & (gc != gr)):
            lost.append(f"{nm}: e{ep[k]} s{st[k]} x{x[k]} {SH[gr[k]]}->{SH[gc[k]]}")
    if lost:
        P("    pivots lost: " + "; ".join(lost[:30]))
    # apex brakes
    ft = z["mario_row_bottom"]
    ogz = z["on_ground"].astype(bool)
    jsz = z["jump_start"].astype(bool)
    xb = d["tr"]["x_before"]
    epz = d["tr"]["episode"]
    n_all = len(xb)
    apex = np.zeros(n_all, bool)
    for k0 in np.flatnonzero(jsz & (ft >= 66) & (xb >= 480) & (xb <= 585)):
        i = k0 + 1
        while i < n_all and epz[i] == epz[k0] and not ogz[i]:
            if 596 <= xb[i] <= 640 and 0 <= ft[i] <= 50:
                apex[i] = True
            i += 1
    ap = apex[rows] & ~rnd
    br = ap & HL[gr]
    P(f"  pipe-2 apex rows {ap.sum()}: reference brakes on {br.sum()}, candidate keeps Left on {(br & HL[gc]).sum()}")
    # first changed decision per game
    outl = []
    for e in sorted(set(ep.tolist())):
        mm = np.flatnonzero((ep == e) & ch)
        if len(mm) == 0:
            outl.append(f"e{e}:-")
            continue
        k = mm[0]
        v = "G" if og[k] else ("^" if asc[k] else ("v" if dsc[k] else "-"))
        outl.append(f"e{e}:s{st[k]} x{x[k]}({ZNAMES[d['zone'][k]]}) ft{d['s_mario_row_bottom'][k]}{v} "
                    f"{SH[gr[k]]}->{SH[gc[k]]}")
        if call == 4:
            first4.append((e, st[k], x[k], ZNAMES[d["zone"][k]], v, SH[gr[k]], SH[gc[k]], d["res"]["episodes"][e]["max_x"]))
    P("  first changed decision per game:")
    for j in range(0, len(outl), 3):
        P("    " + " | ".join(outl[j:j + 3]))
    if nlist:
        P(f"  changed decisions (first {nlist}):")
        for k in np.flatnonzero(ch)[:nlist]:
            v = "G" if og[k] else ("^" if asc[k] else ("v" if dsc[k] else "-"))
            P(f"    e{ep[k]} s{st[k]} x{x[k]} {ZNAMES[d['zone'][k]]} ft{d['s_mario_row_bottom'][k]}{v} Aprev{d['s_a_held_prev'][k]} "
              f"{SH[gr[k]]}->{SH[gc[k]]} ref a_pref {qr[k, HA].max() - qr[k, ~HA].max():.2f} new units "
              f"{hc[k, 3]:.2f}/{hc[k, 5]:.2f}/{hc[k, 6]:.2f}")
    for key, v in (("changed", ch.sum()), ("A->rel", aflip.sum()), ("rel->A", pflip.sum()), ("L->nonL", lflip.sum()),
                   ("nonL->L", nlflip.sum()), ("F2w_rel", rel_land.sum()), ("F2_pre", rel_pre.sum()), ("LFT_del", lft_del.sum()),
                   ("takeoff_del", js_del.sum()), ("Kcut", kcut.sum())):
        tot[key] = tot.get(key, 0) + int(v)
P("\n===== pooled calls 0-4: " + ", ".join(f"{k} {v}" for k, v in tot.items()))
P("call 4 first changed decision per game (ep, step, x, zone, state, ref->cand, recorded max x):")
for f in first4:
    P(f"  ep {f[0]:2d}: s{f[1]} x{f[2]} {f[3]} {f[4]} {f[5]}->{f[6]} (game max x {f[7]})")
if outf:
    (HERE / outf).write_text("\n".join(lines), encoding="utf-8")
