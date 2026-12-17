"""Offline replay of a candidate against a reference (default step 4 = work/try4.npz) on the recorded observations of
calls 0-5 (every row whose 4 pictures are recorded). Nothing is played.
Q is computed from the stored conv features with Linear 7 -> ReLU -> Linear 9 in torch float32, i.e. the same
operations as mario_tool.forward after its (protected, unchanged) conv layers. --exact recomputes everything through
util.qh (mario_tool.forward on the pictures) instead.
A 'changed decision' = the greedy action differs on a non-random row (random rows are counted apart).

Reports per call and pooled:
  * changed decisions by zone and vertical state (G ground, ^ rising, v falling, - apex/air, ? not found)
  * A-hold -> release and release -> A flips, split: take-off (ground, A released before), ground hold (A held before),
    rising, falling; Left -> non-Left, non-Left -> Left
  * take-offs delayed (ground, A released before, reference presses A, candidate not) and K1-K3 holds cut
  * pivots of the earlier steps: rows where one earlier edit alone decides try4's greedy action (copy units C1, T1, T2,
    T3, T4, P2, N1, the G1R ramp 5+6, E1 = 0.2*h367 on R+A, E122 = 0.6*h122 on A) -> kept by the candidate or not
  * pipe-2 apex brakes (gap23 definition: airborne rows at x 596-640, feet <= 50, in a flight that started with a ground
    jump at x 480-585, where the reference picks Left) -> kept or not
  * every changed decision in the PAIR zone (x 1424-1600) and the first Goomba (x 200-330), with dc1 and Mario's screen x
  * the first changed decision of every game (all calls; call 5 with the recorded max x)
Usage: python work/analysis/pair2/q_replay.py CAND.npz [REF.npz] [--exact] [--out FILE] [--list ZONE,...]"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from q00_lib import HERE, ROOT, CALLS, load, load_weights, obs_for, qh, SH, HA, HL, ZNAMES, COPIES, vstate

args = sys.argv[1:]
exact = "--exact" in args
args = [a for a in args if a != "--exact"]
outf, listz = None, []
if "--out" in args:
    k = args.index("--out")
    outf = args[k + 1]
    args = args[:k] + args[k + 2:]
if "--list" in args:
    k = args.index("--list")
    listz = args[k + 1].split(",")
    args = args[:k] + args[k + 2:]
cand_path = args[0]
ref_path = args[1] if len(args) > 1 else "work/try4.npz"
wc = load_weights(ROOT / cand_path)
wr = load_weights(ROOT / ref_path)
w4 = load_weights(ROOT / "work" / "try4.npz")
lines = []


def P(*a):
    s = " ".join(str(v) for v in a)
    print(s)
    lines.append(s)


def q_of(w, f):
    with torch.no_grad():
        ft = torch.from_numpy(np.ascontiguousarray(f))
        h = F.relu(F.linear(ft, torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"])))
        return F.linear(h, torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])).numpy(), h.numpy()


def feats(call):
    if call == 5:
        return np.load(HERE / "feat_005.npy", mmap_mode="r")
    return np.load(ROOT / "work" / "analysis" / "landing" / f"feat_{call:03d}.npy", mmap_mode="r")


P(f"candidate {cand_path} vs reference {ref_path} ({'exact forward()' if exact else 'post-conv ops on stored features'})")
diff_units = sorted(set(np.flatnonzero((wc["7.weight"] != w4["7.weight"]).any(1)).tolist())
                    | set(np.flatnonzero(wc["7.bias"] != w4["7.bias"]).tolist()))
P(f"Linear-7 rows that differ from try4: {diff_units}")
W9_4 = w4["9.weight"].astype(np.float64)
tot = {}
first5 = []
for call in CALLS:
    d = load(call)
    z = d["z_all"]
    rows = d["rows"]
    if exact:
        obs = obs_for(d["tr"], rows)
        qc, hc = qh(wc, obs)
        qr, _ = qh(wr, obs)
    else:
        f = feats(call)
        qc, hc = q_of(wc, f)
        if ref_path.replace("\\", "/").endswith("work/try4.npz"):
            qr = d["Q4"]
        else:
            qr, _ = q_of(wr, f)
    gc, gr = qc.argmax(1), qr.argmax(1)
    rnd = d["random"]
    x = d["x_before"]
    ep, st = d["episode"], d["step"]
    ch = (gc != gr) & ~rnd
    og = d["s_on_ground"].astype(bool)
    asc = d["s_ascending"].astype(bool)
    dsc = d["s_descending"].astype(bool)
    ft = d["s_mario_row_bottom"]
    gnd = og | ((ft >= 70) & (ft <= 74) & ~asc)
    aprev = d["s_a_held_prev"]
    aflip = ch & HA[gr] & ~HA[gc]
    pflip = ch & ~HA[gr] & HA[gc]
    lflip = ch & HL[gr] & ~HL[gc]
    nlflip = ch & ~HL[gr] & HL[gc]
    P(f"\n===== call {call}: {len(rows)} valid rows; greedy changed on {ch.sum()} non-random rows "
      f"(+{((gc != gr) & rnd).sum()} random rows)")
    if diff_units:
        P("  candidate's changed units active in rows: " + ", ".join(f"{u}: {(hc[:, u] > 0).sum()}" for u in diff_units))
    P(f"  A-hold -> release {aflip.sum()} (take-off rows {(aflip & gnd & (aprev == 0)).sum()}, ground holds "
      f"{(aflip & gnd & (aprev == 1)).sum()}, rising {(aflip & asc).sum()}, falling {(aflip & dsc).sum()}); "
      f"release -> A {pflip.sum()} (new take-offs {(pflip & gnd & (aprev == 0)).sum()}, ground holds "
      f"{(pflip & gnd & (aprev == 1)).sum()}, rising {(pflip & asc).sum()}, falling {(pflip & dsc).sum()}); "
      f"Left -> non-Left {lflip.sum()}, non-Left -> Left {nlflip.sum()}")
    P("  by zone: changed (G/^/v/other) | A->rel | rel->A (of which falling) | L->nonL | nonL->L")
    zone = d["zone"]
    for zi, zn in enumerate(ZNAMES):
        m = zone == zi
        if not (ch & m).any():
            continue
        oth = ch & m & ~gnd & ~asc & ~dsc
        P(f"    {zn:8s} {(ch & m).sum():4d} ({(ch & m & gnd).sum()}/{(ch & m & asc & ~gnd).sum()}/"
          f"{(ch & m & dsc & ~gnd).sum()}/{oth.sum()}) | {(aflip & m).sum():3d} | {(pflip & m).sum():3d} "
          f"({(pflip & m & dsc & ~gnd).sum()}) | {(lflip & m).sum():3d} | {(nlflip & m).sum():3d}")
    # take-offs delayed, K1-K3 cuts
    can = gnd & (aprev == 0) & HA[gr] & ~rnd
    tdel = can & ~HA[gc]
    js = z["jump_start"].astype(bool)
    k123 = np.zeros(len(rows), bool)
    trow = {int(r): i for i, r in enumerate(rows)}
    for i, r in enumerate(rows):
        for j in (1, 2, 3):
            rr = r - j
            if rr >= 0 and d["tr"]["episode"][rr] == ep[i] and d["tr"]["step"][rr] == st[i] - j and js[rr]:
                k123[i] = True
                break
    kh = k123 & HA[gr] & ~rnd & ~gnd
    kcut = kh & ~HA[gc]
    P(f"  take-offs delayed: {tdel.sum()}/{can.sum()}; K1-K3 holds cut (airborne): {kcut.sum()}/{kh.sum()}")
    if tdel.any():
        P("    delayed: " + "; ".join(f"e{ep[k]} s{st[k]} x{x[k]} {SH[gr[k]]}->{SH[gc[k]]}" for k in np.flatnonzero(tdel)[:30]))
    if kcut.any():
        P("    K cuts: " + "; ".join(f"e{ep[k]} s{st[k]} x{x[k]} ft{ft[k]} {SH[gr[k]]}->{SH[gc[k]]}" for k in np.flatnonzero(kcut)[:30]))
    # pivots of the earlier steps (relative to try4)
    h4 = np.maximum(d["pre4"].astype(np.float64), 0)
    q4 = d["Q4"].astype(np.float64)
    g4 = q4.argmax(1)
    piv = {}
    for u, (src, thr, lab) in COPIES.items():
        if lab in ("G1Ra", "G1Rb"):
            continue
        piv[lab] = (q4 - h4[:, u:u + 1] * W9_4[:, u][None, :]).argmax(1) != g4
    piv["G1R"] = (q4 - h4[:, 5:6] * W9_4[:, 5][None, :] - h4[:, 6:7] * W9_4[:, 6][None, :]).argmax(1) != g4
    e1 = np.zeros(12)
    e1[2] = 0.20
    piv["E1"] = (q4 - h4[:, 367:368] * e1[None, :]).argmax(1) != g4
    p1 = np.zeros(12)
    p1[5] = 0.6
    piv["E122"] = (q4 - h4[:, 122:123] * p1[None, :]).argmax(1) != g4
    same_ref = gr == g4
    parts, lost = [], []
    for nm, mm in piv.items():
        mm = mm & same_ref & ~rnd
        if mm.any():
            parts.append(f"{nm} {(mm & (gc == gr)).sum()}/{mm.sum()}")
            for k in np.flatnonzero(mm & (gc != gr)):
                lost.append(f"{nm}: e{ep[k]} s{st[k]} x{x[k]} {vstate(d, k)} {SH[gr[k]]}->{SH[gc[k]]}")
    P("  earlier-step pivots kept: " + ", ".join(parts))
    if lost:
        P("    pivots lost: " + "; ".join(lost[:40]))
    # pipe-2 apex brakes
    ftz = z["mario_row_bottom"]
    ogz = z["on_ground"].astype(bool)
    jsz = z["jump_start"].astype(bool)
    xb = d["tr"]["x_before"]
    epz = d["tr"]["episode"]
    n_all = len(xb)
    apex = np.zeros(n_all, bool)
    for k0 in np.flatnonzero(jsz & (ftz >= 66) & (xb >= 480) & (xb <= 585)):
        i = k0 + 1
        while i < n_all and epz[i] == epz[k0] and not ogz[i]:
            if 596 <= xb[i] <= 640 and 0 <= ftz[i] <= 50:
                apex[i] = True
            i += 1
    ap = apex[rows] & ~rnd
    br = ap & HL[gr]
    P(f"  pipe-2 apex rows {ap.sum()}: reference brakes on {br.sum()}, candidate keeps Left on {(br & HL[gc]).sum()}")
    # listed zones
    for zn in ["PAIR", "G1"] + [z_ for z_ in listz if z_ not in ("PAIR", "G1")]:
        zi = ZNAMES.index(zn)
        idx = np.flatnonzero(ch & (zone == zi))
        if len(idx):
            P(f"  {zn} changes:")
            for k in idx:
                P(f"    e{ep[k]:2d} s{st[k]:3d} x{x[k]:5d} {vstate(d, k)} ft{ft[k]:3d} Ap{aprev[k]:2d} dc1 {d['dc1'][k]:6.1f} "
                  f"msx {d['s_mario_screen_x'][k]:4d} p122 {d['pre4'][k, 122]:6.1f} {SH[gr[k]]:>3s}->{SH[gc[k]]:<3s} "
                  f"(ref gap {qr[k, gr[k]] - qr[k, gc[k]]:.2f}) rec {SH[d['action'][k]]}{'*' if rnd[k] else ''} max x {d['ep_max'][k]}")
    # first changed decision per game
    outl = []
    for e in sorted(set(ep.tolist())):
        mm = np.flatnonzero((ep == e) & ch)
        if len(mm) == 0:
            outl.append(f"e{e}:-")
            continue
        k = mm[0]
        outl.append(f"e{e}:s{st[k]} x{x[k]}({ZNAMES[zone[k]]}) {vstate(d, k)} {SH[gr[k]]}->{SH[gc[k]]}")
        if call == 5:
            first5.append((e, st[k], x[k], ZNAMES[zone[k]], vstate(d, k), SH[gr[k]], SH[gc[k]], d["ep_max"][k],
                           d["dc1"][k]))
    P("  first changed decision per game:")
    for j in range(0, len(outl), 4):
        P("    " + " | ".join(outl[j:j + 4]))
    for key, v in (("changed", ch.sum()), ("A->rel", aflip.sum()), ("rel->A", pflip.sum()),
                   ("rel->A falling", (pflip & dsc & ~gnd).sum()), ("L->nonL", lflip.sum()), ("nonL->L", nlflip.sum()),
                   ("takeoff_del", tdel.sum()), ("Kcut", kcut.sum()), ("apex brakes lost", (br & ~HL[gc]).sum()),
                   ("pivots lost", len(lost))):
        tot[key] = tot.get(key, 0) + int(v)
P("\n===== pooled calls 0-5: " + ", ".join(f"{k} {v}" for k, v in tot.items()))
P("call 5 first changed decision per game (ep, step, x, zone, state, ref->cand, recorded max x, dc1):")
for f_ in first5:
    P(f"  ep {f_[0]:2d}: s{f_[1]} x{f_[2]} {f_[3]} {f_[4]} {f_[5]}->{f_[6]} (game max x {f_[7]}) dc1 {f_[8]:.0f}")
if outf:
    (HERE / outf).write_text("\n".join(lines), encoding="utf-8")
