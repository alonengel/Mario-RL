"""Task 1: re-check the two proposed hand-built detectors (descent-detector unit 3, landing-detector unit 116).
Loads their saved W7 rows / biases / W9 columns, recomputes the pre-activation from the conv-feature caches
(float16; descent-detector measured max |z| error 0.0018 against exact features) and tabulates firing by phase and
regime on call 000, plus call 001 (phase labels = landing-detector's port). Then applies each W9 column on top of try1
(exact hidden for the other 512 units) and counts argmax changes. Offline statistics only."""
import numpy as np
from syn2 import ROOT, HERE, HAS_A, SHORT, load, PIPES

DD = ROOT / "work/analysis/descent-detector"
LDp = ROOT / "work/analysis/landing-detector"
UNITS = {
    "U3 (descent-detector)": (np.load(DD / "det_w7row.npy").astype(np.float64), float(np.load(DD / "det_b7.npy")),
                              np.load(DD / "det_w9col.npy").astype(np.float64)),
    "U116 (landing-detector)": (np.load(LDp / "ld_w7_row.npy").astype(np.float64), float(np.load(LDp / "ld_b7.npy")),
                                np.load(LDp / "ld_w9_col.npy").astype(np.float64)),
}
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
out = []


def P(s=""):
    out.append(s)
    print(s)


def cats(d):
    ph, ep = d["ph"], d["ep"]
    n = len(ph)
    same_prev = np.r_[False, ep[1:] == ep[:-1]] & np.r_[False, d["pos"][1:] == d["pos"][:-1] + 1]
    gk = np.zeros(n, int)
    uk = np.zeros(n, int)
    for k in range(n):
        if ph[k] == 0:
            gk[k] = gk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 0 else 1
        elif ph[k] == 1:
            uk[k] = uk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 1 else 1
    land = d["land"] & (ph == 2)
    fg = np.zeros(n, bool)
    fg[1:] = (ph[1:] == 0) & (ph[:-1] == 2) & same_prev[1:]
    return dict(G=ph == 0, U=ph == 1, D=ph == 2, LAND=land, FG=fg, UP1_4=(uk >= 1) & (uk <= 4), UP5p=uk >= 5,
                G3p=(ph == 0) & (gk >= 3), DOWNmid=(ph == 2) & ~land), uk, same_prev


for call in (0, 1):
    d = load(call)
    F = np.load(ROOT / f"work/cache/feat_{call:03d}.npz")
    assert np.array_equal(F["rows"], d["rows"])
    feat = F["feat"]
    C, uk, same_prev = cats(d)
    qrec_max = d["qrec"].max(1)
    sc = (d["m"] >= 100) & (d["m"] <= 140)
    nxt_same = np.r_[same_prev[1:], False]
    P(f"\n==================== call {call:03d} ({len(d['rows'])} rebuilt rows) ====================")
    for uname, (w7, b7, col) in UNITS.items():
        nz = np.flatnonzero(w7)
        z = feat[:, nz].astype(np.float64) @ w7[nz] + b7
        h = np.maximum(z, 0)
        P(f"\n--- {uname}: {len(nz)} nonzero W7 entries, bias {b7:+.4f}; fires (h>0) in {int((h > 0).sum())} rows")
        P("  firing rate by phase, DD regimes (recorded Qmax > 20 = HIGH):")
        for rn, rm in (("HIGH", qrec_max > 20), ("LOW ", qrec_max <= 20)):
            P("    " + rn + "  " + "  ".join(f"{k} {(h[C[k] & rm] > 0).mean():.3f} (n{int((C[k] & rm).sum())})"
                                         for k in ("G", "U", "D", "LAND", "FG", "UP1_4")))
        P("  firing rate, scroll column m 100-140, regimes LOW<=5 / MID 5-50 / HIGH>50 (recorded Q):")
        for rn, lo, hi in (("HIGH", 50, 1e9), ("MID ", 5, 50), ("LOW ", -1e9, 5)):
            rm = sc & (qrec_max > lo) & (qrec_max <= hi)
            P("    " + rn + "  " + "  ".join(f"{k} {(h[C[k] & rm] > 0).mean():.2f} ({int((C[k] & rm).sum())})"
                                         for k in ("LAND", "FG", "UP1_4", "UP5p", "G3p", "DOWNmid")))
        P("  by ascent index k (all rows, m>0): " + " ".join(
            f"k{k} {(h[(uk == k) & (d['m'] > 0)] > 0).mean():.3f}" for k in range(1, 7)))
        # where it matters: rows where try1 picks an A-action while A is held
        aa = HAS_A[d["a_ref"]] & d["prevA"]
        P("  rows where try1 picks an A-action with A held: firing in LAND {:.3f} (n{}), FG {:.3f} (n{}), "
          "UP1-4 {:.3f} (n{}), G3+ {:.3f} (n{})".format(
              (h[aa & C["LAND"]] > 0).mean(), int((aa & C["LAND"]).sum()), (h[aa & C["FG"]] > 0).mean(),
              int((aa & C["FG"]).sum()), (h[aa & C["UP1_4"]] > 0).mean(), int((aa & C["UP1_4"]).sum()),
              (h[aa & C["G3p"]] > 0).mean(), int((aa & C["G3p"]).sum())))
        P(f"  firing at pipe bases (|x - {list(PIPES)}| <= 6): {(h[d['atbase']] > 0).mean():.3f} "
          f"(n{int(d['atbase'].sum())}); elsewhere {(h[~d['atbase']] > 0).mean():.3f}")
        # W9 column on top of try1
        qn = d["q_ref"] + h[:, None] * col[None, :]
        an = qn.argmax(1)
        ao = d["a_ref"]
        ch = an != ao
        twin = np.array([TWIN.get(int(a), -1) for a in ao]) == an
        P(f"  W9 column on top of try1: {int(ch.sum())} argmax changes (A->twin {int((ch & twin).sum())}, other "
          f"{int((ch & ~twin).sum())}); by try1 regime LOW {int((ch & (d['reg'] == 'LOW')).sum())} MID "
          f"{int((ch & (d['reg'] == 'MID')).sum())} HIGH {int((ch & (d['reg'] == 'HIGH')).sum())}")
        P(f"    at pipe bases {int((ch & d['atbase']).sum())} (R+A+B->L {int((ch & d['atbase'] & (ao == 4) & (an == 6)).sum())});"
          f" all R+A+B->L {int((ch & (ao == 4) & (an == 6)).sum())}")
        held_land = C["LAND"] & d["prevA"] & HAS_A[ao]
        rel = held_land & ~HAS_A[an]
        # next decision (first ground row after the landing): A-action under the edited net?
        nxt_press = 0
        for j in np.flatnonzero(rel):
            if nxt_same[j] and HAS_A[an[j + 1]]:
                nxt_press += 1
        P(f"    LAND rows with A held and an A-choice: {int(held_land.sum())}; released {int(rel.sum())}; next row "
          f"chooses A (a fresh press) in {nxt_press}")
        cut = C["UP1_4"] & HAS_A[ao] & ~HAS_A[an]
        P(f"    ascent decisions 1-4 cut (A-choice -> non-A): {int(cut.sum())} of {int((C['UP1_4'] & HAS_A[ao]).sum())} "
          f"(k1 {int((cut & (uk == 1)).sum())}, k2 {int((cut & (uk == 2)).sum())}, k3 {int((cut & (uk == 3)).sum())}, "
          f"k4 {int((cut & (uk == 4)).sum())})")
        np.savez(HERE / f"s2_{uname.split()[0]}_c{call}.npz", z=z, an=an, ch=ch)
    # spot check: the call-001 pipe-3 base landings
    if call == 1:
        w7, b7, _ = UNITS["U116 (landing-detector)"]
        nz = np.flatnonzero(w7)
        P("\n  spot check, call-001 pipe-3 base landings (LAND row = last airborne decision), U116 pre-activation, "
          "U3 pre-activation, A-advantage of try1 (best A-action minus its twin):")
        w3, b3, _ = UNITS["U3 (descent-detector)"]
        nz3 = np.flatnonzero(w3)
        for e in (0, 1, 13, 19, 23):
            js = np.flatnonzero((d["ep"] == e) & C["LAND"] & (d["x"] >= 690) & (d["x"] <= 730))
            for j in js:
                z116 = float(feat[j, nz].astype(np.float64) @ w7[nz] + b7)
                z3 = float(feat[j, nz3].astype(np.float64) @ w3[nz3] + b3)
                a = int(d["a_ref"][j])
                adv = d["q_ref"][j, a] - d["q_ref"][j, TWIN[a]] if a in TWIN else float("nan")
                P(f"    ep {e:2d} pos {d['pos'][j]:3d} x {d['x'][j]:4d} feet {d['feet'][j]:.0f} m {d['m'][j]:3d}: "
                  f"z116 {z116:+.2f}  z3 {z3:+.2f}  try1 {SHORT[a]} (A-adv {adv:.2f}) prevA {int(d['prevA'][j])}")
(HERE / "s2_detectors.txt").write_text("\n".join(out), encoding="utf-8")
