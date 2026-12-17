"""Offline effect of the hand-built landing unit LD (s18) with its release column, on the rebuilt rows of call 000
(exact hidden/Q of base.npz) and call 001 (recorded Q of the step-1 network). The unit is dead in both recorded runs,
so Q_new = Q_old + h_LD * w9_col exactly (h from the cached conv features). No game play; argmax changes on recorded
states only (games would diverge after the first change).  Writes s19_eval_release.txt."""
import numpy as np
from ld_common import load, categories, positions, levels, HAS_A, NAMES, HERE

U = np.load(HERE / "ld_unit.npz")
w7 = U["w7_row"].astype(np.float64)
b7 = float(U["b7"])
col = U["w9_col"].astype(np.float64)
nz = np.flatnonzero(w7)
lines = []


def out(s=""):
    lines.append(s)
    print(s)


RN = ["LOW", "MID", "HIGH"]
for call in (0, 1):
    d = load(hidden=True, call=call)
    C = categories(d)
    P = positions(d)
    L = levels(d)
    h = np.maximum(0.0, d["F"][:, nz].astype(np.float64) @ w7[nz] + b7)
    Q0 = d["Q"]
    Q1 = Q0 + h[:, None] * col[None, :]
    a0 = Q0.argmax(1)
    a1 = Q1.argmax(1)
    ch = a0 != a1
    rel = ch & HAS_A[a0] & ~HAS_A[a1]           # A-choice turned into a non-A choice
    add = ch & ~HAS_A[a0] & HAS_A[a1]
    reg = d["reg"]
    out(f"\n################ call {call:03d}: rows {len(h)}; unit fires in {(h > 0).sum()} rows ({(h > 0).mean():.1%}); "
        f"argmax changes {ch.sum()} (A->non-A {rel.sum()}, non-A->A {add.sum()}, other {(ch & ~rel & ~add).sum()})")
    out(" firing fraction (h>0) / mean h when firing / argmax changed, by category (all regimes):")
    for pn in ["SC", "LEFT", "EDGE"]:
        for ln in ["GND", "ELEV"]:
            bb = P[pn] & L[ln]
            if bb.sum() == 0:
                continue
            out(f"  {pn}-{ln}: " + " ".join(
                f"{k}:{(h[C[k] & bb] > 0).mean():.2f}/{h[C[k] & bb & (h > 0)].mean() if (C[k] & bb & (h > 0)).any() else 0:.2f}/"
                f"{int(ch[C[k] & bb].sum())}(n{int((C[k] & bb).sum())})" for k in ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]
                if (C[k] & bb).sum()))
    out(" by regime (all positions/levels): firing fraction / A->twin releases among A-choices")
    for rg in range(3):
        rr = reg == rg
        out(f"  {RN[rg]:4s}: " + " ".join(
            f"{k}:{(h[C[k] & rr] > 0).mean() if (C[k] & rr).sum() else 0:.2f}/{int(rel[C[k] & rr].sum())}of{int((C[k] & rr & HAS_A[a0]).sum())}"
            for k in ["LAND", "FG", "G2", "DOWNmid", "UP1-4", "UP5+", "G3+"]))
    # ascent cuts
    out(" ascent decisions with an A-choice turned into non-A (jump cut), by ascent index k:")
    out("   " + " ".join(f"k{k}:{int(rel[(d['uk'] == k)].sum())}of{int(((d['uk'] == k) & HAS_A[a0]).sum())}" for k in range(1, 9)))
    # landing releases and the next decision
    ep = d["ep"]
    li = np.flatnonzero(C["LAND"])
    held = li[HAS_A[a0[li]]]
    released = held[~HAS_A[a1[held]]]
    out(f" LAND rows: {len(li)}; with an A-choice (A held into the touchdown) {len(held)}; released by LD {len(released)}")
    nxt_ok = [i + 1 < len(ep) and ep[i + 1] == ep[i] for i in released]
    nxt = np.array([i + 1 for i, ok in zip(released, nxt_ok) if ok])
    if len(nxt):
        pressA = HAS_A[a1[nxt]]
        out(f"   next decision (first ground row) after a released LAND: new argmax has A in {int(pressA.sum())} of {len(nxt)} "
            f"(old argmax had A in {int(HAS_A[a0[nxt]].sum())}); unit firing there in {int((h[nxt] > 0).sum())}")
        out("   detail: " + " ".join(f"e{ep[i]}:x{d['x'][i]}:{NAMES[a0[i]]}>{NAMES[a1[i]]}|{NAMES[a1[i + 1]]}" for i in released[:30]))
    # FG rows: suppressed fresh presses (previous decision without A, old choice A, new non-A)
    fi = np.flatnonzero(C["FG"])
    prevA = np.array([HAS_A[p] if p >= 0 else False for p in d["prev"]])
    sup = fi[~prevA[fi] & HAS_A[a0[fi]] & ~HAS_A[a1[fi]]]
    relfg = fi[prevA[fi] & HAS_A[a0[fi]] & ~HAS_A[a1[fi]]]
    out(f" FG rows: {len(fi)}; held A released {len(relfg)}; fresh press suppressed {len(sup)}")
    # G3+ rows
    gi = np.flatnonzero(C["G3+"])
    out(f" G3+ rows: {len(gi)}; changed {int(ch[gi].sum())}: held-A released {int((rel[gi] & prevA[gi]).sum())}, "
        f"fresh press suppressed {int((rel[gi] & ~prevA[gi]).sum())}, other {int((ch[gi] & ~rel[gi]).sum())}")
    # where do the changes happen (x zones)
    zones = [(0, 400), (400, 560), (560, 650), (650, 780), (780, 940), (940, 1200), (1200, 4000)]
    out(" changes by x zone (phase letters of changed rows: L land, F first ground, G ground, U up, D down):")
    for a, b in zones:
        m = ch & (d["x"] >= a) & (d["x"] < b)
        if m.sum() == 0:
            continue
        lab = np.where(d["land"], "L", np.where(d["fg"], "F", np.array(list("GUDA?"))[d["ph"]]))
        u, cnt = np.unique(lab[m], return_counts=True)
        out(f"  x {a}-{b}: {int(m.sum())} changes ({', '.join(f'{x}:{y}' for x, y in zip(u, cnt))}); rows {int(((d['x'] >= a) & (d['x'] < b)).sum())}")
(HERE / "s19_eval_release.txt").write_text("\n".join(lines), encoding="utf-8")
