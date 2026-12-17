"""Decision 2 of a jump: after a ground press (A free before, A-action now, phase G) what does the policy choose next
(hold = A-action, cut = non-A)? Policy rows only (random actions excluded at the press+1 row). Calls 000 + 001.
Lists the cuts with x and margins, then contrasts unit activations between cut and hold rows (HIGH regime)."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, load_weights

w = load_weights(ROOT / "log/calls/001/weights.npz")
W9 = w["9.weight"].astype(np.float64)
recs = []
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, q = exact_hidden(1)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    pos_of = {r: j for j, r in enumerate(rows)}
    ep, act, rnd, x = t["episode"], t["action"], t["random"], t["x_before"]
    for r in range(1, len(ep) - 1):
        if ep[r - 1] != ep[r] or ep[r + 1] != ep[r]:
            continue
        if HAS_A[act[r - 1]] or not HAS_A[act[r]] or ph[r] != 0:
            continue
        n = r + 1
        if rnd[n] or n not in pos_of or ph[n] != 1:
            continue
        j = pos_of[n]
        qq = q[j]
        bestA = qq[HAS_A].max(); bestN = qq[~HAS_A].max()
        recs.append(dict(call=call, ep=int(ep[r]), x=int(x[r]), act=SHORT[act[r]], nxt=SHORT[act[n]], cut=not HAS_A[act[n]],
                         adv=float(bestA - bestN), qmax=float(qq.max()), h=h[j].astype(np.float64)))
print("ground presses followed by a rising policy row:", len(recs))
hi = [r for r in recs if r["qmax"] > 50]
print("HIGH (Qmax>50):", len(hi), " cuts:", sum(r["cut"] for r in hi))
print("\ncuts at decision 2 (HIGH):")
for r in sorted(hi, key=lambda r: r["x"]):
    if r["cut"]:
        print(f"  c{r['call']} e{r['ep']:2d} press x {r['x']:4d} {r['act']:4s} -> {r['nxt']:4s} A-adv {r['adv']:+.2f} Qmax {r['qmax']:.0f}")
print("\nholds with A-adv < 1.5 (HIGH, near-cuts):")
for r in sorted(hi, key=lambda r: r["x"]):
    if not r["cut"] and r["adv"] < 1.5:
        print(f"  c{r['call']} e{r['ep']:2d} press x {r['x']:4d} {r['act']:4s} -> {r['nxt']:4s} A-adv {r['adv']:+.2f} Qmax {r['qmax']:.0f}")
H = np.array([r["h"] for r in hi]); C = np.array([r["cut"] for r in hi])
print(f"\nunit means at decision 2, cut (n={C.sum()}) vs hold (n={(~C).sum()}), largest differences:")
d = H[C].mean(0) - H[~C].mean(0)
for u in np.argsort(-np.abs(d))[:12]:
    cen = W9[:, u] - W9[:, u].mean()
    print(f"  u{u:<4d} cut {H[C, u].mean():5.1f} hold {H[~C, u].mean():5.1f}  (centred W9 RAB {cen[4]:+.2f} RA {cen[2]:+.2f} RB {cen[3]:+.2f})")
