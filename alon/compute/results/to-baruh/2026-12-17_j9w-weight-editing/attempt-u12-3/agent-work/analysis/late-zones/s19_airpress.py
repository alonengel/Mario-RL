"""Fresh A presses while airborne (previous action without A, chosen action with A, phase U/D/APEX) versus fresh
presses on the ground, calls 000 + 001, policy rows with Qmax > 20. Which action makes them, what is the runner-up
(best non-A action) and its gap? Also: after an air press, is A still held at the landing?"""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace

stats = {"air": [], "ground": []}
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
    ep, act, rnd = t["episode"], t["action"], t["random"]
    for r in range(1, len(ep)):
        if ep[r - 1] != ep[r] or rnd[r] or r not in pos_of:
            continue
        if HAS_A[act[r - 1]] or not HAS_A[act[r]]:
            continue
        j = pos_of[r]
        qq = q[j]
        if qq.max() <= 20:
            continue
        nonA = np.flatnonzero(~HAS_A)
        b = nonA[np.argmax(qq[nonA])]
        rec = (SHORT[act[r]], SHORT[b], float(qq[act[r]] - qq[b]), int(ph[r]), int(t["x_before"][r]))
        if ph[r] in (1, 2, 3):
            stats["air"].append(rec)
        elif ph[r] == 0:
            stats["ground"].append(rec)
for k, v in stats.items():
    acts = [a for a, _, _, _, _ in v]
    gaps = np.array([g for _, _, g, _, _ in v])
    phs = np.array([p for _, _, _, p, _ in v])
    print(f"\n{k} presses (Qmax > 20): {len(v)}; by action: {dict(zip(*np.unique(acts, return_counts=True)))}")
    if k == "air":
        print("  by phase U/D/APEX:", int((phs == 1).sum()), int((phs == 2).sum()), int((phs == 3).sum()))
    print(f"  gap to best non-A: median {np.median(gaps):.2f}, p25 {np.percentile(gaps, 25):.2f}, frac < 0.5: {(gaps < 0.5).mean():.2f}, frac < 1: {(gaps < 1).mean():.2f}")
    for a in ("A", "LA", "RAB", "RA", "LAB"):
        s = np.array([x == a for x in acts])
        if s.any():
            print(f"   {a:4s}: n {s.sum():3d}, median gap {np.median(gaps[s]):.2f}, runner-ups "
                  + str(dict(zip(*np.unique([b for (x, b, _, _, _) in v if x == a], return_counts=True)))))
