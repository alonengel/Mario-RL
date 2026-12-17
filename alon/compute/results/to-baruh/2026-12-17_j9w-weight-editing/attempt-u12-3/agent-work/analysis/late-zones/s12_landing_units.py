"""Is there a hidden unit that fires on the first ground picture after a landing (where releasing A is needed) but
not on later ground pictures or in the early ascent (where pressing / holding A is needed)? Calls 000 + 001,
rows with recorded Qmax > 20 (HIGH-ish), phases from the locators (jump-phase labels for call 000, loc_001 here).
Groups: L1 = first GROUND row after >= 2 DOWN rows; L2 = second GROUND row after landing; GR = GROUND rows >= 4
after landing (or never airborne in the last 4); UP1-3 = first three UP rows after a GROUND row; D = DOWN rows.
Prints rank AUC (L1 vs GR), (L1 vs UP1-3), (DOWN vs UP1-3) and mean activations for the best units."""
import numpy as np

from lz_common import HERE, ROOT, exact_hidden, load_trace


def auc(a, b):
    """P(a > b) + 0.5 P(a == b) via ranks."""
    x = np.r_[a, b]
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    # average ranks for ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    ra = ranks[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


G = {k: [] for k in ("L1", "L2", "GR", "UP13", "D")}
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
    ep = t["episode"]
    n = len(ep)
    for r in range(4, n):
        if r not in pos_of or ep[r - 4] != ep[r] or q[pos_of[r]].max() <= 20:
            continue
        p = ph[r - 4:r + 1]
        hh = h[pos_of[r]]
        if p[4] == 0 and p[3] == 2 and p[2] == 2:
            G["L1"].append(hh)
        elif p[4] == 0 and p[3] == 0 and p[2] == 2 and p[1] == 2:
            G["L2"].append(hh)
        elif (p == 0).all():
            G["GR"].append(hh)
        elif p[4] == 1 and (p[3] == 0 or (p[3] == 1 and p[2] == 0) or (p[3] == 1 and p[2] == 1 and p[1] == 0)):
            G["UP13"].append(hh)
        elif p[4] == 2:
            G["D"].append(hh)
G = {k: np.array(v, np.float32) for k, v in G.items()}
print({k: len(v) for k, v in G.items()})
alive = np.flatnonzero(np.concatenate(list(G.values())).max(0) > 0)
res = []
for u in alive:
    res.append((u, auc(G["L1"][:, u], G["GR"][:, u]), auc(G["L1"][:, u], G["UP13"][:, u]),
                auc(G["D"][:, u], G["UP13"][:, u]), auc(G["L1"][:, u], G["L2"][:, u])))
print("\nunit  AUC(L1>GR) AUC(L1>UP1-3) AUC(D>UP1-3) AUC(L1>L2) | mean L1  L2  GR  UP1-3  D")
for u, a1, a2, a3, a4 in sorted(res, key=lambda r: -min(r[1], r[2]))[:15]:
    print(f"{u:4d}   {a1:.2f}      {a2:.2f}        {a3:.2f}       {a4:.2f}   | " +
          " ".join(f"{G[k][:, u].mean():5.1f}" for k in ("L1", "L2", "GR", "UP13", "D")))
print("\n(lowest: units more active in GR / UP than at L1)")
for u, a1, a2, a3, a4 in sorted(res, key=lambda r: max(r[1], r[2]))[:8]:
    print(f"{u:4d}   {a1:.2f}      {a2:.2f}        {a3:.2f}       {a4:.2f}   | " +
          " ".join(f"{G[k][:, u].mean():5.1f}" for k in ("L1", "L2", "GR", "UP13", "D")))
