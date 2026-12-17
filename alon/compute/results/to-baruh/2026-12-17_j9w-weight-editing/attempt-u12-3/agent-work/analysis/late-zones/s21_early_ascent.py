"""Is 'early ascent' (the first rising picture after a ground take-off, where A is necessarily held) marked by any
hidden unit? Calls 000 + 001, Qmax > 20. Groups: EA = first UP row after a GROUND row whose action was a fresh press;
GR = GROUND rows; D = DOWN rows; UL = UP rows >= 3 decisions after the take-off. Rank AUC of EA vs each group."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, load_weights
from s12_landing_units import auc

w = load_weights(ROOT / "log/calls/001/weights.npz")
W9 = w["9.weight"].astype(np.float64)
G = {k: [] for k in ("EA", "GR", "D", "UL")}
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
    ep, act = t["episode"], t["action"]
    for r in range(3, len(ep)):
        if r not in pos_of or ep[r - 3] != ep[r] or q[pos_of[r]].max() <= 20:
            continue
        hh = h[pos_of[r]]
        if ph[r] == 1 and ph[r - 1] == 0 and HAS_A[act[r - 1]] and not HAS_A[act[r - 2]]:
            G["EA"].append(hh)
        elif ph[r] == 0:
            G["GR"].append(hh)
        elif ph[r] == 2:
            G["D"].append(hh)
        elif ph[r] == 1 and ph[r - 1] == 1 and ph[r - 2] == 1:
            G["UL"].append(hh)
G = {k: np.array(v, np.float32) for k, v in G.items()}
print({k: len(v) for k, v in G.items()})
alive = np.flatnonzero(np.concatenate(list(G.values())).max(0) > 0)
res = [(u, auc(G["EA"][:, u], G["GR"][:, u]), auc(G["EA"][:, u], G["D"][:, u]), auc(G["EA"][:, u], G["UL"][:, u]))
       for u in alive]
print("unit  AUC(EA>GR) AUC(EA>D) AUC(EA>UL) | mean EA GR D UL | centred W9 RAB RA RB")
for u, a1, a2, a3 in sorted(res, key=lambda r: -min(r[1], r[2]))[:12]:
    c = W9[:, u] - W9[:, u].mean()
    print(f"{u:4d}   {a1:.2f}      {a2:.2f}      {a3:.2f}    | " + " ".join(f"{G[k][:, u].mean():5.1f}" for k in ("EA", "GR", "D", "UL"))
          + f" | {c[4]:+.2f} {c[2]:+.2f} {c[3]:+.2f}")
