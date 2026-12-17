"""Where are 'up' (11) and 'down' (10) the greedy choice in calls 000 and 001, and what would replace them?
By regime (Qmax), phase and A state (previous action had A). 'Runner-up' = best of the other 11 actions."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace

for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, q = exact_hidden(1)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    ep = t["episode"]
    prevA = np.array([r > 0 and ep[r - 1] == ep[r] and HAS_A[t["action"][r - 1]] for r in rows])
    am = q.argmax(1)
    qm = q.max(1)
    for act in (11, 10):
        s = am == act
        q2 = q.copy(); q2[:, act] = -1e9
        ru = q2.argmax(1)
        gap = qm - q2.max(1)
        print(f"\n=== call {call}: greedy {SHORT[act]} in {int(s.sum())} rows")
        for reg, rm in (("LOW<=5", qm <= 5), ("MID", (qm > 5) & (qm <= 50)), ("HIGH>50", qm > 50)):
            ss = s & rm
            if not ss.any():
                continue
            print(f"  {reg}: {int(ss.sum())} rows; phase G/U/D/A/?: {np.bincount(ph[rows][ss], minlength=5).tolist()}; "
                  f"A held before: {int(prevA[ss].sum())}; runner-up has A: {int(HAS_A[ru[ss]].sum())}; "
                  f"median gap {np.median(gap[ss]):.2f}")
            # break down: A held & rising (a cut), A held & ground (a useful release), etc.
            for name, cond in (("UP & A held (cut)", (ph[rows] == 1) & prevA), ("G & A held (release)", (ph[rows] == 0) & prevA),
                               ("D & A held", (ph[rows] == 2) & prevA), ("A free", ~prevA)):
                c = ss & cond
                if c.any():
                    print(f"     {name:22s} {int(c.sum()):4d}  runner-up: " +
                          ", ".join(f"{SHORT[a]} {int((ru[c] == a).sum())}" for a in np.argsort(-np.bincount(ru[c], minlength=12))[:4]
                                    if (ru[c] == a).sum()))
