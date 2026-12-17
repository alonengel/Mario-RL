"""Policy noop decisions in calls 000/001: runner-up action, gap, phase (call 000), previous action, x region."""
import numpy as np

from common import NAMES, ROOT, load_trace

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
PH = {0: "G", 1: "U", 2: "D", 3: "apx", 4: "?"}
for call in (0, 1):
    t, _ = load_trace(call)
    q, act, rnd, ep, x = t["q"], t["action"], t["random"], t["episode"], t["x_before"]
    phase = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"] if call == 0 else None
    qmax = q.max(1)
    sel = np.flatnonzero((act == 0) & ~rnd & (qmax > 20))
    print(f"=== call {call}: {len(sel)} policy noop decisions with Qmax > 20")
    second = np.argsort(-q[sel], 1)[:, 1]
    gaps = q[sel, 0] - q[sel, second]
    hist = np.bincount(second, minlength=12)
    print("  runner-up:", {NAMES[a]: int(hist[a]) for a in np.argsort(-hist) if hist[a]})
    print("  gap to runner-up: p25 %.2f median %.2f p75 %.2f" % tuple(np.percentile(gaps, [25, 50, 75])))
    gap_rb = q[sel, 0] - q[sel, 3]
    print("  gap noop - R+B: p10 %.2f p25 %.2f median %.2f p75 %.2f p90 %.2f" % tuple(np.percentile(gap_rb, [10, 25, 50, 75, 90])))
    prevA = np.array([HAS_A[act[r - 1]] if r > 0 and ep[r - 1] == ep[r] else False for r in sel])
    print(f"  previous action held A: {prevA.mean():.2f}")
    if phase is not None:
        ph = phase[sel]
        print("  phase:", {PH[k]: int((ph == k).sum()) for k in range(5) if (ph == k).any()})
        for k in (0, 1, 2):
            m = ph == k
            if m.any():
                print(f"    {PH[k]}: prevA {prevA[m].mean():.2f}, noop-R+B median {np.median(gap_rb[m]):.2f}")
    xb = np.histogram(x[sel], bins=[0, 200, 400, 600, 700, 900, 1100, 1300, 1600, 3200])[0]
    print("  x histogram:", xb.tolist())
