"""Unit 4 (E4 = relu(pre230 - 31) -> L, L+A, L+B, L+A+B -2.0) in calls 0-4:
1. where it is active: min / max x of active rows, the largest pre230 before x 736 (pipe 3) per call and where;
2. braking removal in the descent behind pipe 3 (x 736-898, airborne): rows where try2 (the step-2 network on the same
   observation) is greedy-Left, and which step-3 edit removes the Left: E122 alone suffices, E4 alone suffices, both
   needed jointly, or neither (try3 still Left); same for x 898-1000 (pipe-4 crossing and descent);
3. every row where E4 turns an A-holding Left action into a non-A action while ascending (a possible jump cut), with
   the decisions since the last jump start.
Usage: python work/analysis/critic2/k10_e4.py"""
import numpy as np

from k00_lib import load, nets, SH, HA, HL, state_str, ZNAMES

W = nets(["try2", "try3"])
W3 = W["try3"]["9.weight"].astype(np.float64)
for call in range(5):
    d = load(call)
    pre = d["pre3"].astype(np.float64)
    h = np.maximum(pre, 0)
    q3 = d["Q_try3"].astype(np.float64)
    q2 = d["Q_try2"].astype(np.float64)
    g3, g2 = q3.argmax(1), q2.argmax(1)
    t122 = np.zeros_like(q3)
    t122[:, 5] = 0.6 * h[:, 122]
    t10 = np.zeros_like(q3)
    t10[:, 3] = 8.0 * h[:, 10]
    t4 = h[:, [4]] * W3[:, 4][None, :]
    x = d["x_before"]
    act = h[:, 4] > 0
    pre_lo = x < 736
    k = np.argmax(np.where(pre_lo, pre[:, 230], -1e9))
    print(f"\n===== call {call}: unit 4 active on {act.sum()} rows, x {x[act].min() if act.any() else -1}-"
          f"{x[act].max() if act.any() else -1}; max pre230 at x < 736: {pre[k,230]:.2f} "
          f"(e{d['episode'][k]} s{d['step'][k]} x{x[k]} {state_str(d, k)}); rows at x < 736 with pre230 > 29: "
          f"{int((pre_lo & (pre[:, 230] > 29)).sum())}")
    nr = ~d["random"]
    for lo, hi, nm in ((736, 898, "gap 3-4 (736-898)"), (898, 1000, "pipe 4 (898-1000)")):
        sel = nr & (x >= lo) & (x < hi) & d["airborne"].astype(bool) & HL[g2]
        g_122 = (q2 + t122 + t10).argmax(1)
        g_4 = (q2 + t4 + t10).argmax(1)
        c = {"E122 alone": 0, "E4 alone": 0, "either": 0, "joint only": 0, "kept Left": 0}
        for i in np.flatnonzero(sel):
            if HL[g3[i]]:
                c["kept Left"] += 1
                continue
            a, b = not HL[g_122[i]], not HL[g_4[i]]
            c["either" if a and b else "E122 alone" if a else "E4 alone" if b else "joint only"] += 1
        print(f"   {nm}: try2 greedy-Left airborne rows {sel.sum()}: {c}")
    # E4 jump cuts: A-holding Left -> non-A while ascending
    gm4 = (q3 - t4).argmax(1)
    cut = nr & (gm4 != g3) & HA[gm4] & ~HA[g3] & d["ascending"].astype(bool)
    for i in np.flatnonzero(cut):
        e, s = d["episode"][i], d["step"][i]
        m = np.flatnonzero((d["episode"] == e) & (d["step"] <= s) & d["jump_start"].astype(bool))
        k_since = s - d["step"][m[-1]] if len(m) else -1
        print(f"   E4 A-release while ascending: e{e} s{s} x{x[i]} ft{d['mario_row_bottom'][i]} "
              f"{SH[gm4[i]]}->{SH[g3[i]]} h4 {h[i,4]:.2f}; decisions since the last jump start {k_since} "
              f"(rec {SH[d['action'][i]]})")
