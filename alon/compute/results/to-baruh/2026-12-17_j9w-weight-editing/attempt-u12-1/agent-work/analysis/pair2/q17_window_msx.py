"""Unit 122 at the take-off window versus Mario's screen x (camera lag), all arrivals of calls 0-5.
Window decision = ground row (on_ground or feet 70-74 not rising) with A released before, dc1 in [30, 48], x 1486-1510.
Per arrival: msx, the window decision(s) with dc1, pre122, try4 greedy and the gap to A; then the rank correlation
between msx and pre122 over these rows (Spearman, numpy ranks) and pre122 by msx group.
Also the first decision at which try4's A vote would start the jump on the recorded approach (dc1 there).
Output: out_q17_window_msx.txt"""
import numpy as np

from q00_lib import HERE, load, SH, HA, CALLS

lines = ["call ep | msx | window decisions: x dc1 pre122 try4 (gap to A) | try4 first ground A press: x dc1"]
R = []
for call in CALLS:
    d = load(call)
    q = d["Q4"].astype(np.float64)
    g = q.argmax(1)
    ft = d["s_mario_row_bottom"]
    asc = d["s_ascending"].astype(bool)
    gnd = d["s_on_ground"].astype(bool) | ((ft >= 70) & (ft <= 74) & ~asc)
    x = d["x_before"]
    for ep in range(30):
        if d["res"]["episodes"][ep]["max_x"] < 1440:
            continue
        m = np.flatnonzero(d["episode"] == ep)
        msxm = m[(x[m] >= 1400) & (x[m] <= 1440)]
        if not len(msxm):
            continue
        msx = int(np.median(d["s_mario_screen_x"][msxm]))
        w = [k for k in m if gnd[k] and d["s_a_held_prev"][k] == 0 and 30 <= d["dc1"][k] <= 48 and 1486 <= x[k] <= 1510
             and not d["random"][k]]
        first = [k for k in m if gnd[k] and d["s_a_held_prev"][k] == 0 and HA[g[k]] and 1440 <= x[k] <= 1530
                 and not d["random"][k]]
        ws = "; ".join(f"{x[k]} dc{d['dc1'][k]:.0f} p{d['pre4'][k, 122]:+.1f} {SH[g[k]]} ({q[k, g[k]] - q[k, 5]:.2f})" for k in w)
        fs = f"{x[first[0]]} dc{d['dc1'][first[0]]:.0f}" if first else "-"
        lines.append(f"c{call} e{ep:2d} | {msx} | {ws or '-'} | {fs}")
        for k in w:
            R.append((msx, float(d["pre4"][k, 122]), float(d["dc1"][k])))
R = np.array(R)


def ranks(v):
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    return r


rs = np.corrcoef(ranks(R[:, 0]), ranks(R[:, 1]))[0, 1]
lines.append(f"\n{len(R)} window rows; Spearman rank correlation msx vs pre122: {rs:+.2f}")
for lo, hi in ((110, 121), (121, 127), (127, 131), (131, 140)):
    mm = (R[:, 0] >= lo) & (R[:, 0] < hi)
    if mm.any():
        lines.append(f"  msx {lo}-{hi - 1}: n {mm.sum():2d}, pre122 median {np.median(R[mm, 1]):+6.1f} (min {R[mm, 1].min():+.1f}, "
                     f"max {R[mm, 1].max():+.1f}); rows with pre122 > 0: {(R[mm, 1] > 0).sum()}; dc1 median {np.median(R[mm, 2]):.0f}")
(HERE / "out_q17_window_msx.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
