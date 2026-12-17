"""Left steering in the pair approach (x 1440-1530), calls 0-5, judged with the step-4 network (try4) on the recorded
observations. For every non-random row where try4's greedy action is a Left action: state, A held before, dc1, the left
lead (best Left Q - best non-Left Q), the replacement a Left veto would pick (best non-Left action) and whether it holds A,
the recorded action, and the handle units 228 / 421 / 486 (pre-activations).
Then, per handle unit (and the best few units of a full scan): the share of these pair-Left rows above the unit's
maximum over (a) all greedy-Left rows outside x 1424-1545 and (b) the pipe-2 apex rows (x 596-640, feet <= 50, airborne).
Output: out_q11_left.txt"""
import numpy as np

from q00_lib import HERE, load, SH, HA, HL, llead, vstate, CALLS

lines = []
PR, OUTL, APX = [], [], []
info = []
for call in CALLS:
    d = load(call)
    q4 = d["Q4"].astype(np.float64)
    g4 = q4.argmax(1)
    ll = llead(q4)
    x = d["x_before"]
    rnd = d["random"]
    pre = d["pre4"]
    ft = d["s_mario_row_bottom"]
    gl = HL[g4] & ~rnd
    pair = gl & (x >= 1440) & (x <= 1530)
    out = gl & ((x < 1424) | (x > 1545))
    apx = (x >= 596) & (x <= 640) & (ft >= 0) & (ft <= 50) & ~d["s_on_ground"].astype(bool) & ~rnd
    PR.append(pre[pair]); OUTL.append(pre[out]); APX.append(pre[apx])
    for k in np.flatnonzero(pair):
        qn = q4[k].copy()
        qn[HL] = -1e9
        rep = int(qn.argmax())
        info.append(f"c{call} e{d['episode'][k]:2d} s{d['step'][k]:3d} x{x[k]:5d} {vstate(d, k)} ft{ft[k]:3d} "
                    f"Ap{d['s_a_held_prev'][k]:2d} dc1 {d['dc1'][k]:6.1f} | try4 {SH[g4[k]]:>3s} lead {ll[k]:+5.2f} -> veto "
                    f"picks {SH[rep]:>3s}{' (A held)' if HA[rep] else ''} | rec {SH[d['action'][k]]} | 228 {pre[k, 228]:5.1f} "
                    f"421 {pre[k, 421]:5.1f} 486 {pre[k, 486]:5.1f} | max x {d['ep_max'][k]}")
PR, OUTL, APX = (np.concatenate(v) for v in (PR, OUTL, APX))
lines.append(f"try4-greedy Left rows in the pair approach (x 1440-1530), non-random: {len(PR)}")
lines += info
lines.append(f"\ngreedy-Left rows outside x 1424-1545: {len(OUTL)}; pipe-2 apex rows: {len(APX)}")
mo, ma = OUTL.max(0), APX.max(0)
cov_o = (PR > mo[None, :]).sum(0)
cov_a = (PR > ma[None, :]).sum(0)
lines.append("unit | pair-Left min / median / max | max over Left rows elsewhere | max over pipe-2 apex rows | "
             "pair-Left rows above (elsewhere) / above (apex)")
for u in [228, 421, 486] + [int(v) for v in np.argsort(-cov_o)[:8] if v not in (228, 421, 486)]:
    lines.append(f"{u:4d} | {PR[:, u].min():6.1f} {np.median(PR[:, u]):6.1f} {PR[:, u].max():6.1f} | {mo[u]:6.1f} | "
                 f"{ma[u]:6.1f} | {cov_o[u]}/{len(PR)} / {cov_a[u]}/{len(PR)}")
(HERE / "out_q11_left.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
