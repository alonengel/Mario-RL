"""Unit 10 target robustness under the c05 probes (HUD swap, scene shifts, frame tricks) for threshold T = 12 (try2) and
T = 11, using the saved pre139 and try2 Q of probe_results.npz: Q_T = Q_try2 + 2.0 * (relu(pre139 - T) - relu(pre139 - 12))
on R+B. Target rows = the recorded first-Goomba rows where unit 10 releases A (ep 11 s34/s35, ep 16 s46).
Usage: python work/analysis/critic/c22_probe_t4.py"""
import numpy as np

from crlib import HERE, HA, SH

r = dict(np.load(HERE / "probe_results.npz"))
COLS = [0, 1, 2, 7, 10, 153, 367, 189, 37, 139]
c139 = COLS.index(139)
x = r["m_x_before"]
probes = sorted({k[4:] for k in r if k.startswith("pre_")})
tgt = np.flatnonzero((x >= 235) & (x < 275) & (r["pre0"][:, c139] > 12) & ~r["m_random"].astype(bool))
print("target rows:", [(int(r['m_call'][i]), int(r['m_episode'][i]), int(r['m_step'][i]), round(float(r['pre0'][i, c139]), 2))
                       for i in tgt])


def q_T(q, pre139, T):
    out = q.copy()
    out[:, 3] += 2.0 * (np.maximum(pre139 - T, 0) - np.maximum(pre139 - 12, 0))
    return out


for T in (12.0, 11.0, 10.0):
    line = f"T {T}: "
    tot_k, tot_n = 0, 0
    for p in ["0"] + probes:
        q = r["q0"] if p == "0" else r[f"q_{p}"]
        pre = r["pre0"] if p == "0" else r[f"pre_{p}"]
        qq = q_T(q[tgt], pre[tgt, c139], T)
        kept = (~HA[qq.argmax(1)]).sum()
        if p != "0":
            tot_k += kept
            tot_n += len(tgt)
        if p in ("0", "hud0", "hud1", "hud2", "scene-0.33", "scene+0.33", "whole-1", "whole+1", "swap01", "dup1"):
            line += f"{p}:{kept}/{len(tgt)} "
    print(line + f"| all probes: {tot_k}/{tot_n}")
