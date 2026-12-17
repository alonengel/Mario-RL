"""Feasibility check (statistics only) for a 'one-step L release at a tall-pipe base' lever on call 001.
Base = Mario on the ground within 8 px left of the pipe-3 / pipe-4 face (x 714-724 or 890-900).
Sub-states: FG (first ground row after a descent, A held), SETTLED (>= 3rd ground row, A held), POSTREL (row after a
random non-A action at the base: A free, the policy pressed here in 24/24 stalls), POSTL (subset: the random action was
L or L+B), RISE (ascent decisions 1-4 next to the face), DESC (descending, x 700-724 / 876-900), APPR (running on the
ground 10-35 px before the face). Prints mean activations of the pipe units and try1 gaps RAB-L, RAB-LB, RAB-RB."""
import numpy as np
from syn2 import HERE, HAS_A, SHORT, load

d = load(1)
ep, x, ph, prevA, rnd, pos = d["ep"], d["x"], d["ph"], d["prevA"], d["rnd"], d["pos"]
n = len(ep)
same_prev = np.r_[False, ep[1:] == ep[:-1]] & np.r_[False, pos[1:] == pos[:-1] + 1]
gk = np.zeros(n, int)
uk = np.zeros(n, int)
for k in range(n):
    if ph[k] == 0:
        gk[k] = gk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 0 else 1
    elif ph[k] == 1:
        uk[k] = uk[k - 1] + 1 if same_prev[k] and ph[k - 1] == 1 else 1
base = ((x >= 714) & (x <= 724)) | ((x >= 890) & (x <= 900))
near = ((x >= 700) & (x <= 724)) | ((x >= 876) & (x <= 900))
appr = ((x >= 687) & (x <= 712)) | ((x >= 863) & (x <= 888))
prev_act = d["prev"]
prev_rnd = np.r_[False, rnd[:-1]] & same_prev
fg = np.zeros(n, bool)
fg[1:] = (ph[1:] == 0) & (ph[:-1] == 2) & same_prev[1:]
C = {
    "FG (A held)": base & fg & prevA,
    "SETTLED (A held)": base & (ph == 0) & (gk >= 3) & prevA,
    "POSTREL (A free)": base & (ph == 0) & ~prevA & prev_rnd,
    "POSTL (A free, after L*/LB*)": base & (ph == 0) & ~prevA & prev_rnd & np.isin(prev_act, [6, 8]),
    "RISE k1-4": base & (uk >= 1) & (uk <= 4),
    "DESC": near & (ph == 2),
    "APPR ground": appr & (ph == 0) & (d["reg"] != "LOW"),
}
U = [349, 367, 322, 432, 379, 463, 137, 244, 335, 129, 382, 26, 148, 446, 447, 153]
h = d["h"]
q = d["q_ref"]
out = []
out.append("state                        n   " + " ".join(f"u{u:<5d}" for u in U) + "  RAB-L  RAB-LB RAB-RB  try1 argmax")
for k, s in C.items():
    if s.sum() == 0:
        continue
    acts = np.bincount(d["a_ref"][s], minlength=12)
    top = ", ".join(f"{SHORT[a]} {acts[a]}" for a in np.argsort(-acts)[:3] if acts[a])
    out.append(f"{k:28s} {int(s.sum()):3d} " + " ".join(f"{h[s, u].mean():6.1f}" for u in U)
               + f"  {np.median(q[s, 4] - q[s, 6]):5.2f}  {np.median(q[s, 4] - q[s, 8]):5.2f}  {np.median(q[s, 4] - q[s, 3]):5.2f}  {top}")
out.append("")
out.append("per-unit ranges (p10-p90) in the key states:")
for u in U:
    out.append(f"  u{u:<4d} " + "  ".join(
        f"{k.split()[0]} {np.percentile(h[s, u], 10):5.1f}-{np.percentile(h[s, u], 90):5.1f}" for k, s in C.items() if s.sum()))
# rows of the POSTL subset with their predecessor
out.append("")
out.append("post-L rows (row after a random L/LB at the base) vs the settled row before it:")
for j in np.flatnonzero(C["POSTL (A free, after L*/LB*)"]):
    i = j - 2  # settled row before the random action
    out.append(f"  ep {ep[j]:2d} pos {pos[j]:3d} x {x[j]:4d}: prev {SHORT[prev_act[j]]}*  "
               + " ".join(f"u{u} {h[i, u]:5.1f}->{h[j, u]:5.1f}" for u in (463, 432, 367, 349, 379, 137, 335))
               + f" | try1 {SHORT[d['a_ref'][j]]} RAB-L {q[j, 4] - q[j, 6]:.2f}")
txt = "\n".join(out)
print(txt)
(HERE / "s4_base.txt").write_text(txt, encoding="utf-8")
