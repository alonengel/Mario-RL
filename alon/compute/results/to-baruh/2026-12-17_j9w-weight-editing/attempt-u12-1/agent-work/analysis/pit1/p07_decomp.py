"""Decomposition of Q[A] - Q[B] into unit contributions h_u * (W9[A,u] - W9[B,u]) (step-3 network), averaged over
row groups, to see what drives the hop at the pipe-4 landing.

Groups (step-3 cache; all calls pooled, pre-activations of live units are network independent):
  HOP     zone 3 (take-off at d > 101 after the pipe-4 landing)
  LANDRB  zone 2 rows where the step-3 greedy action is R+B (no hop)
  LJTO    zone 5 (long-jump take-off)
  RUN     zone 4 rows where step-3 greedy is R+B
Prints for A=R+A+B (4) vs B=R+B (3): mean total, then the 25 units with the largest mean contribution difference
HOP - LANDRB, with their mean activations in each group.
Usage: python p07_decomp.py  -> decomp.txt
"""
import numpy as np

from p1lib import HERE, CALLS, cache, load_weights, TRY3

w = load_weights(TRY3)
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
zz = np.load(HERE / "zones.npz")
H, Z, Q = [], [], []
for call in CALLS:
    c = cache(call)
    H.append(np.maximum(c["pre"], 0))
    Z.append(zz[f"zone_{call}"][c["rows"]])
    Q.append(c["q"])
H, Z, Q = np.concatenate(H), np.concatenate(Z), np.concatenate(Q)
g = Q.argmax(1)
groups = {"HOP": Z == 3, "LANDRB": (Z == 2) & (g == 3), "LJTO": Z == 5, "RUN": (Z == 4) & (g == 3)}
A, B = 4, 3
dW = W9[A] - W9[B]
lines = [f"Q[R+A+B] - Q[R+B] = sum_u h_u * (W9[4,u] - W9[3,u]) + (b9[4] - b9[3] = {b9[A] - b9[B]:+.3f})"]
contrib = {k: (H[m] * dW).mean(0) for k, m in groups.items()}
hmean = {k: H[m].mean(0) for k, m in groups.items()}
for k, m in groups.items():
    lines.append(f"{k:7s} n={m.sum():3d} mean Q[RAB]-Q[RB] = {(Q[m, A] - Q[m, B]).mean():+.3f}")
diff = contrib["HOP"] - contrib["LANDRB"]
order = np.argsort(-np.abs(diff))[:25]
lines.append("\nunit  dW(RAB-RB) | contrib HOP  LANDRB  LJTO   RUN | mean h HOP  LANDRB  LJTO   RUN")
for u in order:
    lines.append(f"{u:4d} {dW[u]:+8.3f} | {contrib['HOP'][u]:+8.2f} {contrib['LANDRB'][u]:+7.2f} {contrib['LJTO'][u]:+6.2f} "
                 f"{contrib['RUN'][u]:+6.2f} | {hmean['HOP'][u]:7.2f} {hmean['LANDRB'][u]:7.2f} {hmean['LJTO'][u]:6.2f} "
                 f"{hmean['RUN'][u]:6.2f}")
(HERE / "decomp.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
