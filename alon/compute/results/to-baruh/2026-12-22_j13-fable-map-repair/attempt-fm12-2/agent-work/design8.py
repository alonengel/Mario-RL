"""How decisive is the hold? A-margins of the step-5 network on rising states, and variants with larger weights."""
import numpy as np

from conv import head
from design6b import rates
from holds import holds
from make4 import A_ACTIONS, AWAKE, NOTBACK
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
SILENT = {487: 0.04, 457: 0.20, 204: 0.15, 185: 0.20}


def build(weights, e=0.03, v337=0.0):
    w = dict(np.load("base.npz"))
    for u, c in weights.items():
        w["8.weight"][NOTBACK, u] += np.float32(c)
    w["8.weight"][A_ACTIONS, AWAKE] -= np.float32(e)
    for u, v in SILENT.items():
        w["8.weight"][4, u] += np.float32(v)
    w["8.weight"][A_ACTIONS, 337] -= np.float32(v337)
    return w


def margins(w, title):
    rows = {r: [] for r in (5, 6, 7, 8, 9)}
    for call in (4, 5):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, _ = head(w, f)
        mA = q[:, A].max(1) - q[:, N].max(1)
        non = (t["hidden"] > 0.05).sum(1)
        x = t["x_before"]
        for r in rows:
            m = valid & (rk >= 0) & (L["row"] == r) & (non >= 20) & ((r > 5) | ((x >= 595) & (x <= 632)) | ((x >= 715) & (x <= 735)))
            rows[r].append(mA[m])
    print(f"{title}: A-margin on rising states, percentiles [2, 5, 10, 25, 50] and share below +1")
    for r, v in rows.items():
        v = np.concatenate(v)
        lab = "row 5 over pipes 2 and 3" if r == 5 else f"row {r}"
        print(f"    {lab:26s} n={len(v):4d} {np.percentile(v, [2, 5, 10, 25, 50])}  below +1: {np.mean(v < 1):.2f}  below 0: {np.mean(v < 0):.2f}")


S5 = {u: 0.6 for u in [277, 503, 402, 318, 113, 46, 118]}
margins(build(S5), "step 5")
V1 = dict(S5); V1[46] = 1.5
margins(build(V1), "46 -> 1.5")
V2 = {u: 1.0 for u in S5}; V2[46] = 1.5
margins(build(V2), "all 1.0, 46 1.5")
for name, wts in (("step 5", S5), ("46 -> 1.5", V1), ("all 1.0, 46 1.5", V2)):
    rates(build(wts), name)
holds(build(V1), "46 -> 1.5", calls=(4, 5))
holds(build(V2), "all 1.0, 46 1.5", calls=(4, 5))
