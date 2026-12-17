"""How often does the policy hold A while descending, and what does it cost at the landing?
Usage: python work/analysis/enemies/a_descent_stats.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
ep, act = tr["episode"], tr["action"]
rel = z["mario_reliable"]
desc, asc, og = z["descending"], z["ascending"], z["on_ground"]
gA = z["greedy_holds_A"]
for name, m in (("descending", desc), ("ascending", asc), ("on_ground", og), ("on_ground&can_jump", og & z["can_jump"]),
                ("on_ground&A held prev", og & (z["a_held_prev"] == 1))):
    mm = m & rel
    print(f"{name:24s} n {mm.sum():5d}  greedy holds A {gA[mm].mean():.3f}  qmax median {np.median(z['qmax'][mm]):6.1f}")
# landings: on_ground row after an airborne row; A held at the landing decision's previous action?
n = len(ep)
land = np.zeros(n, bool)
land[1:] = og[1:] & z["airborne"][:-1] & (ep[1:] == ep[:-1])
print("landings", land.sum(), " with A held by the previous decision", (land & (z["a_held_prev"] == 1)).sum())
# outside the stuck plateau (qmax > 20): landings with A held
nonstuck = z["qmax"] > 20
print("landings in non-stuck states (qmax>20):", (land & nonstuck).sum(), " with A held:", (land & nonstuck & (z["a_held_prev"] == 1)).sum())
# after an A-held landing, how many decisions until A is released (policy only), in non-stuck states
rel_wait = []
for i in np.flatnonzero(land & nonstuck & (z["a_held_prev"] == 1)):
    k = i
    while k < n and ep[k] == ep[i] and HA[act[k]]:
        k += 1
    rel_wait.append(k - i)
rel_wait = np.array(rel_wait)
print("decisions with A still held after an A-held landing (non-stuck): mean %.2f median %d  >=3: %d of %d" % (
    rel_wait.mean(), np.median(rel_wait), (rel_wait >= 3).sum(), len(rel_wait)))
# A newly pressed while descending (a_held_prev == 0 and holds_A and descending): wasted presses
newA = desc & (z["a_held_prev"] == 0) & z["holds_A"]
print("A newly pressed while descending:", newA.sum(), " of which random:", (newA & tr["random"]).sum(),
      " in non-stuck states:", (newA & nonstuck).sum())
# descending rows: a_pref distribution
dd = desc & rel & nonstuck
print("non-stuck descending rows", dd.sum(), " a_pref quantiles", np.round(np.quantile(z["a_pref"][dd], [.1, .25, .5, .75, .9]), 2))
# by dy (speed of descent) and feet row
for lo_, hi_ in ((1, 3), (3, 6), (6, 9), (9, 20)):
    mm = dd & (z["dy"] >= lo_) & (z["dy"] < hi_)
    print(f"  dy in [{lo_},{hi_}): n {mm.sum():4d} greedy holds A {gA[mm].mean():.3f}")
