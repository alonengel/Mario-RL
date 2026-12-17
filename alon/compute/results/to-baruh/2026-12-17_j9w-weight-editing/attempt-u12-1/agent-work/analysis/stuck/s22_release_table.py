"""Per-episode table of A releases inside stuck phases and what followed (call 0).
A 'release' = a decision without A right after a decision with A (Mario standing or landing), inside rows with qmax<5.
Outcome classes (looking at the next 16 decisions):
  hop    : an A action followed and Mario rose (feet row decreased by >=4) but x stayed within +-10 px
  jumpR  : rose and x increased by > 20 px
  jumpL  : rose and x decreased by > 20 px
  none   : no rise (A re-pressed while airborne / never pressed / blocked)
Usage: python work/analysis/stuck/s22_release_table.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
ep, xb, act, rnd = tr["episode"], tr["x_before"], tr["action"], tr["random"]
qmax = tr["q"].max(1)
feet = z["mario_row_bottom"].astype(float)
feet[feet < 0] = np.nan
print(f"{'ep':>3s} {'stuck':>6s} {'rel':>4s} {'rand':>4s} {'pol':>4s} | {'hop':>4s} {'jumpR':>5s} {'jumpL':>5s} {'none':>4s} | next A-action after release (counts)")
for e in range(30):
    m = np.flatnonzero(ep == e)
    s = qmax[m] < 5
    if s.sum() < 20:
        continue
    rel = [k for k in range(1, len(m)) if s[k] and (not HOLDS_A[act[m[k]]]) and HOLDS_A[act[m[k - 1]]]]
    out = {"hop": 0, "jumpR": 0, "jumpL": 0, "none": 0}
    nexta = {}
    for k in rel:
        j = k + 1
        while j < len(m) and not HOLDS_A[act[m[j]]] and j < k + 6:
            j += 1
        if j < len(m) and HOLDS_A[act[m[j]]]:
            nexta[SHORT[act[m[j]]]] = nexta.get(SHORT[act[m[j]]], 0) + 1
        win = m[k:min(len(m), k + 16)]
        f0 = feet[m[k]]
        rose = np.nanmin(feet[win]) <= f0 - 4 if not np.isnan(f0) else False
        dx = xb[win].max() - xb[m[k]], xb[win].min() - xb[m[k]]
        if not rose:
            out["none"] += 1
        elif dx[0] > 20:
            out["jumpR"] += 1
        elif dx[1] < -20:
            out["jumpL"] += 1
        else:
            out["hop"] += 1
    nr = sum(bool(rnd[m[k]]) for k in rel)
    print(f"{e:3d} {s.sum():6d} {len(rel):4d} {nr:4d} {len(rel)-nr:4d} | {out['hop']:4d} {out['jumpR']:5d} {out['jumpL']:5d} {out['none']:4d} | {nexta}")
