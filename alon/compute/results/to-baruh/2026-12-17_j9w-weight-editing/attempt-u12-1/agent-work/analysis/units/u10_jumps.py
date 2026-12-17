"""Jump-hold lengths and outcomes (call 0, offline).
For every jump start: number of consecutive decisions holding A from the start (incl.), peak rise (rows), x gained
during the jump, the x region, and whether the pipe ahead was crossed (pipe 3: x reaches >= 760 within 25 decisions
for starts in 640..735; pipe 4: >= 935 for starts in 820..911). Also: where in the jump the first release happens
and whether the release was the network's (greedy) choice or a random action.
Usage: python work/analysis/units/u10_jumps.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
Q = tr["q"]
qmax = Q.max(1)
HOLDA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, st))}
rows = []
for i in np.flatnonzero(z["jump_start"]):
    k, hold, first_rel, rel_random = 0, 0, None, None
    seq = []
    while True:
        j = pos.get((int(ep[i]), int(st[i]) + k), -1)
        if j < 0:
            break
        seq.append(j)
        if HOLDA[act[j]]:
            hold += 1
        else:
            first_rel, rel_random = k, bool(rnd[j])
            break
        k += 1
        if k > 30:
            break
    fb = z["mario_row_bottom"][i]
    later = [pos.get((int(ep[i]), int(st[i]) + kk), -1) for kk in range(1, 12)]
    later = [j for j in later if j >= 0 and z["found"][j]]
    peak = fb - min(z["mario_row_bottom"][j] for j in later) if later and z["found"][i] else np.nan
    fut = [pos.get((int(ep[i]), int(st[i]) + kk), -1) for kk in range(0, 26)]
    fut = [j for j in fut if j >= 0]
    xmax25 = max(xb[j] for j in fut)
    rows.append((i, int(ep[i]), int(st[i]), int(xb[i]), qmax[i] >= 5, hold, first_rel if first_rel is not None else -1,
                 rel_random, peak, xmax25))
print(f"{len(rows)} jump starts")
R = rows


def summary(sel, label):
    if not sel:
        return
    holds = np.array([r[5] for r in sel])
    peaks = np.array([r[8] for r in sel], dtype=float)
    relrand = [r[7] for r in sel if r[6] >= 0]
    print(f"{label}: n {len(sel)} | hold length (decisions incl. start) median {np.median(holds):.0f}, "
          f"share 1: {np.mean(holds == 1):.0%}, 2: {np.mean(holds == 2):.0%}, 3-4: {np.mean((holds >= 3) & (holds <= 4)):.0%}, "
          f">=5: {np.mean(holds >= 5):.0%} | peak rise rows median {np.nanmedian(peaks):.0f} | first release random "
          f"{np.mean(relrand) if relrand else float('nan'):.0%}")
    return holds, peaks


for lab, f in (("playing", lambda r: r[4]), ("stuck", lambda r: not r[4])):
    summary([r for r in R if f(r)], f"ALL {lab}")
for lo, hi, tgt, name in ((640, 736, 760, "pipe 3 approach (x 640-735)"), (820, 912, 935, "pipe 4 approach (x 820-911)"),
                          (230, 330, None, "first Goomba (x 230-329)")):
    sel = [r for r in R if lo <= r[3] < hi]
    if not sel:
        continue
    out = summary(sel, name)
    if tgt:
        holds = np.array([r[5] for r in sel])
        crossed = np.array([r[9] >= tgt for r in sel])
        for a, b in ((1, 2), (3, 4), (5, 6), (7, 99)):
            m = (holds >= a) & (holds <= b)
            if m.any():
                print(f"    hold {a}-{b if b < 99 else '+'}: n {m.sum():3d}, crossed the pipe within 25 decisions: {crossed[m].mean():.0%}")
    # peak rise by hold length
    holds = np.array([r[5] for r in sel])
    peaks = np.array([r[8] for r in sel], dtype=float)
    print("    median peak rise (rows) by hold length: " + ", ".join(
        f"{a}: {np.nanmedian(peaks[holds == a]):.0f} (n {int((holds == a).sum())})" for a in range(1, 9) if (holds == a).any()))
# all jumps: peak rise vs hold length (physics reference)
holds = np.array([r[5] for r in R])
peaks = np.array([r[8] for r in R], dtype=float)
print("ALL jumps: median peak rise (picture rows, 1 row = 2.86 px, 16 px = 5.6 rows) by hold length: " + ", ".join(
    f"{a}: {np.nanmedian(peaks[holds == a]):.0f} (n {int((holds == a).sum())})" for a in range(1, 11) if (holds == a).any()))
