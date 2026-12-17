"""Details for the three edits (offline, rebuilt rows, exact hidden):
1. A-continuity of flips: old/new argmax with or without A, given the previous recorded action held A.
2. The recorded pipe-base escape jumps: base vs edited argmax row by row.
3. Low-regime rows NOT flipped to the edit's target, by episode/sub-situation.
4. Static-ness / flicker at the edge and pipe base: d3 and how often the base argmax changes between consecutive rows.
"""
import numpy as np

from lr_common import HAS_A, HERE, NAMES, basic

d = basic()
g = np.load(HERE / "geometry.npz")
z = np.load(HERE / "edit_rows.npz")
rows, a0, reg, sub = z["rows"], z["a0"], z["reg"], z["sub"]
new = {k: np.load(HERE / f"edit_{k}_argmax.npy") for k in ("E1a", "E1b", "E1c")}
ep, pos, x, act, prev = d["ep"][rows], d["pos"][rows], d["x"][rows], d["act"][rows], d["prev_act"][rows]
prevA = (prev >= 0) & HAS_A[np.maximum(prev, 0)]

print("1) A-continuity of argmax flips (prevA = previous recorded action held A)")
for k, a1 in new.items():
    ch = a1 != a0
    for r in ("low", "mid", "high"):
        m = ch & (reg == r)
        cut = m & prevA & HAS_A[a0] & ~HAS_A[a1]     # A was held and kept by base; edit releases it
        press = m & ~prevA & ~HAS_A[a0] & HAS_A[a1]  # A was released and base keeps it released; edit presses it
        hold_new = m & prevA & ~HAS_A[a0] & HAS_A[a1]  # base would release A, edit keeps holding it
        rel_new = m & ~prevA & HAS_A[a0] & ~HAS_A[a1]  # base would press A (start a jump), edit does not
        print(f"  {k} {r:4s}: changed {m.sum():5d} | edit releases held A {cut.sum():5d} | edit presses fresh A {press.sum():4d} "
              f"| edit keeps holding A where base released {hold_new.sum():4d} | edit skips a fresh A press {rel_new.sum():4d}")

print("\n2) Recorded pipe-base escapes: base vs edited argmax (rows in order)")
for e, p0, p1 in ((5, 133, 144), (18, 95, 104), (24, 186, 197), (17, 292, 303), (12, 186, 197), (26, 160, 168), (2, 280, 290), (6, 151, 160)):
    sel = np.flatnonzero((ep == e) & (pos >= p0) & (pos <= p1))
    s = []
    for i in sel:
        s.append(f"{pos[i]}:{x[i]}:{NAMES[a0[i]]}|{NAMES[new['E1a'][i]]}|{NAMES[new['E1b'][i]]}|{NAMES[new['E1c'][i]]}")
    print(f"  ep {e}: (pos:x:base|E1a|E1b|E1c)")
    for k in range(0, len(s), 4):
        print("     " + "   ".join(s[k:k + 4]))

print("\n3) Low rows NOT moved to the edit's target action")
for k, tgt in (("E1a", 4), ("E1b", 3), ("E1c", 4)):
    m = (reg == "low") & (new[k] != tgt)
    by_ep = {int(e): int(np.sum(m & (ep == e))) for e in np.unique(ep[m])}
    by_sub = {s: int(np.sum(m & (sub == s))) for s in np.unique(sub[m])}
    print(f"  {k}: {m.sum()} rows; by sub {by_sub}; by episode {by_ep}")

print("\n4) Static-ness and flicker of the base argmax")
d3 = g["d3"][rows]
s3 = g["s3"][rows]
same_ep_prev = np.r_[False, ep[1:] == ep[:-1]]
flick = np.r_[False, a0[1:] != a0[:-1]] & same_ep_prev
for s in ("pipe", "edge", "retreat-move"):
    m = (reg == "low") & (sub == s)
    print(f"  {s:12s}: d3 median {np.nanmedian(d3[m]):.2f} (frac d3<0.5: {np.nanmean(d3[m] < 0.5):.2f}), play-area s3 median {np.nanmedian(s3[m]):.2f} "
          f"(frac s3==0: {np.nanmean(s3[m] == 0):.2f}); base argmax differs from previous row in {flick[m].mean():.2f} of rows")
    for k, a1 in new.items():
        fl = np.r_[False, a1[1:] != a1[:-1]] & same_ep_prev
        print(f"       {k}: argmax differs from previous row in {fl[m].mean():.3f} of rows")
