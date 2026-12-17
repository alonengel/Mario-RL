"""Left actions chosen in normal mode (Q>40): where, in the air or not, and margin over the best right action.
Uses action-prior's tracker (top row of Mario; ground ~66) only as an approximate air/ground indicator."""
import numpy as np

from common import load, SHORT, HAS_L, HAS_R, ROOT

d = load()
ep, step, x, q, act, rnd, dx = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["dx"]
tr = np.load(ROOT / "work/agents/action-prior/mario_track.npz")
top = tr["top"]
mq = q.max(1)
g = ~rnd & (mq > 40)
left = HAS_L[act]
air = (top >= 0) & (top < 62)
best_right = q[:, HAS_R].max(1)
best_left = q[:, HAS_L].max(1)
for nm, m in (("all x", g), ("x<740", g & (x < 740)), ("x>=740", g & (x >= 740))):
    print(f"{nm:7s}: normal greedy n={m.sum()}, left chosen {(m & left).sum()} (in air {(m & left & air).sum()}, "
          f"ground/unknown {(m & left & ~air).sum()})")
    mm = m & left
    marg = best_left[mm] - best_right[mm]
    if mm.sum():
        print(f"         margin best-left minus best-right when left chosen: p50 {np.median(marg):.2f} p90 {np.percentile(marg,90):.2f} max {marg.max():.2f}")
print("\nleft choices in normal mode at x>=740:")
for i in np.flatnonzero(g & left & (x >= 740)):
    print(f"  ep {ep[i]:2d} step {step[i]:4d} x {x[i]:5d} dx {dx[i]:3d} top {top[i]:3d} {SHORT[act[i]]:>4s} Q {mq[i]:6.1f} left-right margin {best_left[i]-best_right[i]:5.2f}")
