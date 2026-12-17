"""For greedy left choices: margin over the best non-left action, and which action that is (the replacement
if left actions were lowered enough). Split by mode (normal Q>40 / intermediate / stuck Q<5)."""
import numpy as np

from common import load, SHORT, HAS_L, ROOT

d = load()
ep, step, x, q, act, rnd = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"]
top = np.load(ROOT / "work/agents/action-prior/mario_track.npz")["top"]
mq = q.max(1)
g = ~rnd & HAS_L[act]
nonleft = np.flatnonzero(~HAS_L)
for nm, m in (("normal Q>40", g & (mq > 40)), ("mid 5-40", g & (mq >= 5) & (mq <= 40)), ("stuck Q<5", g & (mq < 5))):
    bn = nonleft[q[m][:, nonleft].argmax(1)]
    marg = mq[m] - q[m][:, nonleft].max(1)
    h = np.bincount(bn, minlength=12)
    print(f"{nm:12s} n={m.sum():5d} margin over best non-left: p50 {np.median(marg):.2f} p90 {np.percentile(marg,90):.2f} "
          f"p99 {np.percentile(marg,99):.2f} max {marg.max():.2f} | replacement: " +
          ", ".join(f"{SHORT[i]}:{h[i]}" for i in np.argsort(-h)[:6] if h[i]))
    if nm.startswith("normal"):
        air = (top[m] >= 0) & (top[m] < 62)
        h2 = np.bincount(bn[air], minlength=12)
        print("    in air only: " + ", ".join(f"{SHORT[i]}:{h2[i]}" for i in np.argsort(-h2)[:6] if h2[i]))
