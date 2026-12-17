"""Task 1: partition the low-regime rows (Qmax <= 5) of call 000 into sub-situations and count them."""
import numpy as np

from lr_common import NAMES, basic, regime, situations

d = basic()
ep, x, qmax, act, rnd, pos, tte = d["ep"], d["x"], d["qmax"], d["act"], d["rnd"], d["pos"], d["tte"]
reg = regime(qmax)
low = reg == "low"
lab, pipe_name = situations(d)
SIT = ["pipe", "retreat", "death", "other"]

print("== low rows per sub-situation (precedence death > pipe > retreat > other)")
for s in SIT:
    m = low & (lab == s)
    print(f"  {s:8s} {m.sum():6d} ({m.sum() / low.sum():.1%})")
print("  pipe rows by pipe:", {k: int(np.sum(low & (lab == 'pipe') & (pipe_name == k))) for k in ('p2', 'p3', 'p4')})
print("  p1 (x~434) low rows:", int(np.sum(low & (pipe_name == 'p1'))))

print("\n== all rows per regime x sub-situation")
print("          " + " ".join(f"{s:>8s}" for s in SIT))
for r in ("low", "mid", "high"):
    print(f"  {r:6s}  " + " ".join(f"{np.sum((reg == r) & (lab == s)):8d}" for s in SIT))

print("\n== low rows per episode and sub-situation")
print("ep  end         max_x  #rows  #low |   pipe retreat  death  other | p2 p3 p4 at pipe")
for rr in d["res"]["episodes"]:
    e = rr["episode"]
    m = ep == e
    ml = m & low
    if ml.sum() == 0:
        continue
    cnt = [np.sum(ml & (lab == s)) for s in SIT]
    pp = [np.sum(ml & (lab == 'pipe') & (pipe_name == k)) for k in ('p2', 'p3', 'p4')]
    print(f"{e:2d}  {rr['end']:10s}  {rr['max_x']:5d}  {m.sum():5d} {ml.sum():5d} | " + " ".join(f"{c:6d}" for c in cnt)
          + " | " + " ".join(f"{c:2d}" for c in pp))

# what's in 'other'
o = low & (lab == "other")
print("\n== 'other' low rows: x histogram (10 px bins), dx stats")
h, e_ = np.histogram(x[o], bins=np.arange(0, 1900, 10))
print("  ", " ".join(f"{int(a)}:{c}" for a, c in zip(e_[:-1], h) if c))
print("   by episode:", {int(e): int(np.sum(o & (ep == e))) for e in np.unique(ep[o])})
print("   dx values:", dict(zip(*np.unique(d['dx'][o], return_counts=True))))
print("   gap to runmax:", dict(zip(*np.unique(d['runmax'][o] - x[o], return_counts=True))))

# death-window rows: all regimes
dw = lab == "death"
print("\n== death-window rows (last 10 decisions of died episodes): regimes", {r: int(np.sum(dw & (reg == r))) for r in ('low', 'mid', 'high')})
for rr in d["res"]["episodes"]:
    e = rr["episode"]
    m = (ep == e) & dw
    if m.sum() == 0:
        continue
    qm = qmax[m]
    print(f"  ep {e:2d} x {x[m][0]:4d}->{x[m][-1]:4d} Qmax: " + " ".join(f"{v:.0f}" for v in qm)
          + " | act: " + " ".join(NAMES[a] + ("*" if r_ else "") for a, r_ in zip(act[m], rnd[m])))

np.savez(d["t"].get("__file__", "") or "work/analysis/low-regime/partition.npz", lab=lab.astype(str), pipe=pipe_name.astype(str),
         reg=reg.astype(str))
