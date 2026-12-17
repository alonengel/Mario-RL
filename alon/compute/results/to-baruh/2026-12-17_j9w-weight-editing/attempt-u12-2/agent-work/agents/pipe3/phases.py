"""Label recorded states by Mario's vertical phase (from picture-based height) and summarise the A-hold decision.
phase: ground (h<4), rise (h-hprev>3), fall (h-hprev<-3), flat (otherwise, in air).
Writes phases.npz (h, hprev, phase codes, takeoff index, etc.) for reuse."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
y = np.load(ROOT / "work" / "agents" / "pipe3" / "marioy.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
h = y["height"]
N = len(ep)
prev = np.arange(N) - 1
same = np.r_[False, ep[1:] == ep[:-1]]
hprev = np.where(same, h[np.maximum(prev, 0)], np.nan)
dh = h - hprev
phase = np.full(N, -1)
phase[h < 4] = 0
air = h >= 4
phase[air & (dh > 3)] = 1
phase[air & (dh < -3)] = 2
phase[air & (np.abs(dh) <= 3)] = 3
# previous action held A?
prevA = np.where(same, HASA[act[np.maximum(prev, 0)]], False)
# decisions since last on-ground frame
since_ground = np.full(N, 99)
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    c = 99
    for i in m:
        if np.isfinite(h[i]) and h[i] < 4:
            c = 0
        else:
            c = min(c + 1, 99)
        since_ground[i] = c
# best A-holding vs best non-A action
qa = np.where(HASA[None, :], q, -np.inf).max(1)
qn = np.where(~HASA[None, :], q, -np.inf).max(1)
np.savez(ROOT / "work" / "agents" / "pipe3" / "phases.npz", h=h, hprev=hprev, phase=phase, prevA=prevA,
         since_ground=since_ground, qa=qa, qn=qn)
names = {0: "ground", 1: "rise", 2: "fall", 3: "flat"}
gap = (x >= 640) & (x <= 722)
for lo, hi, lab in ((640, 722, "gap 640-722"), (400, 640, "x 400-640"), (722, 3200, "x>722")):
    reg = (x >= lo) & (x <= hi)
    print(f"=== {lab}")
    for ph in (0, 1, 2, 3):
        m = reg & (phase == ph) & ~rnd
        if m.sum() == 0:
            continue
        print(f"  {names[ph]:6s} n={m.sum():5d}  greedy holds A: {HASA[act[m]].mean():.2f}  mean(qa-qn)={np.mean(qa[m]-qn[m]):6.2f}")
# rising states just after takeoff, all x, with Mario low
print("\n=== rising, since_ground==1 (first decision after takeoff) by region")
for lo, hi in ((0, 400), (400, 640), (640, 722), (722, 3200)):
    m = (x >= lo) & (x < hi) & (phase == 1) & (since_ground == 1) & ~rnd
    if m.sum():
        print(f"  x {lo}-{hi}: n={m.sum():4d} holdsA={HASA[act[m]].mean():.2f} prevA={prevA[m].mean():.2f} mean(qa-qn)={np.mean(qa[m]-qn[m]):6.2f}")
for k in (1, 2, 3, 4):
    m = gap & (phase == 1) & (since_ground == k) & ~rnd
    print(f"gap rising since_ground={k}: n={m.sum()} holdsA={HASA[act[m]].mean() if m.sum() else np.nan:.2f}  "
          f"qa-qn: " + " ".join(f"{v:.2f}" for v in (qa[m] - qn[m])))
