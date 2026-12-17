"""Vertical timing of standing jumps at a pipe base (call 001; fresh press while standing within 3 px of 594/722/898):
feet row at press+1..press+4 and hold length; and Goomba approach speed behind Mario at the 5 pipe-3 base deaths
(offset change per decision over the base rows)."""
import numpy as np

from p3c import HAS_A, HERE, load_trace

t, _ = load_trace(1)
P = np.load(HERE / "lab_001.npz")
L = np.load(HERE / "loc_001.npz")
ep, x, act = t["episode"], t["x_before"], t["action"]
traj = []
for i in range(1, len(ep) - 5):
    if ep[i] != ep[i - 1] or ep[i + 4] != ep[i]:
        continue
    if min(abs(x[i] - b) for b in (594, 722, 898)) > 3 or P["phase"][i] != 0:
        continue
    if not HAS_A[act[i]] or HAS_A[act[i - 1]]:
        continue
    traj.append([P["f"][i + k] for k in range(0, 5)])
traj = np.array(traj)
print(f"fresh standing presses at a base: {len(traj)}; feet row at press, +1, +2, +3, +4:")
print("  median", np.median(traj, 0).tolist(), " min", traj.min(0).tolist(), " max", traj.max(0).tolist())
for e, land, death in ((0, 65, 70), (1, 66, 70), (13, 64, 67), (19, 67, 70), (23, 76, 77)):
    r = np.flatnonzero(ep == e)
    offs = []
    for p in range(land - 3, death + 1):
        i = r[p]
        o = L["gx"][i][np.isfinite(L["gx"][i])] - x[i]
        o = o[(o > -60) & (o < 0)]
        offs.append(int(round(o.max())) if len(o) else None)
    print(f"ep {e:2d}: landing pos {land}, last pos {death} ({death - land} decisions after the landing row); "
          f"Goomba-behind offsets from landing-3: {offs}")
