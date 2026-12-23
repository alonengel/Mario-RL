import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load(0); M = np.load("work/M0.npy")
code = t["hidden"][:, :32]
np.set_printoptions(linewidth=250, precision=2, suppress=True)
m = np.flatnonzero(t["episode"] == 2)
st = t["step"][m]
def at(s): return code[m[np.flatnonzero(st == s)[0]]]
print("standing, same blink phase 12 decisions apart (noise floor): step 70 - step 94")
print(at(70) - at(94))
for s in (81, 82, 83, 84):
    print("jump step", s, "h", 67 - M[m[np.flatnonzero(st == s)[0]], 0], " minus same-phase standing (mean of s-12 and s+12)")
    print(at(s) - 0.5 * (at(s - 12) + at(s + 12)))
print("blink effect: step 66 - step 72 (half a period apart)")
print(at(66) - at(72))
print("range over the blink cycle (steps 63..74): max-min per dim")
c = np.stack([at(s) for s in range(63, 75)]); print(c.max(0) - c.min(0))
