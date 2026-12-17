"""goomba1: all non-random decisions where R+A+B is greedy, the previous action had no A (a jump start if on ground),
and unit 122 is active; with the need (margin/act122) and the best A-alternative vs best non-A."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
g = q.argmax(1)
sel = np.flatnonzero((g == 4) & ~prevA & (H[:, 122] > 0) & ~rnd)
for i in sel:
    qq = q[i].copy(); m = qq[4] - np.max(np.delete(qq, 4))
    bestA = max([a for a in range(12) if HASA[a] and a != 4], key=lambda a: qq[a])
    bestN = max([a for a in range(12) if not HASA[a]], key=lambda a: qq[a])
    st = "-" if not (100 <= x[i] <= 430) else ("G" if bot[i] >= 71 else f"air{72 - bot[i]}")
    print(f"ep {ep[i]:2d} s{step[i]:4d} x{x[i]:5d} {st:6s} h122 {H[i, 122]:6.2f} margin {m:+.2f} need {m / H[i, 122]:.3f} | "
          f"best other A {NAMES[bestA]} {qq[bestA] - qq[bestN]:+.2f} vs best noA {NAMES[bestN]}")
