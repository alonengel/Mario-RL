"""goomba1: list real jump starts (A newly pressed while on ground) and landings for x in [90, 335], per game.
'on ground' = locator feet row >= 71 at the decision (picture before the action). A jump is real if Mario is airborne
at the next decision. Also prints the A-hold length and landing x."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
PX = 256 / 84.0
gap = np.where(L["g_l"] >= 0, L["g_l"] * PX + L["cam"] - (x + 13), np.nan)
allj = []
for e in range(30):
    m = np.flatnonzero(ep == e)
    out = []
    for i in m[1:-1]:
        if not (90 <= x[i] <= 335):
            continue
        if HASA[act[i]] and not HASA[act[i - 1]] and bot[i] >= 71:
            k = 0
            while i + k <= m[-1] and HASA[act[i + k]]:
                k += 1
            # landing: first later decision with feet >= 71 after being airborne
            j = i + 1
            while j <= m[-1] and bot[j] < 71:
                j += 1
            real = bot[i + 1] < 71
            land = x[j] if j <= m[-1] else -1
            out.append(f"{x[i]}{'*' if rnd[i] else ''}({SHORT[act[i]]},hold{k},{'land' + str(land) if real else 'NOJUMP'},gap{gap[i]:.0f})")
            allj.append((e, x[i], rnd[i], k, land if real else -1, res['episodes'][e]['max_x']))
    print(f"ep {e:2d} max {res['episodes'][e]['max_x']:4d}: " + "  ".join(out))
allj = np.array(allj)
np.save(OUT / "jumps.npy", allj)
