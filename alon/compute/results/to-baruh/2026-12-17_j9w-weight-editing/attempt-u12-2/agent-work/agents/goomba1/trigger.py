"""goomba1: for every game, find the first A-press (A after no-A) with goomba gap <= 90 px (the goomba-1 trigger)
and report Mario state at that decision, whether a real jump followed, landing/hold behaviour, outcome."""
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
PX = 256 / 84.0
gap = np.where(L["g_l"] >= 0, L["g_l"] * PX + L["cam"] - (x + 13), np.nan)
bot = L["m_bot"]
print("ep  maxx  | trig: step x gap state(feet) act rnd | prev act/state | next state | A held after trigger (n decisions) | first noA after landing")
rows = []
for e in range(30):
    m = np.flatnonzero(ep == e)
    trig = None
    for i in m[1:]:
        if HASA[act[i]] and not HASA[act[i - 1]] and not np.isnan(gap[i]) and gap[i] <= 90 and x[i] < 330:
            trig = i
            break
    if trig is None:
        print(f"{e:2d} {res['episodes'][e]['max_x']:4d} | no trigger found")
        continue
    i = trig
    st = "G" if bot[i] >= 71 else f"air{72 - bot[i]}"
    nxt = trig + 1 if trig + 1 <= m[-1] else trig
    st2 = "G" if bot[nxt] >= 71 else f"air{72 - bot[nxt]}"
    # how many consecutive A decisions from trigger
    k = 0
    while trig + k <= m[-1] and HASA[act[trig + k]]:
        k += 1
    print(f"{e:2d} {res['episodes'][e]['max_x']:4d} | {step[i]:3d} x{x[i]:4d} gap {gap[i]:5.1f} {st:5s} {SHORT[act[i]]:>3s}{'*' if rnd[i] else ' '} dA {q[i][HASA].max() - q[i][~HASA].max():+5.2f} | "
          f"prev {SHORT[act[i - 1]]}{'*' if rnd[i - 1] else ''} {('G' if bot[i - 1] >= 71 else 'air%d' % (72 - bot[i - 1]))} | next {st2:5s} | A held {k}")
    rows.append((e, res['episodes'][e]['max_x'], x[i], gap[i], bot[i], k))
np.save(OUT / "trigger_rows.npy", np.array(rows, dtype=float))
