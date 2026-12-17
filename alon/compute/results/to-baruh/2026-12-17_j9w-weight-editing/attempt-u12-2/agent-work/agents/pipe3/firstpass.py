"""Mark the 'first approach' through the pipe-2/pipe-3 gap for every game: from the decision where x first
reaches 560 until x first passes 723 (pass) or the episode's first arrival at x>=720 (stuck) / death.
Also label the takeoff events in the gap and the hold duration of A after each takeoff.
Writes firstpass.npz: mask fa (N,), and prints an event table per game."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
h = ph["h"]
N = len(ep)
fa = np.zeros(N, bool)
for e in range(30):
    m = np.flatnonzero(ep == e)
    if x[m].max() < 560:
        continue
    i0 = m[np.argmax(x[m] >= 560)]
    after = m[m >= i0]
    stop = after[-1]
    for i in after:
        if x[i] >= 720:
            stop = i
            break
    fa[(np.arange(N) >= i0) & (np.arange(N) <= stop)] = True
    seg = np.arange(i0, stop + 1)
    r = res["episodes"][e]
    # takeoffs: ground at i-1 (h<4) and h rises at i
    events = []
    for i in seg[1:]:
        if np.isfinite(h[i - 1]) and np.isfinite(h[i]) and h[i - 1] < 4 and h[i] >= 6:
            j = i - 1  # decision whose action started the jump
            hold = 0
            k = j
            while k <= m[-1] and HASA[act[k]]:
                hold += 1
                k += 1
            peak = np.nanmax(h[i:min(k + 6, m[-1] + 1)]) if i <= m[-1] else np.nan
            events.append(f"takeoff@x{x[j]}(step {step[j]}, {SHORT[act[j]]}) A held {hold} dec, peak~{peak:.0f}")
    passed = x[stop] > 723 or x[m].max() > 723 and x[stop] >= 720 and False
    print(f"ep {e:2d} max_x {r['max_x']:4d} {r['end']:10s} first-approach steps {step[i0]}-{step[stop]} (x {x[i0]}-{x[stop]}):")
    for ev in events:
        print("      " + ev)
np.save(ROOT / "work" / "agents" / "pipe3" / "firstpass.npy", fa)
print("first-approach rows:", fa.sum())
