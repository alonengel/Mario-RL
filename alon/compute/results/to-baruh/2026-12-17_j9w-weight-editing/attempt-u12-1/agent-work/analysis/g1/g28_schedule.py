"""Reconstruct the fixed random-action schedule of each test game from the RNG definition in mario_tool.py (read only:
rng = np.random.default_rng([3000, ep]); random start: k = integers(0, 31), reset seed = integers(2**31-1), k start
actions integers(13); then per decision: random() < 0.05, and integers(12) when random). Nothing is played. The schedule
does not depend on the network, so it can be extended beyond the recorded end of a game.
Verifies the reconstruction against the recorded random flags/actions and start_steps of calls 0 and 1, then prints the
random decisions in a step window for chosen episodes.
Usage: python work/analysis/g1/g28_schedule.py [EP:FROM:TO ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]


def schedule(ep, n_dec=2000):
    rng = np.random.default_rng([3000, ep])
    k = int(rng.integers(0, 31))
    rng.integers(2**31 - 1)
    for _ in range(k):
        rng.integers(13)
    out = {}
    for t in range(n_dec):
        step = k + t
        if rng.random() < 0.05:
            out[step] = int(rng.integers(12))
    return k, out


ok = True
for call in (0, 1):
    res, tr = load_call(call)
    for e in range(30):
        k, sch = schedule(e)
        if k != res["episodes"][e]["start_steps"]:
            print(f"call {call} ep {e}: start_steps {res['episodes'][e]['start_steps']} vs reconstructed {k} (start was redrawn?)")
            ok = False
            continue
        m = np.flatnonzero(tr["episode"] == e)
        for i in m:
            s = int(tr["step"][i])
            r = bool(tr["random"][i])
            if r != (s in sch) or (r and sch[s] != int(tr["action"][i])):
                print(f"call {call} ep {e} step {s}: mismatch")
                ok = False
                break
print("reconstruction matches all recorded random decisions of calls 0 and 1:", ok)
for spec in sys.argv[1:]:
    e, a, b = (int(v) for v in spec.split(":"))
    k, sch = schedule(e)
    print(f"ep {e}: random decisions in steps {a}-{b}: " + (", ".join(f"s{s}:{SH[v]}" for s, v in sorted(sch.items()) if a <= s <= b) or "none"))
