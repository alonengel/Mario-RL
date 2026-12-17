"""Classify every death of call 0 by the state of the A button in the last decisions.
For each died episode: last 12 decisions, count of decisions on the ground with A held from the previous decision
(a_held_prev=1) while the greedy action also holds A ('blocked jump wish'), the last landing and whether A was held
at that landing, and the decision that first pressed A in the air before that landing ('pivot').
Usage: python work/analysis/enemies/death_table.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
act = tr["action"]
tot = dict(n=0, blocked=0)
for r in res["episodes"]:
    if r["end"] != "died":
        continue
    e = r["episode"]
    m = np.flatnonzero(tr["episode"] == e)
    last = m[-12:]
    og = z["on_ground"][last]
    ahp = z["a_held_prev"][last] == 1
    gA = z["greedy_holds_A"][last]
    blocked = int((og & ahp & gA).sum())
    # last landing within the last 25 decisions
    lm = m[-25:]
    lands = [i for i in lm if z["on_ground"][i] and z["airborne"][i - 1] and tr["episode"][i - 1] == e]
    li = lands[-1] if lands else None
    piv = None
    if li is not None and z["a_held_prev"][li] == 1:
        # walk back while previous decisions held A, to find where the A press began
        k = li - 1
        while k > m[0] and HA[act[k - 1]]:
            k -= 1
        piv = k
    def fmt(i):
        return (f"st {tr['step'][i]} x {tr['x_before'][i]} {NAMES[act[i]]}{'*' if tr['random'][i] else ''} "
                f"ft {z['mario_row_bottom'][i]} {'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))} aP {z['a_pref'][i]:.2f}")
    print(f"ep {e:2d} max_x {r['max_x']:4d} len {r['length']:4d} | ground&Aheld&greedyA in last 12: {blocked:2d} "
          f"| last landing: {fmt(li) if li is not None else None} A-held-at-landing {int(z['a_held_prev'][li]) if li is not None else None}"
          f" | A press began: {fmt(piv) if piv is not None else None}")
    tot["n"] += 1
    tot["blocked"] += blocked > 0
print(tot)
