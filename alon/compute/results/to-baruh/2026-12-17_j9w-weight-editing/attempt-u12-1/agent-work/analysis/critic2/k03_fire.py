"""Where each step-3 edit is active and where it decides the greedy action (exact cache, try3 pre-activations).
'Decides' on a row = argmax(Q_try3) != argmax(Q_try3 - term_of_edit) (the edit removed alone from try3), and also the
'on' view: argmax(Q_try2 + term) != argmax(Q_try2).
Per call: active rows by zone, decided rows by zone x state x flip type (noA->A, A->noA, L->noL, other); non-random rows
only for the decision counts (random rows are listed apart).
Usage: python work/analysis/critic2/k03_fire.py [CALL ...] [--list EDIT]"""
import sys

import numpy as np

from k00_lib import load, nets, ZNAMES, SH, HA, HL, state_str

args = sys.argv[1:]
lst = None
if "--list" in args:
    k = args.index("--list")
    lst = args[k + 1]
    args = args[:k] + args[k + 2:]
calls = [int(a) for a in args] or [0, 1, 2, 3, 4]
W = nets(["try2", "try3"])
W3 = W["try3"]["9.weight"].astype(np.float64)


def term(h, name):
    t = np.zeros((len(h), 12))
    if name == "E122":
        t[:, 5] = 0.6 * h[:, 122]
    elif name == "E10":
        t[:, 3] = 8.0 * h[:, 10]
    elif name == "E10all":  # the whole unit-10 column (step 2 + step 3)
        t[:, 3] = 10.0 * h[:, 10]
    elif name == "E4":
        t += h[:, [4]] * W3[:, 4][None, :]
    return t


ACT = {"E122": 122, "E10": 10, "E10all": 10, "E4": 4}
for call in calls:
    d = load(call)
    h = np.maximum(d["pre3"].astype(np.float64), 0)
    q3 = d["Q_try3"].astype(np.float64)
    g3 = q3.argmax(1)
    nr = ~d["random"]
    print(f"\n===== call {call}: {len(g3)} valid rows ({nr.sum()} non-random)")
    for name in ("E122", "E10", "E10all", "E4"):
        u = ACT[name]
        act = h[:, u] > 0
        gm = (q3 - term(h, name)).argmax(1)
        dec = (gm != g3)
        zc = {ZNAMES[z]: int((act & (d["zone"] == z)).sum()) for z in range(len(ZNAMES))}
        zc = {k: v for k, v in zc.items() if v}
        print(f"--- {name} (unit {u}): active {act.sum()} rows; by zone {zc}")
        dn = dec & nr
        print(f"    decides {dn.sum()} non-random rows (+{(dec & ~nr).sum()} random rows)")
        cats = {}
        for i in np.flatnonzero(dn):
            st = state_str(d, i)
            a0, a1 = gm[i], g3[i]
            fl = ("noA->A" if HA[a1] and not HA[a0] else "A->noA" if HA[a0] and not HA[a1] else
                  "L->noL" if HL[a0] and not HL[a1] else "noL->L" if HL[a1] and not HL[a0] else "same-A")
            key = (ZNAMES[d["zone"][i]], st, fl)
            cats[key] = cats.get(key, 0) + 1
        for key in sorted(cats):
            print(f"      {key[0]:8s} {key[1]:4s} {key[2]:7s}: {cats[key]}")
        if lst == name:
            for i in np.flatnonzero(dec):
                print(f"        e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
                      f"{state_str(d, i):4s} feet{d['mario_row_bottom'][i]:3d} Aprev{d['a_held_prev'][i]:2d} "
                      f"{SH[gm[i]]}->{SH[g3[i]]} rec {SH[d['action'][i]]}{'*' if d['random'][i] else ''} "
                      f"h{u} {h[i, u]:.2f} maxx {d['ep_max'][i]}")
