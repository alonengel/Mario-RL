"""Event-aligned unit activity (call 0, offline): jump starts and landings.

For every jump start (state column jump_start) and every landing (first on_ground row after >= 2 airborne rows),
take the decisions at offsets -3..+8 of the same episode and report per offset: fraction of greedy actions holding A,
median a_pref, median dy, and the mean activation of the 67 active units. Also the mean contribution of each unit to
Q[R+A+B] - Q[R+B] (hold A while running right vs release) at the offsets that matter.
Separate tables for 'playing' events (max Q >= 5 at the event) and 'stuck' events.

Usage: python work/analysis/units/u06_events.py
Writes work/analysis/units/events.txt and events.npz
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9, b9 = w["9.weight"], w["9.bias"]
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
H = tr["hidden"].astype(np.float32)
Q = tr["q"].astype(np.float64)
n = len(Q)
ep, st = tr["episode"], tr["step"]
qmax = Q.max(1)
g = np.argmax(Q, 1)
HOLDA = np.isin(np.arange(12), [2, 4, 5, 7, 9])

# row index by (episode, step)
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, st))}


def at(i, k):
    return pos.get((int(ep[i]), int(st[i]) + k), -1)


air = z["airborne"]
gnd = z["on_ground"]
js = np.flatnonzero(z["jump_start"])
land = []
for i in np.flatnonzero(gnd):
    a1, a2 = at(i, -1), at(i, -2)
    if a1 >= 0 and a2 >= 0 and air[a1] and air[a2]:
        land.append(i)
land = np.array(land)
offs = list(range(-3, 9))
out = []
P = out.append
diffRAB_RB = W9[4] - W9[3]
res_np = {}
for evname, ev in (("JUMP START", js), ("LANDING", land)):
    for stratum, keep in (("playing (max Q >= 5)", qmax >= 5), ("stuck (max Q < 5)", qmax < 5)):
        evs = ev[keep[ev]]
        P(f"\n##### {evname} events, {stratum}: {len(evs)} events")
        rows_by_off = {k: np.array([at(i, k) for i in evs]) for k in offs}
        rows_by_off = {k: r[r >= 0] for k, r in rows_by_off.items()}
        P("offset | n    | greedy holds A | taken holds A | med a_pref | med dy | on_ground | asc | med qmax")
        for k in offs:
            r = rows_by_off[k]
            if len(r) == 0:
                continue
            P(f"{k:+6d} | {len(r):4d} | {100 * HOLDA[g[r]].mean():13.0f}% | {100 * z['holds_A'][r].mean():12.0f}% | "
              f"{np.median(z['a_pref'][r]):+10.2f} | {np.nanmedian(z['dy'][r]):+6.1f} | {100 * gnd[r].mean():8.0f}% | "
              f"{100 * z['ascending'][r].mean():3.0f}% | {np.median(qmax[r]):8.2f}")
        M = np.array([H[rows_by_off[k]][:, units].mean(0) if len(rows_by_off[k]) else np.full(len(units), np.nan) for k in offs])
        Cc = np.array([(H[rows_by_off[k]][:, units] * diffRAB_RB[units][None, :]).mean(0) if len(rows_by_off[k]) else
                       np.full(len(units), np.nan) for k in offs])
        res_np[f"{evname}_{stratum[:5]}_act"] = M
        res_np[f"{evname}_{stratum[:5]}_contrib"] = Cc
        # units ranked by how much their mean activation at the key offsets differs from offset -2
        key = [1, 2, 3] if evname == "JUMP START" else [0, 1]
        ki = [offs.index(k) for k in key]
        base_i = offs.index(-2) if evname == "JUMP START" else offs.index(-2)
        later = offs.index(6) if evname == "JUMP START" else offs.index(4)
        diff = M[ki].mean(0) - M[base_i]
        P(f"units by mean activation at offsets {key} minus offset -2 (top 12 up, top 6 down); columns: offsets "
          + " ".join(f"{k:+d}" for k in offs) + " | W9[R+A+B]-W9[R+B]")
        for t in list(np.argsort(-diff)[:12]) + list(np.argsort(diff)[:6]):
            P(f"  unit {units[t]:3d} d={diff[t]:+6.2f} | " + " ".join(f"{v:5.1f}" for v in M[:, t]) +
              f" | {diffRAB_RB[units[t]]:+.3f}")
        tot = Cc.sum(1) + (b9[4] - b9[3])
        P("mean Q[R+A+B]-Q[R+B] by offset (sum of unit contributions + bias): " + " ".join(f"{k:+d}:{v:+.2f}" for k, v in zip(offs, tot)))
        kk = [offs.index(k) for k in key]
        cm = Cc[kk].mean(0)
        P(f"largest unit contributions to Q[R+A+B]-Q[R+B] at offsets {key}: " +
          ", ".join(f"{units[t]} {cm[t]:+.2f}" for t in np.argsort(-np.abs(cm))[:12]))
(HERE / "events.txt").write_text("\n".join(out), encoding="utf-8")
np.savez(HERE / "events.npz", offs=np.array(offs), units=units, **res_np)
print("\n".join(out))
