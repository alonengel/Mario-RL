"""Where each step-1/step-2 copy unit (and E1) is active and which decisions it decides, calls 0-3.

For call c the reference network N is the one that played it (call 2: try2, call 3: try3a); for calls 0 and 1 the
step-2 network try2 is evaluated on their recorded observations (hypothetical: what try2 would do there).
A decision is 'decided by unit d' if argmax Q_N differs from argmax of (Q_N minus h_d * 9.weight[:, d]).
For E1 the removed contribution is 0.20 * h367 on R+A.
Prints counts by zone (non-random rows) and lists every decided decision of calls 2 and 3.
Usage: python work/analysis/critic/c02_fire.py [--list]"""
import sys

import numpy as np

from crlib import load, nets, COPIES, COPY_NAME, ZNAMES, SH, HA, HL, CALL_NET

W = nets()
LIST = "--list" in sys.argv
UNITS = [0, 7, 1, 2, 10, "E1"]


def contrib(w, pre, u):
    if u == "E1":
        c = np.zeros((len(pre), 12))
        c[:, 2] = 0.20 * np.maximum(pre[:, 367], 0)
        return c
    return np.maximum(pre[:, u], 0)[:, None] * w["9.weight"][:, u].astype(np.float64)[None, :]


for call in (0, 1, 2, 3):
    d = load(call)
    net = CALL_NET[call] if call >= 2 else "try2"
    w = W[net]
    pre = d["pre2"].astype(np.float64)
    Q = d[f"Q_{net}"].astype(np.float64)
    g = Q.argmax(1)
    nr = ~d["random"]
    print(f"\n=== call {call} (evaluated network {net}); valid rows {len(g)}, non-random {nr.sum()}")
    for u in UNITS:
        c = contrib(w, pre, u)
        act = (c != 0).any(1)
        Qo = Q - c
        go = Qo.argmax(1)
        ch = (go != g) & nr
        name = COPY_NAME.get(u, "E1(367->RA +0.20)")
        a_on = HA[g] & ~HA[go] & ch
        a_off = ~HA[g] & HA[go] & ch
        l_off = ~HL[g] & HL[go] & ch
        l_on = HL[g] & ~HL[go] & ch
        print(f"-- {name}: active {act.sum()} rows ({act.mean()*100:.1f}%), decides {ch.sum()} non-random decisions: "
              f"A-press/hold added {a_on.sum()}, A removed {a_off.sum()}, left removed {l_off.sum()}, "
              f"left added {l_on.sum()}")
        zs = []
        for zi, zn in enumerate(ZNAMES):
            m = d["zone"] == zi
            if (act & m).any() or (ch & m).any():
                zs.append(f"{zn}:{(act & m).sum()}/{(ch & m).sum()}")
        print("   by zone (active/decided): " + " ".join(zs))
        if LIST and call >= 2 and u != "E1":
            for i in np.flatnonzero(ch):
                apo = Qo[i, HA].max() - Qo[i, ~HA].max()
                ap = Q[i, HA].max() - Q[i, ~HA].max()
                st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i]
                                                                                         else "air"))
                print(f"     ep{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
                      f"{st:4s} feet{d['mario_row_bottom'][i]:3d} prevA{d['a_held_prev'][i]:2d} "
                      f"{SH[go[i]]:>3s}->{SH[g[i]]:<3s} aPref {apo:+6.2f}->{ap:+6.2f} h={np.maximum(pre[i, u], 0):5.2f} "
                      f"src pre={pre[i, COPIES[u][0]]:6.2f} took {SH[d['action'][i]]}{'*' if d['random'][i] else ''} "
                      f"epmax {d['ep_max'][i]}")
