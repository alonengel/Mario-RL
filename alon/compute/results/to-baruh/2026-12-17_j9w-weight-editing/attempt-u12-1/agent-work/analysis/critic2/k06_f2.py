"""F2 accounting for the unit-122 A vote (E122: 9.weight[5,122] += 0.6).
A landing = an on_ground row whose previous row (same game, step - 1) was airborne. 'A-held landing' = the previous
decision's action held A (then no jump can start at the landing decision).
For each landing, the last airborne decision before it (row L-1) is classified:
  - try3 greedy holds A, try3-without-E122 greedy does not  -> 'E122 made this landing A-held' (if not random)
  - both hold A -> 'own F2' (the network presses A anyway); neither -> 'free'.
For call 4 (on-policy, the recorded action = try3 greedy unless random) this is what happened; for calls 0-3 it is the
counterfactual on their recorded states (try3 vs try3 - E122 at the recorded last airborne decision).
Then for every E122-caused A-held landing in call 4: zone, x, a_pref at the landing (does the network want A there:
the F2 symptom), the next decision that releases A, the next jump start, and whether the game ended within 15 decisions.
Also counts every E122-decided noA->A row in the air (all zones) and every E122-decided A->noA row.
Usage: python work/analysis/critic2/k06_f2.py [CALL ...]"""
import sys

import numpy as np

from k00_lib import load, SH, HA, ZNAMES, state_str, apref

calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
for call in calls:
    d = load(call)
    h = np.maximum(d["pre3"].astype(np.float64), 0)
    q3 = d["Q_try3"].astype(np.float64)
    g3 = q3.argmax(1)
    qm = q3.copy()
    qm[:, 5] -= 0.6 * h[:, 122]
    gm = qm.argmax(1)
    ap3 = apref(q3)
    ep, st = d["episode"], d["step"]
    key = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, st))}
    air = d["airborne"].astype(bool)
    # E122-decided rows in the air
    dec = (gm != g3) & ~d["random"]
    noA_A_air = dec & air & HA[g3] & ~HA[gm]
    A_noA = dec & ~HA[g3] & HA[gm]
    zc = {}
    for i in np.flatnonzero(noA_A_air):
        zc[ZNAMES[d["zone"][i]] + "/" + state_str(d, i)] = zc.get(ZNAMES[d["zone"][i]] + "/" + state_str(d, i), 0) + 1
    print(f"\n===== call {call}: E122-decided noA->A rows in the air: {noA_A_air.sum()} {zc}; A->noA rows: {A_noA.sum()}")
    cls = {"E122": [], "own": [], "free": [], "random": []}
    for i in np.flatnonzero(d["on_ground"].astype(bool)):
        j = key.get((int(ep[i]), int(st[i]) - 1))
        if j is None or not air[j]:
            continue
        if d["random"][j]:
            cls["random"].append((i, j))
        elif HA[g3[j]] and not HA[gm[j]]:
            cls["E122"].append((i, j))
        elif HA[g3[j]] and HA[gm[j]]:
            cls["own"].append((i, j))
        else:
            cls["free"].append((i, j))
    tot = sum(len(v) for v in cls.values())
    byz = {}
    for i, j in cls["E122"]:
        byz[ZNAMES[d["zone"][i]]] = byz.get(ZNAMES[d["zone"][i]], 0) + 1
    print(f"   landings {tot}: try3 A-held because of E122 {len(cls['E122'])} {byz}; own A-held (try3 and try3-E122) "
          f"{len(cls['own'])}; free {len(cls['free'])}; random last decision {len(cls['random'])}")
    if call != 4:
        continue
    print("   E122-caused A-held landings in call 4 (on-policy):")
    for i, j in cls["E122"]:
        e = int(ep[i])
        m = np.flatnonzero(ep == e)
        after = m[m >= i]
        rel = next((k for k in after if not HA[d["action"][k]]), None)
        js = next((k for k in after if d["jump_start"][k]), None)
        end_in = d["ep_len"][i] - st[i]
        print(f"     e{e:2d} land s{st[i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} prev {SH[d['action'][j]]} "
              f"(try3-E122 {SH[gm[j]]}) h122 {h[j,122]:.1f}; a_pref at landing {ap3[i]:+.2f} (rec {SH[d['action'][i]]}); "
              f"first release s{st[rel] if rel is not None else -1}, next jump start "
              f"s{st[js] if js is not None else -1} x{d['x_before'][js] if js is not None else -1}; "
              f"game ends {end_in} decisions later at max x {d['ep_max'][i]}")
