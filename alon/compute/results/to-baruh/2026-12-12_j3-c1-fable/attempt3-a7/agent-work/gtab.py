import sys, json
import numpy as np
for call in [int(c) for c in sys.argv[1].split(",")]:
    t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz")
    res = json.load(open(f"log/calls/{call:03d}/result.json"))
    ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]; pl, pr = p["pl"], p["pr"]
    print("== call", call)
    for r in res["episodes"]:
        e = r["episode"]
        m = (ep == e) & (xb >= 1250) & (xb < 1385) & (pl > 0) & (pr < 83)
        if m.sum() < 3 or r["max_x"] < 1440: continue
        Kr = np.mean(xb[m] + 3.048 * (pr[m] + 1))
        idx = np.where((ep == e) & (xb >= 1440) & (xb <= 1520))[0]
        # take-off candidates: action 1 preceded by action 0
        tos = [i for i in idx if act[i] == 1 and act[i-1] == 0]
        s = " ".join(f"{xb[i]}(R{(Kr - xb[i]) / 3.048:.1f},d{q[i,1]-q[i,0]:+.1f}{'R' if rnd[i] else ''})" for i in tos)
        seq = "".join(str(a) for a in act[idx])
        print(f"  ep {e:2d} K_right {Kr:6.1f} max_x {r['max_x']:4d} {'DIED ' if r['max_x'] < 1540 else 'ok   '} presses: {s}   acts {seq}")
