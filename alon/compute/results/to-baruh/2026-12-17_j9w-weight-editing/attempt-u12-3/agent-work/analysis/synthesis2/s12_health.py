"""Label-free health metrics of a scoring call's trace (offline; reads log/calls/NNN only). Reusable on a new call:
    python -B work/analysis/synthesis2/s12_health.py 0 1 [2 ...]
Per call: score, milestone counts (games whose max x passes each obstacle), stalls at tall-pipe faces (runs of >= 3
decisions within 4 px of x 594/722/898 without progress: count, decisions, how they ended, deaths during them),
pipe-2 passage type (ground take-off before the face vs stall at the face), pit-1 edge behaviour (L-family decisions at
x 1075-1105 on the policy rows, edge presses at x 1085-1100), and the share of policy decisions that are A-actions."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
LEFT = np.array([a in (6, 7, 8, 9) for a in range(12)])
MILES = [(345, "1st Goomba"), (600, "pipe 2"), (730, "pipe 3"), (905, "pipe 4"), (1140, "pit 1"), (1280, "bricks"),
         (1440, "pit 2"), (1530, "Goomba pair")]
PIPES = (594, 722, 898)
out = []
for call in [int(c) for c in sys.argv[1:]] or [0, 1]:
    cdir = ROOT / "log" / "calls" / f"{call:03d}"
    t = np.load(cdir / "trace.npz")
    res = json.loads((cdir / "result.json").read_text())
    eps = res["episodes"]
    maxx = np.array([e["max_x"] for e in eps])
    ep, x, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    out.append(f"\n=== call {call:03d}: score {maxx.mean():.2f}, median {np.median(maxx):.1f}, time-outs "
               f"{sum(e['end'] == 'time_limit' for e in eps)}")
    out.append("  games passing: " + ", ".join(f"{n} {int((maxx > xm).sum())}" for xm, n in MILES))
    stalls = []
    p2_take, p2_stall = 0, 0
    brakeL, edge_press = 0, 0
    for e in range(len(eps)):
        rr = np.flatnonzero(ep == e)
        xe, ae, re_ = x[rr], act[rr], rnd[rr]
        # stalls at pipe faces
        k = 0
        while k < len(rr):
            near = min(abs(xe[k] - p) for p in PIPES) <= 4
            if near:
                j = k
                while j + 1 < len(rr) and min(abs(xe[j + 1] - p) for p in PIPES) <= 4 and abs(int(xe[j + 1]) - int(xe[j])) <= 2:
                    j += 1
                if j - k + 1 >= 3:
                    died = (j == len(rr) - 1) and eps[e]["end"] == "died"
                    ended = "death" if died else ("random" if re_[j] or (j + 1 < len(rr) and re_[j]) else "policy")
                    # release that ended it: the last non-A action inside the run
                    nonA = [i for i in range(k, j + 1) if not HAS_A[ae[i]]]
                    how = "no release" if not nonA else ("random" if re_[nonA[-1]] else "policy")
                    stalls.append((e, int(np.median(xe[k:j + 1])), j - k + 1, died, how))
                k = j + 1
            else:
                k += 1
        # pipe-2 passage: a stall (>= 3 decisions without progress within 4 px of the face) or not
        if maxx[e] > 600:
            if any(s[0] == e and abs(s[1] - 594) <= 6 for s in stalls):
                p2_stall += 1
            else:
                p2_take += 1
        # pit-1 edge
        m = (xe >= 1075) & (xe <= 1105) & ~re_
        brakeL += int((m & LEFT[ae]).sum())
        edge_press += int(((xe >= 1085) & (xe <= 1100) & ~re_ & HAS_A[ae] & np.r_[True, ~HAS_A[ae[:-1]]]).sum())
    st = np.array([s[2] for s in stalls]) if stalls else np.zeros(0)
    out.append(f"  stalls at pipe faces (>= 3 decisions): {len(stalls)}, decisions {int(st.sum())}, median length "
               f"{(np.median(st) if len(st) else 0):.0f}; deaths during a stall {sum(s[3] for s in stalls)}; last release "
               f"inside the stall: random {sum(s[4] == 'random' for s in stalls)}, policy {sum(s[4] == 'policy' for s in stalls)}, "
               f"none {sum(s[4] == 'no release' for s in stalls)}")
    by = {}
    for s in stalls:
        p = min(PIPES, key=lambda pp: abs(pp - s[1]))
        by.setdefault(p, []).append(s[2])
    out.append("    by pipe: " + ", ".join(f"x{p}: {len(v)} stalls / {sum(v)} decisions" for p, v in sorted(by.items())))
    out.append(f"  pipe-2 passage among games passing x 600: no stall at the face {p2_take}, stalled at the face {p2_stall}")
    out.append(f"  pit-1 edge (x 1075-1105, policy rows): L-family decisions {brakeL}; fresh presses at x 1085-1100 {edge_press}")
    pol = ~rnd
    out.append(f"  policy decisions with an A-action: {HAS_A[act[pol]].mean():.3f} of {int(pol.sum())}")
txt = "\n".join(out)
print(txt)
(Path(__file__).resolve().parent / ("s12_health_" + "_".join(sys.argv[1:] or ["0", "1"]) + ".txt")).write_text(txt, encoding="utf-8")
