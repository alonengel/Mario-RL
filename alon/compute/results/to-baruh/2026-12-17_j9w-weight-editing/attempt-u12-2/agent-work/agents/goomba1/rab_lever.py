"""goomba1: for candidate units u, the 'R+A+B penalty per activation' needed to flip each R+A+B-greedy decision
(margin over runner-up / act_u), grouped by situation. Statistics only; used to judge whether a unit can separate
'airborne at goomba trigger' (TA) from the ground trigger (TG), other jump starts, and holds.
python rab_lever.py U[,U...]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
greedy = q.argmax(1)
q2 = q.copy(); q2[:, 4] = -1e9
runner = q2.argmax(1)
margin = q[:, 4] - q2.max(1)


def rows(lst):
    return np.array([np.flatnonzero((ep == e) & (step == s))[0] for e, s in lst])


TA = rows([(0, 42), (11, 34), (16, 45)])
TG = rows([(1, 40), (2, 61), (3, 28), (5, 51), (6, 52), (9, 41), (12, 43), (13, 37), (15, 33), (17, 41), (18, 29), (19, 36),
           (20, 50), (21, 53), (22, 41), (23, 33), (24, 36), (25, 30), (26, 61), (28, 27), (29, 35)])
LAND = rows([(0, 44), (8, 41), (11, 35), (16, 46), (27, 41)])
rab = np.flatnonzero(greedy == 4)
special = set(TA.tolist()) | set(TG.tolist()) | set(LAND.tolist())
starts = np.array([i for i in rab if not prevA[i] and i not in special])
holds = np.array([i for i in rab if prevA[i] and i not in special])
runner_noA = ~HASA[runner]
for u in [int(s) for s in sys.argv[1].split(",")]:
    a = H[:, u]
    need = margin / np.maximum(a, 1e-6)
    need[a <= 0] = np.inf
    print(f"===== unit {u}")
    print("  TA  need: " + " ".join(f"{need[i]:.3f}(a{a[i]:.1f},m{margin[i]:.2f},{NAMES[runner[i]]})" for i in TA))
    print("  LAND need: " + " ".join(f"{need[i]:.3f}(a{a[i]:.1f},m{margin[i]:.2f},{NAMES[runner[i]]})" for i in LAND))
    tg = np.sort(need[TG])
    print("  TG  need (sorted, smallest 8): " + " ".join(f"{v:.3f}" for v in tg[:8]) + f"  | n inf (unit off): {(np.isinf(need[TG])).sum()}")
    for nm, idx in [("other starts", starts), ("holds", holds)]:
        sel = idx[np.isfinite(need[idx])]
        sel_noA = sel[runner_noA[sel]]
        if len(sel):
            print(f"  {nm}: {len(idx)} total, {len(sel)} with unit on; need p5 {np.percentile(need[sel], 5):.3f} p25 {np.percentile(need[sel], 25):.3f}; "
                  f"with non-A runner-up: {len(sel_noA)}, their need p5 {np.percentile(need[sel_noA], 5) if len(sel_noA) else np.nan:.3f}")
