"""Statistics only. For a TARGET row set and a KEEP row set (both calls, valid rows, try1 pre-activations), list the units
whose pre-activation on TARGET rows exceeds the maximum over KEEP rows (i.e. a thresholded copy relu(pre_u - t) with
t >= KEEP max would be exactly 0 on every KEEP row and still fire on some TARGET rows).
Sets:
  hopstart  : x 100-236, on ground, A released before, greedy (try1) holds A, not random   (useless early hop starts)
  hopair    : x 100-236, ascending, previous action held A                                    (early-hop A holds)
  earlyall  : x 90-236, any posture, not stuck
  keep_all  : every other valid row of both calls (x >= 236 or x < 90, plus stuck rows)
Usage: python work/analysis/g1/g06_zone_sep.py TARGET"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
D = {k: [] for k in ("pre", "x", "g", "asc", "aprev", "ga", "rnd", "stuck")}
for call in (0, 1):
    res, tr = load_call(call)
    z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    D["pre"].append(c["pre"]); D["x"].append(tr["x_before"][r]); D["g"].append(z["on_ground"][r].astype(bool))
    D["asc"].append(z["ascending"][r].astype(bool)); D["aprev"].append(z["a_held_prev"][r])
    D["ga"].append(HA[c["Q1"].argmax(1)]); D["rnd"].append(tr["random"][r].astype(bool)); D["stuck"].append(c["Q1"].max(1) < 5)
D = {k: np.concatenate(v) for k, v in D.items()}
x = D["x"]
sets = {"hopstart": (x >= 100) & (x < 236) & D["g"] & (D["aprev"] == 0) & D["ga"] & ~D["rnd"],
        "hopair": (x >= 100) & (x < 236) & D["asc"] & (D["aprev"] == 1),
        "earlyall": (x >= 90) & (x < 236) & ~D["stuck"]}
tname = sys.argv[1]
T = sets[tname]
K = ~((x >= 90) & (x < 236))
P = D["pre"]
print(f"target {tname}: {T.sum()} rows; keep: {K.sum()} rows")
res_ = []
for u in range(512):
    km = P[K, u].max()
    tp = P[T, u]
    frac = (tp > km).mean()
    if frac > 0:
        res_.append((u, frac, km, np.median(tp), tp.max(), (tp - km).clip(0).mean()))
res_.sort(key=lambda t: -t[1])
print(" unit | frac target > keep max | keep max | target median | target max | mean excess")
for t in res_[:25]:
    print(f" {t[0]:4d} | {t[1]:.3f} | {t[2]:7.2f} | {t[3]:7.2f} | {t[4]:7.2f} | {t[5]:.3f}")
