"""Are the falling presses (A held at the last falling decision before an F2 landing) weaker than the ascent holds?
try3 A-preference (a_pref) and RB_need (= Q3[greedy] - Q3[R+B]) at:
  PRE_F2   last falling decision before a ground-level F2w/F2n landing, try3 holds A
  FALL_A   other descending rows where try3 holds A
  K1/K2/K3 1-3 decisions after a jump start where try3 holds A (cutting them shortens the jump)
  APEX_A   other airborne rows (rising beyond K3 / apex) where try3 holds A
by zone group, pooled calls 0-4 (not stuck, non-random).
Usage: python work/analysis/landing/la20_air_apref.py"""
import numpy as np

from lalib import HERE, CALLS, load, HA, ZNAMES

S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
ap, rbn, gh = [], [], []
for c in CALLS:
    q = np.load(HERE / f"cache_{c:03d}.npz")["Q3"].astype(np.float64)
    ap.append(q[:, HA].max(1) - q[:, ~HA].max(1))
    rbn.append(q.max(1) - q[:, 3])
    gh.append(HA[q.argmax(1)])
ap, rbn, gh = np.concatenate(ap), np.concatenate(rbn), np.concatenate(gh)
ok = gh & ~S["stuck"].astype(bool) & ~S["rnd"].astype(bool)
st = S["set"]
G = {"PRE_F2": (st == sid["PRE"]) & np.isin(S["evcls"], ["F2w", "F2n"]) & (S["level"] == 0),
     "FALL_A": st == sid["FALL"], "K1": st == sid["K1"], "K2": st == sid["K2"], "K3": st == sid["K3"],
     "APEX_A": st == sid["APEXR"]}
print("set      n    RB_need q10  q25  median  q75  | share with RB_need < 2 / < 3 / < 5")
for k, m in G.items():
    m = m & ok
    v = rbn[m]
    print(f"{k:7s} {m.sum():5d}   {np.quantile(v, .1):5.2f} {np.quantile(v, .25):5.2f} {np.median(v):6.2f} {np.quantile(v, .75):6.2f}"
          f"  | {(v < 2).mean():.2f} / {(v < 3).mean():.2f} / {(v < 5).mean():.2f}")
print("\nPRE_F2 vs K1/K2 by zone (median RB_need, n):")
for zi, zn in enumerate(ZNAMES):
    zm = S["zone"] == zi
    parts = []
    for k in ("PRE_F2", "K1", "K2"):
        m = G[k] & ok & zm
        parts.append(f"{k} {np.median(rbn[m]):6.2f} ({m.sum():3d})" if m.any() else f"{k}    -   (  0)")
    print(f"  {zn:8s} " + " | ".join(parts))
