"""Zone-specific F2 release handles: for a target zone, which trained unit is high in the F2 ground states there and low
in every state where an R+B push would do harm (pooled calls 0-4, try3 decisions on the recorded observations)?

Target rows: on the ground (state table), A held in the previous decision, try3 greedy holds A, not stuck, x in
  [XLO, XHI] (the F2 holds after an A-held landing, up to the edge / obstacle).
Protected rows (all zones, all calls, non-random):
  TAKEOFF  can_jump rows (on the ground, A released before) where try3 presses A (a release would delay the take-off)
  KHOLD    K1-K3 rows (1-3 decisions after a jump start) where try3 holds A (a release would cut the jump)
  LFT      take-offs from a landing frame (included in TAKEOFF)
  APEXB    pipe-2 apex brake rows (Left chosen at the apex of the long jump over pipe 2; an R+B push would remove it)
For every live unit: target q10 / median / min; protected max and q99.9; coverage of targets above the protected max.
Usage: python work/analysis/landing/la12_zone_targets.py XLO XHI"""
import sys

import numpy as np

from lalib import HERE, CALLS, load, HA, HL

xlo, xhi = (float(a) for a in sys.argv[1:3])
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
sid = {nm: i for i, nm in enumerate(SETS)}
live = np.load(HERE / "live_units.npy")
pre, tgt, prot, protk = [], [], [], []
for c in CALLS:
    d = load(c)
    pre.append(d["pre3"][:, live].astype(np.float64))
    q = d["Q3"].astype(np.float64)
    g = q.argmax(1)
    rnd = d["random"]
    og = d["s_on_ground"].astype(bool)
    ahp = d["s_a_held_prev"] == 1
    stuck = d["s_stuck_q"].astype(bool)
    x = d["x_before"]
    t = og & ahp & HA[g] & ~stuck & ~rnd & (x >= xlo) & (x <= xhi)
    tgt.append(t)
    take = d["s_can_jump"].astype(bool) & HA[g] & ~rnd
    cs = S["call"] == c
    kset = S["set"][cs]
    khold = np.isin(kset, [sid["K1"], sid["K2"], sid["K3"]]) & HA[g] & ~rnd
    # apex brakes
    z = d["z_all"]
    ft, ogz, jsz, xb, epz = z["mario_row_bottom"], z["on_ground"].astype(bool), z["jump_start"].astype(bool), d["tr"]["x_before"], d["tr"]["episode"]
    apex = np.zeros(len(xb), bool)
    for k0 in np.flatnonzero(jsz & (ft >= 66) & (xb >= 480) & (xb <= 585)):
        i = k0 + 1
        while i < len(xb) and epz[i] == epz[k0] and not ogz[i]:
            if 596 <= xb[i] <= 640 and 0 <= ft[i] <= 50:
                apex[i] = True
            i += 1
    apexb = apex[d["rows"]] & HL[g] & ~rnd
    prot.append(take | khold | apexb)
    protk.append(np.stack([take, khold, apexb], 1))
pre = np.concatenate(pre)
tgt = np.concatenate(tgt)
prot = np.concatenate(prot)
protk = np.concatenate(protk)
print(f"zone x {xlo:.0f}-{xhi:.0f}: target rows {tgt.sum()}; protected rows {prot.sum()} (take-offs {protk[:, 0].sum()}, "
      f"K1-K3 holds {protk[:, 1].sum()}, apex brakes {protk[:, 2].sum()})")
res = []
for j, u in enumerate(live):
    a = pre[tgt, j]
    b = pre[prot, j]
    res.append((u, np.quantile(a, .1), np.median(a), a.min(), b.max(), np.quantile(b, .999), (a > b.max()).mean(),
                (a > np.quantile(b, .999)).mean()))
res.sort(key=lambda r: -(r[6] + 0.01 * r[7]))
print("unit | target q10  median   min | protected max  q99.9 | covered above max / above q99.9")
for r in res[:15]:
    print(f" {r[0]:4d} | {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} | {r[4]:7.2f} {r[5]:7.2f} | {r[6]:.2f} / {r[7]:.2f}")
