"""Evaluate the probes of c05 (probe_results.npz) per copy unit.

Target rows = rows in the unit's target zone where the unit decides try2's greedy action unperturbed (non-random).
  'intended' = that greedy action's class: A-held or not for units 0, 7, 1, 10 (C1/T1 add A; T2/T4 release A);
  non-left for unit 2. Under each probe: share of target rows where try2 still makes an intended-class choice, and
  the same for try2 without the unit (so the difference is what the unit contributes in that variant).
Outside rows = rows outside the target zone (non-random, try2 qmax >= 5, i.e. not stuck): share where the unit decides
  the greedy action under the probe, and which zones / transitions.
Usage: python work/analysis/critic/c06_probe_eval.py [--detail PROBE ...]"""
import sys

import numpy as np

from crlib import HERE, nets, COPIES, COPY_NAME, ZNAMES, SH, HA, HL

r = dict(np.load(HERE / "probe_results.npz"))
W9 = nets()["try2"]["9.weight"].astype(np.float64)
COLS = [0, 1, 2, 7, 10, 153, 367, 189, 37, 139]
CI = {u: k for k, u in enumerate(COLS)}
TARGET = {0: [(640, 735), (770, 912), (944, 1104)], 7: [(700, 770), (860, 950)], 1: [(1255, 1376)],
          2: [(1330, 1430), (1040, 1110)], 10: [(235, 275)]}
x = r["m_x_before"]
zone = r["m_zone"]
rnd = r["m_random"].astype(bool)
call = r["m_call"]
probes = sorted({k[4:] for k in r if k.startswith("pre_")})
FAMILY = {"hud": [p for p in probes if p.startswith("hud")],
          "scene+-1/3": ["scene-0.33", "scene+0.33"], "scene+-2/3": ["scene-0.67", "scene+0.67"],
          "scene+-1": ["scene-1.00", "scene+1.00"], "scene+-2": ["scene-2.00", "scene+2.00"],
          "scene+-4": ["scene-4.00", "scene+4.00"], "whole+-1": ["whole-1", "whole+1"],
          "vert+-1/3": ["vert-0.33", "vert+0.33"], "bright+-3": ["bright+3", "bright-3"], "swap01": ["swap01"],
          "dup1": ["dup1"]}


def parts(pre, q, u):
    h = np.maximum(pre[:, CI[u]], 0)
    q0 = q - h[:, None] * W9[:, u][None, :]
    return q.argmax(1), q0.argmax(1)


def intended(u, g):
    if u in (0, 7):
        return HA[g]
    if u in (1, 10):
        return ~HA[g]
    return ~HL[g]


g_b, g0_b = parts(r["pre0"], r["q0"], 0)
qmax0 = r["q0"].max(1)
for u, (src, T, push) in COPIES.items():
    gb, g0b = parts(r["pre0"], r["q0"], u)
    tm = np.zeros(len(x), bool)
    for lo, hi in TARGET[u]:
        tm |= (x >= lo) & (x < hi)
    dec0 = gb != g0b
    tgt = dec0 & tm & ~rnd & intended(u, gb) & ~intended(u, g0b)
    out = ~tm & ~rnd & (qmax0 >= 5)
    print(f"\n===== unit {u} {COPY_NAME[u]}: target rows where it decides with the intended class change: {tgt.sum()}"
          f" (calls: {np.bincount(call[tgt], minlength=4).tolist()}); outside rows: {out.sum()}, decided now "
          f"{(dec0 & out).sum()}")
    print("probe family   target: intended kept with unit / without unit   |  outside: unit decides (share)  new rows")
    for fam, plist in FAMILY.items():
        kw, ko, nd, nn, tot_t, tot_o = 0, 0, 0, 0, 0, 0
        for p in plist:
            g, g0 = parts(r[f"pre_{p}"], r[f"q_{p}"], u)
            kw += (intended(u, g) & tgt).sum()
            ko += (intended(u, g0) & tgt).sum()
            tot_t += tgt.sum()
            d = (g != g0)
            nd += (d & out).sum()
            nn += (d & out & ~dec0).sum()
            tot_o += out.sum()
        print(f"{fam:12s}   {kw:4d}/{tot_t:<4d} ({kw / max(tot_t, 1) * 100:5.1f}%) / {ko:4d} ({ko / max(tot_t, 1) * 100:5.1f}%)"
              f"   |  {nd:5d} ({nd / max(tot_o, 1) * 100:5.2f}%)  {nn:5d}")
    # zone breakdown of new outside decisions for the realistic probes
    for fam in ("hud", "scene+-1/3", "scene+-1", "scene+-2"):
        zc = np.zeros(len(ZNAMES), int)
        trans = {}
        for p in FAMILY[fam]:
            g, g0 = parts(r[f"pre_{p}"], r[f"q_{p}"], u)
            m = (g != g0) & out & ~dec0
            zc += np.bincount(zone[m], minlength=len(ZNAMES))
            for i in np.flatnonzero(m):
                k = f"{SH[g0[i]]}->{SH[g[i]]}"
                trans[k] = trans.get(k, 0) + 1
        if zc.sum():
            top = sorted(trans.items(), key=lambda kv: -kv[1])[:6]
            print(f"   new outside decisions under {fam}: " + " ".join(f"{ZNAMES[k]}:{zc[k]}" for k in np.flatnonzero(zc))
                  + "  | " + " ".join(f"{k}:{v}" for k, v in top))

if "--detail" in sys.argv:
    for p in sys.argv[sys.argv.index("--detail") + 1:]:
        print(f"\n--- detail {p}")
        for u in COPIES:
            g, g0 = parts(r[f"pre_{p}"], r[f"q_{p}"], u)
            gb, g0b = parts(r["pre0"], r["q0"], u)
            tm = np.zeros(len(x), bool)
            for lo, hi in TARGET[u]:
                tm |= (x >= lo) & (x < hi)
            m = (g != g0) & ~tm & ~rnd & (qmax0 >= 5) & (gb == g0b)
            for i in np.flatnonzero(m)[:40]:
                print(f"  u{u} c{call[i]} ep{r['m_episode'][i]:2d} s{r['m_step'][i]:3d} x{x[i]:5d} {ZNAMES[zone[i]]:7s} "
                      f"src {r['pre0'][i, CI[COPIES[u][0]]]:6.2f}->{r[f'pre_{p}'][i, CI[COPIES[u][0]]]:6.2f} "
                      f"{SH[g0[i]]}->{SH[g[i]]}")
