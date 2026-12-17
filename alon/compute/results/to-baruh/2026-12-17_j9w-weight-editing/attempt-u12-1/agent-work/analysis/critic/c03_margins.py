"""Threshold margins of the copy units on all recorded observations of calls 0-3 (try2 evaluated everywhere).

For each copy unit d = relu(pre_src - T) with push p on action(s):
 1. distribution of pre_src by zone (n, max, q99, rows above T, rows within 1 and 2 below T);
 2. 'headroom' of every row: how far pre_src may move before unit d changes try2's greedy decision.
    Q0 = Q_try2 without unit d. Single-action push p>0 on a: need h = (max_{b!=a} Q0[b] - Q0[a]) / p, pre_flip = T + need
    (no flip possible if a is already greedy in Q0). Left veto (unit 2): need h = max_left Q0 - max_nonleft Q0 when the Q0
    greedy is a left action.
    Rows where d currently decides: 'loss headroom' = pre_src - pre_flip (how far pre may fall before the change is lost).
    Rows where d does not decide: 'gain headroom' = pre_flip - pre_src (how far pre must rise to change the decision).
 3. lists the smallest gain headrooms outside each unit's target zone, and the loss headrooms in the target zone.
Usage: python work/analysis/critic/c03_margins.py [N_LIST]"""
import sys

import numpy as np

from crlib import load, nets, COPIES, COPY_NAME, ZNAMES, SH, HA, HL

N_LIST = int(sys.argv[1]) if len(sys.argv) > 1 else 12
W = nets()
w = W["try2"]
W9 = w["9.weight"].astype(np.float64)
TARGET = {0: [(640, 735), (770, 912), (944, 1104)], 7: [(700, 770), (860, 950)], 1: [(1255, 1376)],
          2: [(1330, 1430), (1040, 1110)], 10: [(235, 275)]}

D = [load(c) for c in (0, 1, 2, 3)]
cat = {}
for k in ("episode", "step", "x_before", "random", "on_ground", "ascending", "descending", "mario_row_bottom",
          "a_held_prev", "zone"):
    cat[k] = np.concatenate([d[k] for d in D])
cat["call"] = np.concatenate([np.full(len(d["rows"]), d["call"]) for d in D])
pre = np.concatenate([d["pre2"] for d in D]).astype(np.float64)
Q2 = np.concatenate([d["Q_try2"] for d in D]).astype(np.float64)
x = cat["x_before"]


def state(i):
    return "gnd" if cat["on_ground"][i] else ("asc" if cat["ascending"][i] else ("desc" if cat["descending"][i] else "air"))


def tag(i):
    return (f"c{cat['call'][i]} ep{cat['episode'][i]:2d} s{cat['step'][i]:3d} x{x[i]:5d} {ZNAMES[cat['zone'][i]]:7s} "
            f"{state(i):4s} feet{cat['mario_row_bottom'][i]:3d}")


for d_unit, (src, T, push) in COPIES.items():
    p = pre[:, src]
    h = np.maximum(pre[:, d_unit], 0)
    Q0 = Q2 - h[:, None] * W9[:, d_unit][None, :]
    g0 = Q0.argmax(1)
    g = Q2.argmax(1)
    decides = g0 != g
    tmask = np.zeros(len(x), bool)
    for lo, hi in TARGET[d_unit]:
        tmask |= (x >= lo) & (x < hi)
    print(f"\n===== unit {d_unit}: {COPY_NAME[d_unit]}  threshold {T}  pushes {push}")
    print("zone        n     max    q99   q999  >T  [T-1,T) [T-2,T-1)  decides")
    for zi, zn in enumerate(ZNAMES):
        m = cat["zone"] == zi
        if not m.any():
            continue
        pz = p[m]
        print(f"{zn:8s} {m.sum():6d} {pz.max():7.2f} {np.quantile(pz, .99):6.2f} {np.quantile(pz, .999):6.2f} "
              f"{(pz > T).sum():4d} {((pz >= T - 1) & (pz <= T)).sum():6d} {((pz >= T - 2) & (pz < T - 1)).sum():8d} "
              f"{decides[m].sum():6d}")
    # nearest non-target rows to the threshold (by pre value)
    nt = ~tmask
    print(f"  non-target rows: max pre {p[nt].max():.2f}; top values:")
    for i in np.argsort(-p * nt)[:N_LIST]:
        if not nt[i]:
            continue
        print(f"    {tag(i)} pre {p[i]:6.2f} greedy {SH[g[i]]}")
    # headroom to a decision change
    if d_unit == 2:
        left_g = HL[g0]
        need = np.where(left_g, Q0[:, HL].max(1) - Q0[:, ~HL].max(1), np.inf)
        pw = 1.0
    else:
        (a, pw), = push.items()
        others = Q0.copy()
        others[:, a] = -np.inf
        need = np.where(g0 == a, np.inf, (others.max(1) - Q0[:, a]) / pw)
    pre_flip = T + need
    gain = pre_flip - p
    print(f"  rows decided now: {decides.sum()} (target zone {(decides & tmask).sum()}, outside {(decides & nt).sum()})")
    sel = np.flatnonzero(~decides & nt & np.isfinite(gain) & ~cat["random"])
    sel = sel[np.argsort(gain[sel])][:N_LIST]
    print(f"  smallest GAIN headroom outside the target zone (pre would have to rise by this much to change the decision):")
    for i in sel:
        flip_to = SH[a] if d_unit != 2 else "non-left"
        print(f"    {tag(i)} pre {p[i]:6.2f} flip at {pre_flip[i]:6.2f} (+{gain[i]:5.2f}) {SH[g0[i]]}->{flip_to}")
    for lab, m in (("<0.5", gain < 0.5), ("<1", gain < 1), ("<2", gain < 2), ("<3", gain < 3)):
        mm = ~decides & nt & m & ~cat["random"]
        zz = np.bincount(cat["zone"][mm], minlength=len(ZNAMES))
        print(f"    outside-target rows with gain headroom {lab}: {mm.sum()}  by zone: "
              + " ".join(f"{ZNAMES[k]}:{zz[k]}" for k in np.flatnonzero(zz)))
    # loss headroom of decided rows
    sel = np.flatnonzero(decides & ~cat["random"])
    loss = p - pre_flip
    print(f"  decided rows (non-random) and their LOSS headroom (pre may fall by this much before the change is lost):")
    for i in sel[np.argsort(loss[sel])][:max(N_LIST, 3)]:
        print(f"    {tag(i)} pre {p[i]:6.2f} flip at {pre_flip[i]:6.2f} (-{loss[i]:5.2f}) {SH[g0[i]]}->{SH[g[i]]} "
              f"{'TARGET' if tmask[i] else 'outside'}")
    q = np.quantile(loss[sel], [0, .1, .25, .5]) if len(sel) else []
    print(f"    loss headroom quantiles (min, q10, q25, median): {np.round(q, 2)}")
