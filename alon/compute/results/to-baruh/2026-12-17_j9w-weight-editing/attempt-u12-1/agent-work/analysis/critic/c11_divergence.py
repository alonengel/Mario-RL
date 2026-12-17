"""First divergence of every game: call 2 (try2) against call 1 (try1), and call 3 (try3a) against call 2 (try2).
Both calls of a pair have the same random start and the same random schedule per decision index, so a game is identical
in both calls up to the first non-random decision whose greedy action differs (computed on the later call's recorded
observations, which up to that point are also the earlier call's observations).
For call 2 the change is attributed to the step-2 units: try1 + each single unit (7, 1, 2, 10) is evaluated as well.
Prints per game: divergence step, x, state, zone, actions, deciding units, max x in both calls.
Usage: python work/analysis/critic/c11_divergence.py"""
import numpy as np

from crlib import load, nets, COPIES, ZNAMES, SH, HA

W = nets()


def with_units(base_w, units, donor):
    w = {k: v.copy() for k, v in base_w.items()}
    for u in units:
        w["7.weight"][u] = donor["7.weight"][u]
        w["7.bias"][u] = donor["7.bias"][u]
        w["9.weight"][:, u] = donor["9.weight"][:, u]
    return w


def q_of(w, pre_all):
    h = np.maximum(pre_all, 0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64)


for later, earlier, net_l, net_e in ((2, 1, "try2", "try1"), (3, 2, "try3a", "try2")):
    d = load(later)
    de = load(earlier, with_state=False)
    res_e = de["res"]
    pre = d["pre2"].astype(np.float64)  # try2 pre-activations (copies live)
    Ql = d[f"Q_{net_l}"].astype(np.float64)
    Qe = d[f"Q_{net_e}"].astype(np.float64)
    gl, ge = Ql.argmax(1), Qe.argmax(1)
    print(f"\n===== call {later} ({net_l}) vs call {earlier} ({net_e})")
    singles = {}
    if later == 2:
        for u in (7, 1, 2, 10):
            wu = with_units(W["try1"], [u], W["try2"])
            # try1's dead-unit rows give 0 activation; replace the unit's pre with try2's copy pre
            pre_u = d["pre2"].astype(np.float64).copy()
            for v in (1, 2, 7, 10):
                if v != u:
                    pre_u[:, v] = -1.0
            singles[u] = q_of(wu, pre_u).argmax(1)
    for ep in range(30):
        m = np.flatnonzero(d["episode"] == ep)
        diff = m[(gl[m] != ge[m]) & ~d["random"][m]]
        mx_l = d["res"]["episodes"][ep]["max_x"]
        mx_e = res_e["episodes"][ep]["max_x"]
        if not len(diff):
            print(f"ep{ep:2d}: no divergence on recorded rows; max x {mx_e} -> {mx_l}")
            continue
        i = diff[0]
        st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
        who = ""
        if later == 2:
            who = " units:" + ",".join(str(u) for u, g in singles.items() if g[i] != ge[i])
            act = [f"u{u}={max(pre[i, u], 0):.1f}" for u in (0, 7, 1, 2, 10) if pre[i, u] > 0]
            who += " active:" + ",".join(act)
        aflip = ("A->noA" if HA[ge[i]] and not HA[gl[i]] else "noA->A" if HA[gl[i]] and not HA[ge[i]] else "")
        print(f"ep{ep:2d}: s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {st:4s} "
              f"feet{d['mario_row_bottom'][i]:3d} {SH[ge[i]]}->{SH[gl[i]]} {aflip:6s}{who}; max x {mx_e} -> {mx_l}; "
              f"later-call steps after divergence {d['res']['episodes'][ep]['length'] - d['step'][i]}")
