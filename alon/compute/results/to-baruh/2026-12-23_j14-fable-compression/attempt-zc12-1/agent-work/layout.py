"""Turns an action table (jump zones in camera position s) into place cells, using recorded codes as templates."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
from netbuild import A_RUN, A_JUMP


def make_cells(jump_zones, s_end, data, spacing=12.0, verbose=False, k_nbr=1.8, k_conf=0.8, rmax=3.2, rmin=1.0):
    call, ep, s, code = data
    # zones: alternating run / jump covering [0, s_end]
    edges, labels, pos = [], [], 0.0
    for a, b, _ in sorted(jump_zones):
        if a > pos:
            edges.append((pos, a)); labels.append(0)
        edges.append((a, min(b, s_end))); labels.append(1)
        pos = b
        if b >= s_end:
            break
    if pos < s_end:
        edges.append((pos, s_end)); labels.append(0)
    centers, lab = [], []
    for (a, b), l in zip(edges, labels):
        if a == 0:                       # the motionless start screen gets its own cell
            centers.append(0.0); lab.append(l); a = 3.0
        n = max(1, int(round((b - a) / spacing)))
        for i in range(n):
            centers.append(a + (i + 0.5) * (b - a) / n); lab.append(l)
    centers, lab = np.array(centers), np.array(lab)
    T, ngames = [], []
    for sc in centers:
        tpl, n = template_at(sc, call, ep, s, code, half=1.0 if sc == 0 else 5.0)
        T.append(tpl); ngames.append(n)
    T = np.array(T)
    D = np.linalg.norm(T[:, None] - T[None], axis=2)
    cells = []
    for k, sc in enumerate(centers):
        nb = []
        if k > 0:
            nb.append(D[k, k - 1] * spacing / max(centers[k] - centers[k - 1], 1e-6))
        if k + 1 < len(centers):
            nb.append(D[k, k + 1] * spacing / max(centers[k + 1] - centers[k], 1e-6))
        nbr = float(np.mean(nb))
        conf = (lab != lab[k]) & (np.abs(centers - sc) > 30)
        dconf = float(D[k][conf].min()) if conf.any() else 99.0
        R = max(rmin, min(k_nbr * nbr, k_conf * dconf, rmax))
        cells.append({"s": float(sc), "t": T[k], "R": R, "label": int(lab[k]), "nbr": nbr, "dconf": dconf,
                      "games": ngames[k], "votes": {A_JUMP if lab[k] else A_RUN: 1.0}})
        if verbose:
            j = np.flatnonzero(conf)[D[k][conf].argmin()] if conf.any() else -1
            print(f"cell {k:3d} s {sc:7.1f} {'JUMP' if lab[k] else 'run '} games {ngames[k]:2d} |t| {np.linalg.norm(T[k]):5.2f} "
                  f"nbr {nbr:4.2f} nearest other-action place s {centers[j] if j >= 0 else -1:7.1f} d {dconf:5.2f} -> R {R:4.2f}")
    return cells
