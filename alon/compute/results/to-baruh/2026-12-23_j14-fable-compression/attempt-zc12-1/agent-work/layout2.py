"""Action table -> place cells (version 2).

Zones are (s_start, s_end, action, options). Rules for a cell's radius R and vote weight:
 - R = 1.8 x (code distance to the next cell 12 px away), at most 3.2, and at most 0.8 x the distance to the nearest
   place more than 30 px away where the table wants the other action (as before);
 - "protected" places (s < protect_below, the part of the level that already works) never shrink because of a later
   place; a later cell that resembles a protected place with the other action gets R <= 0.45 x that distance, so it
   stays silent on the protected place even with noise, and (option dense) it is laid every 6 px with a heavy vote so
   that it still wins on its own ground;
 - a zone consisting of one single cell votes with weight 1.35 (otherwise its two neighbours outvote it).
"""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
from netbuild import A_RUN, A_JUMP


def expand_zones(jump_zones, s_end):
    """full alternating list [(a, b, label, opts)] covering [0, s_end]"""
    zs, pos = [], 0.0
    for z in sorted(jump_zones, key=lambda z: z[0]):
        a, b = float(z[0]), float(z[1])
        opts = z[3] if len(z) > 3 and isinstance(z[3], dict) else {}
        lab = opts.get("label", 1)
        if opts.get("skip"):
            lab = -1
        if a >= s_end:
            break
        if a > pos:
            zs.append((pos, a, 0, {}))
        zs.append((a, min(b, s_end), lab, opts)); pos = b
    if pos < s_end:
        zs.append((pos, s_end, 0, {}))
    return zs


def make_cells(jump_zones, s_end, data, extra=(), protect_below=1400.0, verbose=False, k_nbr=1.8, k_conf=0.8,
               k_prot=0.45, rmax=3.2, rmin=1.0):
    call, ep, s, code = data
    zs = expand_zones(jump_zones, s_end)
    centers, lab, wt, zone_id = [], [], [], []
    for zi, (a, b, l, opts) in enumerate(zs):
        sp = float(opts.get("spacing", 12.0))
        first = len(centers)
        if a == 0:
            centers.append(0.0); lab.append(l); wt.append(1.0); zone_id.append(zi); a = 3.0
        n = 0 if opts.get("skip") else max(1, int(round((b - a) / sp)))
        for i in range(n):
            centers.append(a + (i + 0.5) * (b - a) / n); lab.append(l); wt.append(float(opts.get("weight", 1.0))); zone_id.append(zi)
        if len(centers) - first == 1 and "weight" not in opts:
            wt[-1] = 1.35
    centers, lab, wt, zone_id = np.array(centers), np.array(lab), np.array(wt), np.array(zone_id)
    T, ngames = [], []
    for sc, zi in zip(centers, zone_id):
        sp = float(zs[zi][3].get("spacing", 12.0))
        tpl, n = template_at(sc, call, ep, s, code, half=1.0 if sc == 0 else min(5.0, sp / 2 + 1.0))
        T.append(tpl); ngames.append(n)
    T = np.array(T)
    D = np.linalg.norm(T[:, None] - T[None], axis=2)
    prot = centers < protect_below
    cells = []
    order = np.argsort(centers)
    for k, sc in enumerate(centers):
        # local speed of the code: distance to the nearest cells on each side, scaled to 12 px
        left = [j for j in range(len(centers)) if centers[j] < sc]
        right = [j for j in range(len(centers)) if centers[j] > sc]
        nb = []
        if left:
            j = max(left, key=lambda j: centers[j]); nb.append(D[k, j] * 12.0 / max(sc - centers[j], 1e-6))
        if right:
            j = min(right, key=lambda j: centers[j]); nb.append(D[k, j] * 12.0 / max(centers[j] - sc, 1e-6))
        nbr = float(np.mean(nb))
        other = (lab != lab[k]) & (np.abs(centers - sc) > 30)
        if prot[k]:
            c1 = other & prot
            d1 = float(D[k][c1].min()) if c1.any() else 99.0
            R = max(rmin, min(k_nbr * nbr, k_conf * d1, rmax)); dconf, dprot = d1, 99.0
        else:
            c1, c2 = other & ~prot, other & prot
            d1 = float(D[k][c1].min()) if c1.any() else 99.0
            d2 = float(D[k][c2].min()) if c2.any() else 99.0
            lim = max(k_prot * d2, d2 - 0.8)
            R = max(0.3, min(k_nbr * nbr, k_conf * d1, lim, rmax)); dconf, dprot = d1, d2
            if lim < min(k_nbr * nbr, k_conf * d1, rmax) and wt[k] == 1.0:
                wt[k] = float(zs[zone_id[k]][3].get("boost", 2.5))   # it had to shrink because of a protected look-alike: it only fires close to its own place, so let it win there
        a = A_JUMP if lab[k] else A_RUN
        cells.append({"s": float(sc), "t": T[k], "R": R, "label": int(lab[k]), "nbr": nbr, "dconf": dconf, "dprot": dprot,
                      "games": ngames[k], "votes": {a: float(wt[k])}})
    for e in extra:  # hand-placed cells: {"t", "R", "label", "weight", "s"}
        a = A_JUMP if e["label"] else A_RUN
        cells.append({"s": float(e["s"]), "t": np.asarray(e["t"]), "R": float(e["R"]), "label": int(e["label"]), "nbr": 0.0,
                      "dconf": 0.0, "dprot": 0.0, "games": int(e.get("games", 1)), "votes": {a: float(e.get("weight", 1.0))}})
    if verbose:
        for k, c in enumerate(cells):
            if c["s"] >= verbose:
                print(f"cell {k:3d} s {c['s']:7.1f} {'JUMP' if c['label'] else 'run '} games {c['games']:3d} nbr {c['nbr']:4.2f} "
                      f"d_other {c['dconf']:5.2f} d_protected {c['dprot']:5.2f} R {c['R']:4.2f} weight {list(c['votes'].values())[0]:.2f}")
    return cells
