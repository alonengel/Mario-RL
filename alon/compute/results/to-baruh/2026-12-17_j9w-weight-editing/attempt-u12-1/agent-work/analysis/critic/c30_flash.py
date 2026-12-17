"""Does the flash phase of the '?' blocks decide whether unit 10 fires at the first-Goomba landing?
Pairs of recorded target-pattern landings with the same camera in all 4 frames (A fires, B does not). Pixels that differ
between A and B outside the HUD (rows < 12), outside Mario's box and outside the Goomba's box are the flashing '?'
blocks (checked: they sit on the '?' block positions). Transplant them A->B and B->A, also the HUD rows, and recompute
pre139 exactly.
Usage: python work/analysis/critic/c30_flash.py"""
import numpy as np

from crlib import load, nets, obs_for, features

w = nets()["try2"]
W139, b139 = w["7.weight"][139].astype(np.float64), float(w["7.bias"][139])
D = {c: load(c) for c in (0, 2, 3)}


def get(c, ep, st):
    d = D[c]
    i = int(np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0])
    o = obs_for(d["tr"], d["rows"][i:i + 1])[0]
    r = d["rows"][i]
    z = d["tr"]
    # per-frame camera and Mario box from the state table rows i-3..i (same episode, consecutive)
    cams = [int(d["camera_x"][i - 3 + k]) for k in range(4)]
    boxes = [(int(d["mario_row_bottom"][i - 3 + k]), float(d["mario_col_pred"][i - 3 + k])) for k in range(4)]
    return o, cams, boxes


def p139(obs):
    return features(w, np.asarray(obs)).astype(np.float64) @ W139 + b139


def mask_static_diff(a, b, boxes_a, boxes_b):
    m = np.abs(a.astype(int) - b.astype(int)) > 12
    m[:, :12, :] = False
    for k in range(4):
        for (bot, col) in (boxes_a[k], boxes_b[k]):
            c0, c1 = max(int(col) - 5, 0), min(int(col) + 6, 84)
            m[k, max(bot - 9, 0):min(bot + 3, 84), c0:c1] = False
    m[:, 60:, 60:] = False  # the Goomba on the ground to the right of Mario
    return m


PAIRS = [((2, 16, 46), (3, 12, 44)), ((2, 11, 35), (3, 12, 44)), ((2, 16, 46), (3, 28, 28))]
for A, B in PAIRS:
    oa, ca, ba = get(*A)
    ob, cb, bb = get(*B)
    print(f"\nA = c{A[0]} ep{A[1]} s{A[2]} cams {ca};  B = c{B[0]} ep{B[1]} s{B[2]} cams {cb}")
    if ca != cb:
        print("   cameras differ: transplant only where the cameras of a frame agree")
    m = mask_static_diff(oa, ob, ba, bb)
    for k in range(4):
        if ca[k] != cb[k]:
            m[k] = False
    rr, cc = np.nonzero(m.any(0))
    print(f"   differing static pixels: {m.sum()} (rows {rr.min() if len(rr) else '-'}..{rr.max() if len(rr) else '-'}, "
          f"cols {cc.min() if len(cc) else '-'}..{cc.max() if len(cc) else '-'})")
    b_flash = ob.copy()
    b_flash[m] = oa[m]
    a_flash = oa.copy()
    a_flash[m] = ob[m]
    b_hud = ob.copy()
    b_hud[:, :12] = oa[:, :12]
    a_hud = oa.copy()
    a_hud[:, :12] = ob[:, :12]
    vals = p139([oa, ob, b_flash, a_flash, b_hud, a_hud])
    print(f"   pre139: A {vals[0]:6.2f}  B {vals[1]:6.2f} | B with A's '?' phase {vals[2]:6.2f} | A with B's '?' phase "
          f"{vals[3]:6.2f} | B with A's HUD {vals[4]:6.2f} | A with B's HUD {vals[5]:6.2f}")
