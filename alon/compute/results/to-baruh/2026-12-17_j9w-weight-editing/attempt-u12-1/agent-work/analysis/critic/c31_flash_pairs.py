"""Flash-phase effect on unit 139 at first-Goomba landing frames, over all usable pairs.
Rows: calls 0-3, x 236-280, pre139 > 4 (landing-frame / falling states). Pairs = two rows from different games whose
4 frames have identical cameras. The static pixels that differ (outside the HUD, Mario's boxes and the Goomba area) are
the flashing '?' blocks; they are transplanted from one row to the other and pre139 is recomputed exactly.
Prints, per row, the range of pre139 over the flash phases found among its partners.
Usage: python work/analysis/critic/c31_flash_pairs.py"""
import numpy as np

from crlib import load, nets, obs_for, features

w = nets()["try2"]
W139, b139 = w["7.weight"][139].astype(np.float64), float(w["7.bias"][139])
items = []
for c in (0, 1, 2, 3):
    d = load(c)
    m = np.flatnonzero((d["x_before"] >= 236) & (d["x_before"] < 280) & (d["pre2"][:, 139] > 4))
    for i in m:
        if i < 3 or d["episode"][i - 3] != d["episode"][i]:
            continue
        cams = tuple(int(d["camera_x"][i - 3 + k]) for k in range(4))
        boxes = [(int(d["mario_row_bottom"][i - 3 + k]), float(d["mario_col_pred"][i - 3 + k])) for k in range(4)]
        o = obs_for(d["tr"], d["rows"][i:i + 1])[0]
        items.append(dict(c=c, ep=int(d["episode"][i]), st=int(d["step"][i]), x=int(d["x_before"][i]), cams=cams,
                          boxes=boxes, o=o, p=float(d["pre2"][i, 139]), pa=int(d["a_held_prev"][i])))
# deduplicate identical observations (same game state in several calls)
uniq, seen = [], set()
for it in items:
    k = it["o"].tobytes()
    if k not in seen:
        seen.add(k)
        uniq.append(it)
print(f"rows {len(uniq)}")


def p139(obs):
    return features(w, np.asarray(obs)).astype(np.float64) @ W139 + b139


for a in uniq:
    partners = [b for b in uniq if b is not a and b["cams"] == a["cams"] and b["ep"] != a["ep"]]
    if not partners:
        continue
    variants = []
    for b in partners:
        m = np.abs(a["o"].astype(int) - b["o"].astype(int)) > 12
        m[:, :12, :] = False
        for k in range(4):
            for (bot, col) in (a["boxes"][k], b["boxes"][k]):
                c0, c1 = max(int(col) - 5, 0), min(int(col) + 6, 84)
                m[k, max(bot - 9, 0):min(bot + 3, 84), c0:c1] = False
        m[:, 60:, 60:] = False
        o2 = a["o"].copy()
        o2[m] = b["o"][m]
        variants.append(o2)
    vals = p139(variants)
    print(f"c{a['c']} ep{a['ep']:2d} s{a['st']:3d} x{a['x']} prevA {a['pa']} pre139 {a['p']:6.2f} | with partners' "
          f"'?' phases: min {vals.min():6.2f} max {vals.max():6.2f} (n {len(vals)})")
