"""Montage of random Goomba detections from different x ranges (marker under the detected foot column)."""
from fg import *  # noqa
from mont import labeled_tile, save

t, res, w = load_all()
d = np.load(HERE / "s4_det.npz")
gnear = d["gnear"]
x = t["x_before"]
rng = np.random.default_rng(0)
tiles = []
for lo, hi in [(150, 400), (400, 600), (600, 700), (700, 900), (900, 3200)]:
    cand = np.flatnonzero((gnear >= 0) & (x >= lo) & (x < hi))
    pick = rng.choice(cand, size=min(5, len(cand)), replace=False) if len(cand) else []
    for i in pick:
        marks = [(76, c, (0, 120, 255)) for c in range(gnear[i] - 2, gnear[i] + 3)] + \
                [(77, c, (0, 120, 255)) for c in range(gnear[i] - 2, gnear[i] + 3)]
        tiles.append(labeled_tile(t["picture"][i], f"E{t['episode'][i]} X{x[i]} G{gnear[i]}", scale=3, marks=marks))
save(HERE / "s4_validate.png", tiles, 5)
print(len(tiles))
