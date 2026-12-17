"""Contrast figure: one row per episode, 7 decisions each, zoomed crop, labels with action and unit values.
Rows: survivors 2, 10, 19, 22 aligned at the decision before take-off (T-1); deaths 11, 16 aligned at the in-air
press; deaths 8, 27, 0 aligned two decisions before touchdown; death 7 at the random A*."""
from fg import *  # noqa
from mont import text_img, save
from png import upscale

t, res, w = load_all()
H = t["hidden"].astype(np.float64)
x, a, rnd, q = t["x_before"], t["action"], t["random"], t["q"]
dist = np.load(HERE / "s4_dist.npy")
ROWS = [(2, 42, "S2"), (10, 24, "S10"), (19, 21, "S19"), (22, 27, "S22"),
        (11, 23, "D11"), (16, 22, "D16"), (8, 18, "D8"), (27, 14, "D27"), (0, 19, "D0"), (7, 23, "D7")]
y0, y1, x0, x1, sc = 34, 78, 22, 82, 3
tiles = []
for e, p0, tag in ROWS:
    r = ep_rows(t, e)
    for k in range(7):
        p = p0 + k
        if p >= len(r):
            tiles.append(np.full((14 + 14 + (y1 - y0) * sc, (x1 - x0) * sc, 3), 40, np.uint8))
            continue
        i = r[p]
        crop = upscale(np.repeat(t["picture"][i][y0:y1, x0:x1, None], 3, axis=2), sc)
        l1 = text_img(f"{tag} P{p} X{x[i]} {SHORT[a[i]]}{'*' if rnd[i] else ''}", 2)
        l2 = text_img(f"Q{q[i].max():.0f} D{dist[i]:.0f} U122:{H[i, 122]:.0f} U139:{H[i, 139]:.0f}", 2,
                      fg=(255, 220, 120))
        W = crop.shape[1]
        s1 = np.zeros((l1.shape[0], W, 3), np.uint8)
        s1[:, :min(W, l1.shape[1])] = l1[:, :W]
        s2 = np.zeros((l2.shape[0], W, 3), np.uint8)
        s2[:, :min(W, l2.shape[1])] = l2[:, :W]
        tiles.append(np.concatenate([s1, s2, crop], 0))
save(HERE / "fig_contrast.png", tiles, 7)
print("saved fig_contrast.png", len(tiles))
