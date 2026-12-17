"""Render frames with the state-table estimate drawn on them, for visual checking.

Usage: python validate.py CALL NAME ROW [ROW ...]      (rows = trace row indices)
       python validate.py CALL NAME --preset K          (K-th preset group, see PRESETS below)
Writes work/analysis/state/img/NAME.png (6 tiles per line, each tile = 24x24 picture px around Mario, scaled x7;
--preset writes NAME_0, NAME_1 with 18 tiles each) and prints one line per tile. Marker: dotted box around the
detected Mario (rows top..bottom, centre col +-3); tick marks at top/bottom at the PREDICTED column; a short white
bar at the right of the box if on_ground; a dashed vertical line at the predicted column if not found.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, write_png, NAMES

SC = 7
R0 = 12
HALF = 12   # crop half-size (picture px) around Mario


def tile(p, z, i):
    """crop of the picture around Mario (predicted column; detected rows or row 60), scaled x SC."""
    jc = z["mario_col_pred"][i]
    rc = (z["mario_row_top"][i] + z["mario_row_bottom"][i]) / 2 if z["found"][i] else 62
    cc0 = int(np.clip(round(jc) - HALF, 0, 84 - 2 * HALF))
    rr0 = int(np.clip(round(rc) - HALF, R0, 84 - 2 * HALF))
    crop = p[rr0:rr0 + 2 * HALF, cc0:cc0 + 2 * HALF].astype(np.float32)
    im = np.clip((crop - 30) * 1.5, 0, 255).astype(np.uint8)
    im = np.kron(im, np.ones((SC, SC), np.uint8))
    H, W = im.shape

    def put(r, c, val):
        if 0 <= r < H and 0 <= c < W:
            im[r, c] = val

    cpx = int(round((jc - cc0 + 0.5) * SC))
    for r in range(0, 8):                         # predicted column ticks (top and bottom)
        put(r, cpx, 255)
        put(r, cpx + 1, 0)
        put(H - 1 - r, cpx, 255)
        put(H - 1 - r, cpx + 1, 0)
    if z["found"][i]:
        t, b, c = z["mario_row_top"][i] - rr0, z["mario_row_bottom"][i] - rr0, z["mario_col"][i] - cc0
        r0, r1 = t * SC - 2, (b + 1) * SC + 1
        c0, c1 = int(round((c - 3 + 0.5) * SC)), int(round((c + 3 + 0.5) * SC))
        for c_ in range(c0, c1 + 1):
            put(r0, c_, 255 if c_ % 2 else 0)
            put(r1, c_, 255 if c_ % 2 else 0)
        for r_ in range(r0, r1 + 1):
            put(r_, c0, 255 if r_ % 2 else 0)
            put(r_, c1, 255 if r_ % 2 else 0)
        if z["on_ground"][i]:
            for r_ in range(r1 - 6, r1 + 1):
                for k in range(3):
                    put(r_, c1 + 2 + k, 255)
    else:
        for r_ in range(0, H, 6):                 # dashed line at predicted column when not found
            put(r_, cpx, 0)
            put(r_ + 1, cpx, 255)
    return im


def render(call, name, rows):
    res, tr = load_call(call)
    z = dict(np.load(HERE / f"state_{call:03d}.npz"))
    tiles = [tile(tr["picture"][i], z, i) for i in rows]
    cols = 6 if len(tiles) > 4 else len(tiles)
    h, w = tiles[0].shape
    nr = (len(tiles) + cols - 1) // cols
    out = np.full((nr * (h + 4) - 4, cols * (w + 4) - 4), 60, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        out[r * (h + 4):r * (h + 4) + h, c * (w + 4):c * (w + 4) + w] = t
    (HERE / "img").mkdir(exist_ok=True)
    write_png(HERE / "img" / f"{name}.png", out)
    for k, i in enumerate(rows):
        fl = [n for n in ("on_ground", "airborne", "ascending", "descending", "can_jump", "blocked", "solid_below")
              if z[n][i]]
        print(f"tile {k:2d} row {i:5d} ep {z['episode'][i]:2d} st {z['step'][i]:4d} x {z['x_before'][i]:4d} "
              f"cam {z['camera_x'][i]:4d} sx {z['mario_screen_x'][i]:3d} pred {z['mario_col_pred'][i]:5.1f} "
              f"found {int(z['found'][i])} col {z['mario_col'][i]:5.1f} rows {z['mario_row_top'][i]}-{z['mario_row_bottom'][i]} "
              f"mass {z['mario_mass'][i]:4.0f} dy {z['dy'][i]:4.0f} act {NAMES[z['action'][i]]}{'*' if z['random'][i] else ''} "
              f"{' '.join(fl)}")


def presets(z, k):
    rng = np.random.default_rng(k)
    f, xb, b = z["found"], z["x_before"], z["mario_row_bottom"]
    sx = z["mario_screen_x"]

    def pick(mask, m):
        idx = np.flatnonzero(mask)
        return list(rng.choice(idx, size=min(m, len(idx)), replace=False)) if len(idx) else []

    if k == 0:   # diverse
        groups = [
            (sx <= 4) & (xb > 600) & (xb < 620), 3,           # stuck left edge on pipe 2
            (xb >= 715) & (xb <= 724), 3,                      # pipe 3 base
            f & (z["dy"] <= -2), 3,                           # ascending
            f & (z["dy"] >= 2), 3,                            # descending
            (xb > 270) & (xb < 315), 3,                       # first Goomba region
            (xb < 120), 3,                                    # start: hill/bush
            (xb > 880) & (xb < 905), 3,                       # pipe 4 base
            (xb > 1000), 3,                                   # far
            ~f, 6,                                            # not found
            f & (b == 73), 3,                                 # suspicious feet row
            np.ones(len(f), bool), 3,                         # random
        ]
    else:
        groups = [np.ones(len(f), bool), 36]
    rows = []
    for g in range(0, len(groups), 2):
        rows += pick(groups[g], groups[g + 1])
    return [int(r) for r in rows]


if __name__ == "__main__":
    call, name = int(sys.argv[1]), sys.argv[2]
    if sys.argv[3] == "--preset":
        z = dict(np.load(HERE / f"state_{call:03d}.npz"))
        rows = presets(z, int(sys.argv[4]))
        for k in range(0, len(rows), 18):
            print(f"== {name}_{k // 18}")
            render(call, f"{name}_{k // 18}", rows[k:k + 18])
    else:
        rows = [int(a) for a in sys.argv[3:]]
        render(call, name, rows)
