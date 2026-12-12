"""Synthetic probe inputs: take real consecutive pictures in which Mario is flying in clear sky,
erase him, and paste a walking Mario on the ground at the same column.  This gives the network's
answer to "Mario WALKS at this place" for places where the recorded Mario was always in the air.
Nothing is played: only forward computations on edited pictures.

python work/synth.py CALL  -> saves work/synth_CALL.npz (stacks uint8 (N,4,84,84), x, ep, col, gapL)"""
import sys
import numpy as np

SKY = 137


def walk_sprites(t, P):
    """A run of 4 consecutive clean walking sprites (rows 66..72, 8 cols) from the recording."""
    pic, ep = t["picture"], t["episode"]
    row, col, air, sc = P["row"], P["col"], P["air"], P["score"]
    runs = []
    n = len(ep)
    clean = np.zeros(n, bool)
    patch = {}
    for i in range(n):
        if air[i] or sc[i] < 0.9 or row[i] != 66:
            continue
        c = col[i]
        reg = pic[i, 58:73, c - 3:c + 9].astype(int)
        if reg.shape != (15, 12):
            continue
        if (reg[:8] == SKY).all() and (reg[:13, :2] == SKY).all() and (reg[:13, -2:] == SKY).all():
            clean[i] = True
            patch[i] = pic[i, 66:73, c - 1:c + 7].copy()
    for i in range(n - 3):
        if clean[i:i + 4].all() and ep[i] == ep[i + 3]:
            runs.append([patch[j] for j in range(i, i + 4)])
    return runs


def erase_and_paste(pics, rows, cols, sprites, keep=None):
    out = []
    for k, (p, r, c, s) in enumerate(zip(pics, rows, cols, sprites)):
        p = p.copy()
        if keep is not None and keep[k]:  # Mario already walks in this picture
            out.append(p)
            continue
        ring = p[r - 2:r + 9, c - 2:c + 8].copy()
        inner = np.zeros_like(ring, bool)
        inner[1:-1, 1:-1] = True
        if not (ring[~inner] == SKY).all():
            return None  # Mario was not in clear sky
        p[r - 1:r + 8, c - 1:c + 7] = SKY
        tgt = p[66:73, c - 1:c + 7]
        m = s != SKY
        m[6] = s[6] < 132  # row 72 is the top line of the ground: only the feet
        tgt[m] = s[m]
        out.append(p)
    return np.stack(out)


def build(call):
    t = np.load(f"log/calls/{call}/trace.npz")
    P = np.load(f"work/pos_{call}.npz")
    Z = np.load(f"work/pit_{call}.npz")
    runs = walk_sprites(t, P)
    print("walking sprite runs found:", len(runs))
    sprites = runs[0]
    pic, ep, xb = t["picture"], t["episode"], t["x_before"]
    row, col, air, sc = P["row"], P["col"], P["air"], P["score"]
    fly = air & (sc > 0.8) & (row <= 63) & (row >= 12)
    walk = ~air & (sc > 0.75) & (row >= 65) & (row <= 67)
    ok = fly | walk
    stacks, xs, eps, cs, gl, ridx = [], [], [], [], [], []
    for i in range(3, len(ep)):
        if ep[i] != ep[i - 3] or not ok[i - 3:i + 1].all() or not fly[i - 3:i + 1].any():
            continue
        s = erase_and_paste(pic[i - 3:i + 1], row[i - 3:i + 1], col[i - 3:i + 1], sprites, keep=walk[i - 3:i + 1])
        if s is None:
            continue
        stacks.append(s); xs.append(xb[i]); eps.append(ep[i]); cs.append(col[i]); gl.append(Z["left"][i]); ridx.append(i)
    np.savez_compressed(f"work/synth_{call}.npz", stacks=np.stack(stacks), x=np.array(xs), ep=np.array(eps),
                        col=np.array(cs), gapL=np.array(gl), idx=np.array(ridx))
    print("synthetic walking states:", len(xs))
    return np.stack(stacks)


if __name__ == "__main__":
    build(sys.argv[1])
