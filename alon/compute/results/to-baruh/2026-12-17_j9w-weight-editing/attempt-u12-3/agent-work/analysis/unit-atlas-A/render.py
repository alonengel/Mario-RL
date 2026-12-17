"""Tiny rendering helpers (no PIL): 3x5 bitmap font, labelled tiles, contribution overlays."""
import numpy as np

_F = {
    "0": ["###", "#.#", "#.#", "#.#", "###"], "1": [".#.", "##.", ".#.", ".#.", "###"],
    "2": ["###", "..#", "###", "#..", "###"], "3": ["###", "..#", ".##", "..#", "###"],
    "4": ["#.#", "#.#", "###", "..#", "..#"], "5": ["###", "#..", "###", "..#", "###"],
    "6": ["###", "#..", "###", "#.#", "###"], "7": ["###", "..#", "..#", ".#.", ".#."],
    "8": ["###", "#.#", "###", "#.#", "###"], "9": ["###", "#.#", "###", "..#", "###"],
    "A": [".#.", "#.#", "###", "#.#", "#.#"], "B": ["##.", "#.#", "##.", "#.#", "##."],
    "C": [".##", "#..", "#..", "#..", ".##"], "D": ["##.", "#.#", "#.#", "#.#", "##."],
    "E": ["###", "#..", "##.", "#..", "###"], "F": ["###", "#..", "##.", "#..", "#.."],
    "G": [".##", "#..", "#.#", "#.#", ".##"], "H": ["#.#", "#.#", "###", "#.#", "#.#"],
    "I": ["###", ".#.", ".#.", ".#.", "###"], "J": ["..#", "..#", "..#", "#.#", ".#."],
    "K": ["#.#", "#.#", "##.", "#.#", "#.#"], "L": ["#..", "#..", "#..", "#..", "###"],
    "M": ["#.#", "###", "###", "#.#", "#.#"], "N": ["##.", "#.#", "#.#", "#.#", "#.#"],
    "O": [".#.", "#.#", "#.#", "#.#", ".#."], "P": ["##.", "#.#", "##.", "#..", "#.."],
    "Q": [".#.", "#.#", "#.#", "##.", ".##"], "R": ["##.", "#.#", "##.", "#.#", "#.#"],
    "S": [".##", "#..", ".#.", "..#", "##."], "T": ["###", ".#.", ".#.", ".#.", ".#."],
    "U": ["#.#", "#.#", "#.#", "#.#", "###"], "V": ["#.#", "#.#", "#.#", "#.#", ".#."],
    "W": ["#.#", "#.#", "###", "###", "#.#"], "X": ["#.#", "#.#", ".#.", "#.#", "#.#"],
    "Y": ["#.#", "#.#", ".#.", ".#.", ".#."], "Z": ["###", "..#", ".#.", "#..", "###"],
    "+": ["...", ".#.", "###", ".#.", "..."], "-": ["...", "...", "###", "...", "..."],
    ".": ["...", "...", "...", "...", ".#."], ":": ["...", ".#.", "...", ".#.", "..."],
    "=": ["...", "###", "...", "###", "..."], "*": ["#.#", ".#.", "#.#", "...", "..."],
    "/": ["..#", "..#", ".#.", "#..", "#.."], " ": ["...", "...", "...", "...", "..."],
    "(": [".#.", "#..", "#..", "#..", ".#."], ")": [".#.", "..#", "..#", "..#", ".#."],
    "<": ["..#", ".#.", "#..", ".#.", "..#"], ">": ["#..", ".#.", "..#", ".#.", "#.."],
    "%": ["#.#", "..#", ".#.", "#..", "#.#"], "_": ["...", "...", "...", "...", "###"],
}
_GLYPH = {k: np.array([[c == "#" for c in row] for row in v], bool) for k, v in _F.items()}


def text_img(s, width, scale=2, fg=(255, 255, 255), bg=(0, 0, 0)):
    """One line of text rendered into an RGB strip of the given pixel width."""
    s = s.upper()
    h = 5 * scale + 2 * scale
    out = np.zeros((h, width, 3), np.uint8)
    out[:] = bg
    x = scale
    for ch in s:
        g = _GLYPH.get(ch, _GLYPH[" "])
        gg = np.repeat(np.repeat(g, scale, 0), scale, 1)
        if x + gg.shape[1] > width:
            break
        out[scale:scale + gg.shape[0], x:x + gg.shape[1]][gg] = fg
        x += 4 * scale
    return out


def gray_rgb(img):
    img = np.asarray(img, np.uint8)
    return np.repeat(img[:, :, None], 3, axis=2)


def upscale(img, k):
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


def overlay(pic, cmap, alpha_max=0.7, norm=None):
    """Tint an 84x84 picture with a 7x7 signed map: red = positive, blue = negative.
    Cell (i, j) is painted on the central 8x8 block of its receptive field: rows/cols 14+8i .. 21+8i."""
    base = gray_rgb(pic).astype(np.float32)
    s = norm if norm is not None else (np.abs(cmap).max() + 1e-9)
    for i in range(7):
        for j in range(7):
            v = cmap[i, j] / s
            a = min(abs(v), 1.0) * alpha_max
            col = np.array([255, 30, 0], np.float32) if v > 0 else np.array([0, 90, 255], np.float32)
            blk = base[14 + 8 * i:22 + 8 * i, 14 + 8 * j:22 + 8 * j]
            blk[:] = blk * (1 - a) + col * a
    return base.clip(0, 255).astype(np.uint8)


def heat7(cmap, k=12, norm=None):
    """7x7 signed map -> RGB heat image (white = 0, red = +, blue = -)."""
    s = norm if norm is not None else (np.abs(cmap).max() + 1e-9)
    v = np.clip(cmap / s, -1, 1)
    out = np.ones((7, 7, 3), np.float32) * 255
    pos = v > 0
    out[pos] = 255 - np.outer(v[pos], [0, 225, 255])
    out[~pos] = 255 - np.outer(-v[~pos], [255, 165, 0])
    return upscale(out.clip(0, 255).astype(np.uint8), k)


def labelled(tile_rgb, lines, scale=2):
    w = tile_rgb.shape[1]
    strips = [text_img(s, w, scale) for s in lines]
    return np.concatenate([tile_rgb] + strips, axis=0)


def grid(tiles, cols, pad=4, fill=60):
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), fill, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        out[pad + r * (h + pad): pad + r * (h + pad) + t.shape[0], pad + c * (w + pad): pad + c * (w + pad) + t.shape[1]] = t
    return out
