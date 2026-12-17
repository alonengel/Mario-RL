"""Labeled montages (tiny 3x5 pixel font). Usage as module: tile(row_index, label, scale) and save(...)."""
from fg import *  # noqa
from png import save_png, upscale, montage  # noqa

FONT = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", "R": "110101110101101", "A": "010101111101101",
    "B": "110101110101110", "L": "100100100100111", "N": "101111111111101", "O": "111101101101111",
    "U": "101101101101111", "P": "111101111100100", "D": "110101101101110", "*": "000101010101000",
    ":": "000010000010000", " ": "000000000000000", "x": "000101010101000", "-": "000000111000000",
    "Q": "111101101111001", "G": "111100101101111", "S": "111100111001111", "K": "101110100110101",
    "J": "001001001101111", "M": "101111111101101", "H": "101101111101101", "E": "111100111100111",
    "T": "111010010010010", "I": "111010010010111", "W": "101101111111101", "V": "101101101101010",
    "F": "111100111100100", "C": "111100100100111", "Y": "101101010010010", "Z": "111001010100111",
    "X": "000101010101000", ".": "000000000000010", "+": "000010111010000", "=": "000111000111000", "/": "001001010100100",
    ">": "100010001010100", "<": "001010100010001", "!": "010010010000010", "?": "111001011000010",
}


def text_img(s, scale=2, fg=(255, 255, 255), bg=(0, 0, 0)):
    s = s.upper()
    w = len(s) * 4 + 1
    im = np.zeros((7, w, 3), np.uint8)
    im[:] = bg
    for k, ch in enumerate(s):
        pat = FONT.get(ch, FONT["?"])
        for r in range(5):
            for c in range(3):
                if pat[r * 3 + c] == "1":
                    im[1 + r, 1 + k * 4 + c] = fg
    return upscale(im, scale)


def labeled_tile(pic, label, scale=3, marks=(), label_scale=2, fg=(255, 255, 255)):
    """pic: 84x84 uint8 grayscale; marks: list of (y, x, (r,g,b)) single picture pixels to color (outlined)."""
    rgb = np.repeat(pic[:, :, None], 3, axis=2).copy()
    for (y, x, col) in marks:
        if 0 <= y < 84 and 0 <= x < 84:
            rgb[y, x] = col
    big = upscale(rgb, scale)
    lab = text_img(label, label_scale, fg=fg)
    W = big.shape[1]
    strip = np.zeros((lab.shape[0], W, 3), np.uint8)
    strip[:, :min(W, lab.shape[1])] = lab[:, :W]
    return np.concatenate([strip, big], axis=0)


def save(path, tiles, cols):
    save_png(path, montage(tiles, cols=cols, pad=3, fill=60))
