"""Stack montage: for each listed decision, its 4 input pictures (oldest..newest) cropped to picture rows R0..R1 and
cols C0..C1 (default: around cell (4,2) = rows 32-67, cols 16-51, with margin), enlarged.  One line per decision.
usage: python mont_stack.py OUT.png [--crop R0 R1 C0 C1] ROWSPEC...   ROWSPEC = EP:POS (trace episode, position)
Label above the newest picture: E/P/X, phase letter, feet row and the values of c24(4,2) and c63(4,2)."""
import sys
from pathlib import Path

import numpy as np
from ld_common import load, NAMES
from font import draw_text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

K = 5


def main():
    args = sys.argv[1:]
    out = args.pop(0)
    R0, R1, C0, C1 = 24, 80, 8, 64
    call = 0
    if args and args[0] == "--call":
        call = int(args[1])
        args = args[2:]
    if args and args[0] == "--crop":
        R0, R1, C0, C1 = map(int, args[1:5])
        args = args[5:]
    d = load(hidden=False, call=call)
    t = d["t"]
    F = d["F"]
    tiles = []
    for spec in args:
        e, p = map(int, spec.split(":"))
        rr = np.flatnonzero(t["episode"] == e)
        r = rr[p]
        i = d["inv"][r]
        for k in range(4):
            pic = t["picture"][r - 3 + k][R0:R1, C0:C1]
            pic = upscale(pic, K)
            img = np.zeros((pic.shape[0] + 26, pic.shape[1], 3), np.uint8)
            img[26:] = pic[..., None]
            for g in range(0, 84, 8):
                if R0 <= g < R1:
                    img[26 + (g - R0) * K, :, 2] = 255
                if C0 <= g < C1:
                    img[26:, (g - C0) * K, 2] = 255
            # outline of cell (4,2): rows 32..67, cols 16..51
            y0, y1 = 26 + (32 - R0) * K, 26 + (68 - R0) * K - 1
            x0, x1 = (16 - C0) * K, (52 - C0) * K - 1
            img[y0:y1, x0:x0 + 2] = (255, 200, 0)
            img[y0:y1, x1 - 1:x1 + 1] = (255, 200, 0)
            img[y0:y0 + 2, x0:x1] = (255, 200, 0)
            img[y1 - 1:y1 + 1, x0:x1] = (255, 200, 0)
            f = d["feet_full"][r - 3 + k]
            if R0 <= f < R1:
                yy = 26 + int(f - R0) * K + K - 1
                img[yy:yy + 2, :8] = (255, 0, 0)
            if k == 0:
                draw_text(img, f"E{e} P{p} X{t['x_before'][r]}", 1, 2, (255, 255, 255), k=2)
            if k == 3 and i >= 0:
                letter = "L" if d["land"][i] else ("F" if d["fg"][i] else "GUDA?"[d["ph"][i]])
                draw_text(img, f"{letter} F{f:.0f} 24:{float(F[i, 24 * 49 + 30]):.1f} 63:{float(F[i, 63 * 49 + 30]):.1f}",
                          1, 2, (140, 255, 140), k=2)
            if k == 1:
                draw_text(img, f"{NAMES[t['action'][r]]}", 1, 2, (255, 255, 255), k=2)
            tiles.append(img)
    save_png(HERE / out, montage(tiles, 4))
    print("saved", out, len(tiles))


if __name__ == "__main__":
    main()
