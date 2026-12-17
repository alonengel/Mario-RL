"""One row of tiles per died episode: the last N decisions (newest picture), cropped to the lower part of the screen.
Usage: python work/analysis/enemies/death_sheet.py NAME N EP [EP ...]
Writes work/analysis/enemies/img/NAME.png; prints the tile legend."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png, NAMES  # noqa: E402

name, n = sys.argv[1], int(sys.argv[2])
eps = [int(a) for a in sys.argv[3:]]
res, tr = load_call(0)
imgs = []
for e in eps:
    m = np.flatnonzero(tr["episode"] == e)[-n:]
    line = []
    for i in m:
        p = tr["picture"][i][30:84].astype(np.float32)
        imgs.append(np.clip((p - 20) * 1.4, 0, 255).astype(np.uint8))
        line.append(f"{tr['step'][i]}:{tr['x_before'][i]}:{NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''}")
    print(f"ep {e}: " + " | ".join(line))
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=n, scale=2, fill=255))
