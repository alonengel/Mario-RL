"""Multi-row montage: one row per (call, ep, from, to) sequence, cropped tiles (rows 30-83, 56 columns around Mario),
same tile layout as mont.py. Rows are padded to the longest sequence.
python work/analysis/pipe3-zone-v2/mrows.py OUT.png CALL:EP:FROM:TO [CALL:EP:FROM:TO ...] [--scale K]"""
import sys

import numpy as np

from mont import tile
from p3c import HERE, load_trace, montage, save_png

argv = sys.argv[1:]
scale = 3
if "--scale" in argv:
    k = argv.index("--scale")
    scale = int(argv[k + 1])
    argv = argv[:k] + argv[k + 2:]
out, specs = argv[0], argv[1:]
cache = {}
seqs = []
for s in specs:
    c, e, a, b = map(int, s.split(":"))
    if c not in cache:
        t, _ = load_trace(c)
        cache[c] = (t, np.load(HERE / f"loc_{c:03d}.npz"), np.load(HERE / f"lab_{c:03d}.npz"))
    t, L, P = cache[c]
    rows = np.flatnonzero(t["episode"] == e)
    seqs.append([tile(t, L, P, rows, p, scale, True) for p in range(a, min(b, len(rows)))])
n = max(len(s) for s in seqs)
blank = np.full_like(seqs[0][0], 60)
imgs = []
for s in seqs:
    imgs += s + [blank] * (n - len(s))
save_png(HERE / "img" / out, montage(imgs, cols=n))
print("saved", HERE / "img" / out, len(seqs), "rows x", n)
