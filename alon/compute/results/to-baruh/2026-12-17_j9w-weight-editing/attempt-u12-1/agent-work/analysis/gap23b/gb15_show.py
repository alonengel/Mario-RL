"""Picture strip of one game: the newest recorded frame of each decision S0..S1 (picture rows R0..83, columns C0..C1,
scaled), labelled with step, x, the recorded action (* = random, N = noop) and the step-4 a_pref (best A-action Q minus
best non-A Q on that observation). Writes work/analysis/gap23b/img/NAME.png.
Usage: python work/analysis/gap23b/gb15_show.py CALL EP S0 S1 NAME [COLS] [SCALE] [R0 C0 C1]"""
import sys
import numpy as np
from gblib import load, HERE, ROOT, SHORT, write_png, montage, cache, apref

sys.path.insert(0, str(ROOT / "work" / "analysis" / "late"))
from latelib import draw_text  # noqa: E402

call, e, s0, s1, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 20
c0 = int(sys.argv[9]) if len(sys.argv) > 9 else 0
c1 = int(sys.argv[10]) if len(sys.argv) > 10 else 84
res, tr, z = load(call)
c = cache(call)
pos = {int(r): k for k, r in enumerate(c["rows"])}
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= s0) & (tr["step"] <= s1))
ims = []
for i in m:
    p = tr["picture"][i][r0:84, c0:c1].copy()
    big = np.kron(p, np.ones((scale, scale), dtype=np.uint8))
    k = pos.get(int(i), -1)
    ap = f"{apref(c['q'][k])[0]:+.1f}" if k >= 0 else "?"
    big[0:13, 0:min(big.shape[1], 120)] = 255
    draw_text(big, 1, 1, f"s{tr['step'][i]} x{tr['x_before'][i]}", 0, 2)
    big[13:25, 0:min(big.shape[1], 120)] = 255
    draw_text(big, 14, 1, (SHORT[tr["action"][i]] + ("*" if tr["random"][i] else "")).replace("0", "N") + " " + ap, 0, 2)
    ims.append(big)
img = montage(ims, cols=cols, scale=1, sep=3, fill=0)
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", img)
print(f"wrote img/{name}.png ({len(ims)} frames)")
