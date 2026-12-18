"""Second look at pit-sensitive conv features (bottom row cells), from the data saved by a22_pit.py."""
import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=250)
z = np.load("work/pit_data.npz")
F, pit, x, ep = z["F"], z["pit"], z["x"], z["ep"]   # F: (N, 64, 7) bottom-row features
haspit = pit.any(1)
print("N", len(F), "pit frames", haspit.sum())
for c in range(2, 7):
    centre = slice(8 * c + 14, 8 * c + 22)
    A = pit[:, centre].all(1)
    B = ~haspit
    fa, fb = F[A][:, :, c], F[B][:, :, c]
    live = (fb.std(0) > 0.05) | (fa.std(0) > 0.05)
    d = (fa.mean(0) - fb.mean(0)) / (0.5 * (fa.std(0) + fb.std(0)) + 0.05)
    d[~live] = 0
    o = np.argsort(-np.abs(d))[:6]
    print(f"\ncell (6,{c}), pit over columns {centre.start}-{centre.stop - 1}: {A.sum()} pit frames (x {x[A].min()}..{x[A].max()}), {B.sum()} no-pit frames")
    for ch in o:
        print(f"   ch {ch:2d} d'={d[ch]:6.2f}  pit: mean {fa[:, ch].mean():6.2f} min {fa[:, ch].min():6.2f} max {fa[:, ch].max():6.2f} | no pit: mean {fb[:, ch].mean():6.2f} q1% {np.quantile(fb[:, ch], .01):6.2f} q5% {np.quantile(fb[:, ch], .05):6.2f} q95% {np.quantile(fb[:, ch], .95):6.2f} q99% {np.quantile(fb[:, ch], .99):6.2f} max {fb[:, ch].max():6.2f}")
