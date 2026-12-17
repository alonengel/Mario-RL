"""Where does u122 (the step-1 'Goomba close ahead while standing' lever) fire? Fraction of rows with h122 > 1 by x band,
and in the pipe zone among standing rows with a Goomba 5-45 px ahead (calls 000+001)."""
import numpy as np

from p3c import HERE, load_trace, exact_hidden

Z = np.load(HERE / "goomba_rel.npz")
X, PH, AHD = Z["x"], Z["ph"], Z["ahd"]
H = np.concatenate([exact_hidden(c)[1][:, 122] for c in (0, 1)]).astype(np.float64)
for lo, hi in ((0, 150), (150, 350), (350, 560), (560, 760), (760, 920), (920, 3200)):
    m = (X >= lo) & (X < hi)
    g = m & (PH == 0) & (AHD >= 5) & (AHD <= 45)
    print(f"x {lo}-{hi}: rows {m.sum():5d}, h122>1 in {(H[m] > 1).mean():.3f}; standing with a Goomba 5-45 px ahead: {g.sum():4d} rows, "
          f"h122>1 in {(H[g] > 1).mean() if g.any() else float('nan'):.2f}, mean {H[g].mean() if g.any() else float('nan'):.1f}")
