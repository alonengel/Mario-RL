"""Hand-designed circuits. Each function takes a weight dict (copied) and returns the edited dict."""
import numpy as np

def load(path="base.npz"):
    return {k: v.copy() for k, v in np.load(path).items()}

def save(w, path):
    for k in w: assert w[k].dtype == np.float32, k
    np.savez(path, **w)

def new_unit(w, idx, row, bias, col):
    """Overwrite hidden unit idx: input row (3136,), bias, output column (12,)."""
    w["7.weight"][idx] = np.asarray(row, np.float32)
    w["7.bias"][idx] = np.float32(bias)
    w["9.weight"][:, idx] = np.asarray(col, np.float32)

def circuit_wall(w, spare=177, c=8.0, X=10.0, delta=3.0, src=349):
    """Wall-stuck circuit. Gate G = min(h349, c) (h349 = the network's own 'stuck at a wall' unit).
    Q[3] += X*G/c ; Q[4] += (X+delta)*G/c.  Spare unit = ReLU(pre349 - c) subtracts the part above c."""
    W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
    col = np.zeros(12, np.float32)
    col[3] = -X / c
    col[4] = -(X + delta) / c
    new_unit(w, spare, W7[src].copy(), b7[src] - c, col)
    W9[3, src] += np.float32(X / c)
    W9[4, src] += np.float32((X + delta) / c)
    return w

def circuit_wall2(w, spares=(177, 374), theta=6.0, c=4.0, X=10.0, delta=3.0, src=349):
    """Wall-stuck circuit, version 2 (original unit 349 untouched).
    Gate g = clip((pre349 - theta)/c, 0, 1), built from two spare units:
      n1 = ReLU(pre349 - theta), n2 = ReLU(pre349 - theta - c),  g = (n1 - n2)/c.
    Q[3] += X*g ; Q[4] += (X+delta)*g."""
    W7, b7 = w["7.weight"], w["7.bias"]
    col = np.zeros(12, np.float32)
    col[3] = X / c
    col[4] = (X + delta) / c
    new_unit(w, spares[0], W7[src].copy(), b7[src] - theta, col)
    new_unit(w, spares[1], W7[src].copy(), b7[src] - theta - c, -col)
    return w

def circuit_doom(w, spares=(149, 16), theta=14.0, c=8.0, X=12.0, delta=-3.7, srcs=(122, 432)):
    """Enemy-doom circuit. S = pre122 + pre432 ('enemy very close' + 'trouble').
    Gate g = clip((S - theta)/c, 0, 1) from two spare units. Q[3] += X*g ; Q[4] += (X+delta)*g."""
    W7, b7 = w["7.weight"], w["7.bias"]
    row = W7[srcs[0]] + W7[srcs[1]]
    bias = b7[srcs[0]] + b7[srcs[1]]
    col = np.zeros(12, np.float32)
    col[3] = X / c
    col[4] = (X + delta) / c
    new_unit(w, spares[0], row.copy(), bias - theta, col)
    new_unit(w, spares[1], row.copy(), bias - theta - c, -col)
    return w

def circuit_tall(w, spares_gate=(254, 482), spares_wave=None, src_tall=379, src_wall=349,
                 tall_theta=4.0, tall_c=3.0, tall_bonus=4.0, amp=6.0, start=20.5, band=2.0, ramp=0.5, nbands=7):
    """Tall-pipe package.
    (a) tall gate t = clip((pre379 - tall_theta)/tall_c, 0, 1): Q[4] += tall_bonus*t  (keeps A held while rising along a tall pipe)
    (b) square-ish wave on pre349 for pre349 >= start, added to Q[4]:
        -amp on [start+ramp, start+ramp+band], +amp on the next band, and so on (nbands bands), 0 after the last.
        On the ground at a tall pipe the level of unit 349 moves by 2-3 units between walking frames, so the sign flips:
        A is released (action 3) and pressed again (action 4) within a few decisions."""
    W7, b7 = w["7.weight"], w["7.bias"]
    col4 = np.zeros(12, np.float32); col4[4] = 1.0
    # (a)
    k = tall_bonus / tall_c
    new_unit(w, spares_gate[0], W7[src_tall].copy(), b7[src_tall] - tall_theta, col4 * k)
    new_unit(w, spares_gate[1], W7[src_tall].copy(), b7[src_tall] - tall_theta - tall_c, -col4 * k)
    # (b) kinks: list of (threshold, slope change)
    kinks = []
    s1 = amp / ramp           # slope of the first ramp (0 -> -amp)
    s2 = 2 * amp / ramp       # slope of the later ramps (-amp <-> +amp)
    t = start
    kinks.append((t, -s1)); kinks.append((t + ramp, +s1))
    level = -1
    t = t + ramp + band
    for b in range(nbands - 1):
        sgn = +1 if level < 0 else -1          # going up if currently at -amp
        kinks.append((t, sgn * s2)); kinks.append((t + ramp, -sgn * s2))
        level = -level
        t = t + ramp + band
    # final ramp back to 0
    sgn = +1 if level < 0 else -1
    kinks.append((t, sgn * s1)); kinks.append((t + ramp, -sgn * s1))
    assert spares_wave is not None and len(spares_wave) >= len(kinks), (len(kinks))
    for (thr, slope), u in zip(kinks, spares_wave):
        new_unit(w, u, W7[src_wall].copy(), b7[src_wall] - thr, col4 * slope)
    return w, kinks

def pwl_on_unit(w, spares, points, src=349, action=4):
    """Add a piecewise-linear function f(pre_src) to Q[action]: f = 0 below the first point, linear between
    points, constant after the last one. One spare unit per point: ReLU(pre_src - h_i) with weight = slope change."""
    W7, b7 = w["7.weight"], w["7.bias"]
    hs = [p[0] for p in points]; vs = [p[1] for p in points]
    slopes = [(vs[i+1] - vs[i]) / (hs[i+1] - hs[i]) for i in range(len(points) - 1)] + [0.0]
    prev = 0.0
    assert len(spares) >= len(points)
    kinks = []
    for i, (h, s) in enumerate(zip(hs, slopes)):
        col = np.zeros(12, np.float32); col[action] = s - prev
        new_unit(w, spares[i], W7[src].copy(), b7[src] - h, col)
        kinks.append((h, s - prev)); prev = s
    return w, kinks

TALL_POINTS = [(12.5, 0), (13, 3), (20.25, 3), (20.75, -3), (23.0, -3), (23.5, 10), (25.5, 10), (26, -3), (28, -3), (28.5, 10),
               (30.5, 10), (31, -3), (33, -3), (33.5, 10), (35.5, 10), (36, -3), (38, -3), (38.5, 10)]

def circuit_doom_press(w, spare=109, theta=38.0, slope=1.5, srcs=(122, 432)):
    """Late-doom press: when S = pre122 + pre432 exceeds theta the enemy is about two decisions away.
    Q[4] += slope * ReLU(S - theta): after the release of step 2, press right+A+B even if the network's own
    jump cue has not peaked."""
    W7, b7 = w["7.weight"], w["7.bias"]
    col = np.zeros(12, np.float32); col[4] = slope
    new_unit(w, spare, (W7[srcs[0]] + W7[srcs[1]]).copy(), b7[srcs[0]] + b7[srcs[1]] - theta, col)
    return w

def circuit_unnoticed(w, spares=(7, 96), theta=26.0, c=4.0, bonus=3.0, srcs=(122, 432)):
    """'Enemy close ahead but the network is calm': E = pre122 - pre432.
    Gate g = clip((E - theta)/c, 0, 1). All five actions that hold A (2, 4, 5, 7, 9) get +bonus*g,
    so the network's own narrowly losing jump (usually action 7) wins."""
    W7, b7 = w["7.weight"], w["7.bias"]
    row = W7[srcs[0]] - W7[srcs[1]]
    bias = b7[srcs[0]] - b7[srcs[1]]
    col = np.zeros(12, np.float32)
    for a in (2, 4, 5, 7, 9): col[a] = bonus / c
    new_unit(w, spares[0], row.copy(), bias - theta, col)
    new_unit(w, spares[1], row.copy(), bias - theta - c, -col)
    return w

def pwl_generic(w, spares, points, row, bias, col_unit):
    """Add f(pre) * col_unit to the Q values, where pre = row.f + bias and f is piecewise linear through
    `points` (0 below the first point, constant after the last)."""
    hs = [p[0] for p in points]; vs = [p[1] for p in points]
    slopes = [(vs[i+1] - vs[i]) / (hs[i+1] - hs[i]) for i in range(len(points) - 1)] + [0.0]
    prev = 0.0; kinks = []
    assert len(spares) >= len(points)
    for i, (h, s) in enumerate(zip(hs, slopes)):
        new_unit(w, spares[i], np.asarray(row, np.float32).copy(), np.float32(bias - h), np.asarray(col_unit, np.float32) * np.float32(s - prev))
        kinks.append((h, s - prev)); prev = s
    return w, kinks

def circuit_unnoticed2(w, spares=(7, 96, 276, 150), points=((35, 0), (38, 3), (52, 3), (56, 0)), srcs=(122, 432)):
    """'Enemy close ahead but the network is calm': E = pre122 - pre432. For E between about 30 and 54 all
    five actions that hold A (2, 4, 5, 7, 9) get +3, so the network's own narrowly losing jump wins."""
    W7, b7 = w["7.weight"], w["7.bias"]
    col = np.zeros(12, np.float32)
    for a in (2, 4, 5, 7, 9): col[a] = 1.0
    return pwl_generic(w, spares, list(points), W7[srcs[0]] - W7[srcs[1]], b7[srcs[0]] - b7[srcs[1]], col)
