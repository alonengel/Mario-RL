"""Camera and key units at selected gap decisions (current network)."""
import numpy as np

from common import ME, NETS, SHORT, load_call, load_net, pre

w = load_net(NETS[2])
keys = [(0, 10, 298), (2, 10, 130), (0, 20, 103), (2, 20, 97), (0, 22, 135), (0, 21, 103), (2, 9, 78), (2, 22, 99),
        (2, 1, 78), (2, 13, 75), (2, 9, 80), (2, 10, 132), (2, 20, 99), (2, 8, 84), (2, 22, 101), (2, 26, 135),
        (0, 23, 81), (2, 1, 77), (2, 13, 74), (2, 9, 79), (2, 17, 92), (2, 21, 152), (2, 24, 80), (2, 17, 93),
        (2, 21, 153), (2, 24, 81)]
D = {c: load_call(c) for c in (0, 2)}
T = {c: np.load(ME / f"track{c:03d}.npz") for c in (0, 2)}
for c, e, s in keys:
    d = D[c]
    i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
    hh = np.maximum(pre(w, d["feat"][i:i + 1])[0], 0)
    cam = T[c]["cam"][i]
    x = d["x_before"][i]
    print(f"c{c} ep{e:2d} s{s:3d} x{x} h{T[c]['height'][i]:5.1f} cam{cam:6.1f} sx{x - cam:6.1f} "
          f"act {SHORT[d['action'][i]]:4s} | 153={hh[153]:5.1f} 189={hh[189]:5.1f} 447={hh[447]:5.1f} "
          f"429={hh[429]:5.1f} 463={hh[463]:5.1f} 15={hh[15]:4.1f}")
