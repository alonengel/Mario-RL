"""Per-cell decomposition of unit 122's pre-activation (sum over the 64 channels of each 7x7 conv cell) for chosen rows.
Shows which screen cells carry the difference between pair approaches where 122 fires in the take-off window and where
it does not. Column j of the 7x7 grid sees picture columns 8j..8j+35 (screen x ~24j..24j+107).
Usage: python work/analysis/pair2/q04_cells122.py CALL:EP:STEP [CALL:EP:STEP ...] [--unit U]"""
import sys

import numpy as np

from q00_lib import HERE, ROOT, load, try4

args = sys.argv[1:]
unit = 122
if "--unit" in args:
    k = args.index("--unit")
    unit = int(args[k + 1])
    args = args[:k] + args[k + 2:]
w = try4()
Wr = w["7.weight"][unit].astype(np.float64).reshape(64, 7, 7)
b = float(w["7.bias"][unit])
cache = {}
for spec in args:
    call, ep, st = (int(v) for v in spec.split(":"))
    if call not in cache:
        d = load(call)
        f = np.load(HERE / f"feat_{call:03d}.npy", mmap_mode="r") if call == 5 else \
            np.load(ROOT / "work" / "analysis" / "landing" / f"feat_{call:03d}.npy", mmap_mode="r")
        cache[call] = (d, f)
    d, f = cache[call]
    k = np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0]
    F = np.asarray(f[k], dtype=np.float64).reshape(64, 7, 7)
    c = np.einsum("cij,cij->ij", F, Wr)
    print(f"\nc{call} e{ep} s{st} x{d['x_before'][k]} msx {d['s_mario_screen_x'][k]} dc1 {d['dc1'][k]:.1f} "
          f"pre{unit} {d['pre4'][k, unit]:.2f} (cells sum {c.sum() + b:.2f}, bias {b:.2f})")
    for i in range(7):
        print("   " + " ".join(f"{v:6.1f}" for v in c[i]))
