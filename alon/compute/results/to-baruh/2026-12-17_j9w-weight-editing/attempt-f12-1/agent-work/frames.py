import numpy as np, sys
sys.path.insert(0, "work")
from png import write_png, sheet
call, E, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ncol = int(sys.argv[6]) if len(sys.argv)>6 else 6
scale = int(sys.argv[7]) if len(sys.argv)>7 else 4
r0 = int(sys.argv[8]) if len(sys.argv)>8 else 28
t = np.load("log/calls/%s/trace.npz"%call)
m = np.flatnonzero(t["episode"]==E)
sel = m[lo:hi] if hi!=0 else m[lo:]
def enh(p):
    p = p[r0:].astype(np.float32)
    # stretch contrast around the sky value
    return np.clip((p-60)*1.6, 0, 255).astype(np.uint8)
pics = [enh(t["picture"][i]) for i in sel]
write_png(out, sheet(pics, ncol, scale=scale, pad=3))
print([ (int(t["step"][i]), int(t["x_before"][i]), int(t["action"][i]), int(t["random"][i])) for i in sel])
