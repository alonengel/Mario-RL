"""Last decisions of the trace-002 games that die in the pipe2-pipe3 gap: height, action, unit 122/177 and the
R+A+B vs R+B margin of the current net."""
import numpy as np

from common import ME, SHORT, load_call

d = load_call(2, feat=False)
T = np.load(ME / "table_002.npz")
hc, qc = T["hc"], T["qc"]
ep, st, x, act, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
for e in (14, 16, 17, 23, 24, 25, 27, 1, 13, 0, 19):
    m = np.flatnonzero(ep == e)[-9:]
    print(f"ep {e}")
    for i in m:
        q = qc[i]
        print(f"   {st[i]:4d} x {x[i]:4d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '} h {T['height'][i]:4.0f} "
              f"h122 {hc[i, 122]:5.1f} h177 {hc[i, 177]:5.1f} h153 {hc[i, 153]:5.1f} RAB-RB {q[4] - q[3]:6.2f} "
              f"best {SHORT[q.argmax()]}")
