"""Show decisions of one episode with Q (current network = step 2 unless --net) and selected unit activations.
python show.py CALL EP FROM TO [--units 122,139,432] [--net 0|1|2]"""
import argparse

import numpy as np

from common import NETS, SHORT, load_net, qh, trace

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--units", default="122,139,432,349,177")
p.add_argument("--net", type=int, default=2)
a = p.parse_args()
t = trace(a.call)
w = load_net(NETS[a.net])
m = np.flatnonzero((t["episode"] == a.ep) & (t["step"] >= a.start) & (t["step"] <= a.end))
q, h, z = qh(w, t["feat"][m])
units = [int(u) for u in a.units.split(",")]
print("step  x    act   | Q-max for: n R Ra Rb Rab a L La Lb Lab d u | units " + " ".join(f"{u:>5d}" for u in units))
for k, i in enumerate(m):
    qq = q[k]
    rel = qq - qq.max()
    g = int(qq.argmax())
    act = t["action"][i]
    s = " ".join(f"{v:5.1f}" for v in rel)
    flag = "*" if t["random"][i] else " "
    mark = "" if g == act or t["random"][i] else f" (greedy {SHORT[g]})"
    print(f"{t['step'][i]:4d} {t['x_before'][i]:5d} {SHORT[act]:>4s}{flag} | max {qq.max():6.1f} | {s} | "
          + " ".join(f"{h[k, u]:5.1f}" for u in units) + mark)
