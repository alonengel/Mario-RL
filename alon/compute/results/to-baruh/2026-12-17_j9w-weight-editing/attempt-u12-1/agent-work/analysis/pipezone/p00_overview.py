"""Overview: shapes, state columns, per-episode first divergence between call 0 and call 1.
Usage: python p00_overview.py"""
import numpy as np
from pzc import load, SHORT

res0, tr0, z0 = load(0)
res1, tr1, z1 = load(1)
print("call0 rows", len(tr0["episode"]), "call1 rows", len(tr1["episode"]))
print("state cols:", sorted(z1.keys()))
print("trace keys:", {k: (v.shape, v.dtype) for k, v in tr1.items()})
for e in range(30):
    m0 = np.flatnonzero(tr0["episode"] == e)
    m1 = np.flatnonzero(tr1["episode"] == e)
    s0, s1 = tr0["step"][m0], tr1["step"][m1]
    # align by step
    common = np.intersect1d(s0, s1)
    first = None
    for s in common:
        i0 = m0[np.searchsorted(s0, s)]
        i1 = m1[np.searchsorted(s1, s)]
        if tr0["action"][i0] != tr1["action"][i1] or tr0["x_before"][i0] != tr1["x_before"][i1]:
            first = (s, i0, i1)
            break
    r0, r1 = res0["episodes"][e], res1["episodes"][e]
    if first is None:
        print(f"ep {e:2d}: no divergence in {len(common)} common steps; max0 {r0['max_x']} max1 {r1['max_x']}")
        continue
    s, i0, i1 = first
    print(f"ep {e:2d}: first diff step {s} x0 {tr0['x_before'][i0]} x1 {tr1['x_before'][i1]} act0 {SHORT[tr0['action'][i0]]}{'*' if tr0['random'][i0] else ''}"
          f" act1 {SHORT[tr1['action'][i1]]}{'*' if tr1['random'][i1] else ''}  start {r0['start_steps']}/{r1['start_steps']}"
          f"  max {r0['max_x']}->{r1['max_x']} len {r0['length']}->{r1['length']} end {r0['end']}->{r1['end']}")
