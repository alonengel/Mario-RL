"""Experimental variant H1 (built on log/steps/02/network.npz): keep A on the first decision after a take-off in the
pipe-3 gap. Dead unit 311 := relu(z153 - 14) (copy of unit 153's row, threshold 14) with output only to Q[A]
(action 5, 'A alone') = +0.5 per unit of activation.
Writes work/agents2/pipe3-units/h1_hold153_a.npz"""
import numpy as np

from common import ME, NETS, load_net

D, SRC, T, K, ACT = 311, 153, 14.0, 0.5, 5
w = load_net(NETS[2])
w["7.weight"][D, :] = w["7.weight"][SRC, :]
w["7.bias"][D] = np.float32(w["7.bias"][SRC] - T)
w["9.weight"][:, D] = 0.0
w["9.weight"][ACT, D] = np.float32(K)
for k in w:
    assert w[k].dtype == np.float32
np.savez(ME / "h1_hold153_a.npz", **w)
print("saved h1_hold153_a.npz")
