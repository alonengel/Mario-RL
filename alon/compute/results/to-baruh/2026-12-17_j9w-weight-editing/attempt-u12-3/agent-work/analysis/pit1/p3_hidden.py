"""Exact float32 hidden activations and Q for all rebuilt rows of call 001 (weights of call 001), saved to hid_c1.npz.
Checks them against the recorded q / hidden. For call 000 the round-1 file low-regime/hidden_exact.npz is used."""
import numpy as np

from pitcommon import HERE, ROOT, load_trace, run_forward, stack_index, weights

t, _ = load_trace(1)
w = weights(1)
rows, q, h = run_forward(w, t)
err_q = np.abs(q - t["q"][rows]).max()
agree = (q.argmax(1) == t["q"][rows].argmax(1)).mean()
err_h = np.abs(h - t["hidden"][rows].astype(np.float32)).max()
print("call 1 rows", len(rows), "max |dQ|", err_q, "argmax agree", agree, "max |dh| (float16 record)", err_h)
np.savez(HERE / "hid_c1.npz", rows=rows, q=q.astype(np.float32), h=h.astype(np.float32))
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
print("call 0 exact file:", z["rows"].shape, z["h"].shape)
b = np.load(ROOT / "base.npz")
w1 = weights(1)
d9 = np.argwhere(w1["9.weight"] != b["9.weight"])
print("call 1 vs base: 9.weight changed entries", d9.tolist(), "7.* equal:",
      bool((w1["7.weight"] == b["7.weight"]).all() and (w1["7.bias"] == b["7.bias"]).all()),
      "9.bias equal:", bool((w1["9.bias"] == b["9.bias"]).all()))
