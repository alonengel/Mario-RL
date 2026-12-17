"""Exact float32 hidden activations + Q for the 13053 rebuilt rows of call 000 (base weights), via forward().
Saved to hidden_exact.npz in this folder (used by the edit evaluation)."""
import numpy as np

from lr_common import HERE, ROOT, load_trace, load_weights

import common  # noqa: E402  (work/scripts/common.py, on sys.path via lr_common)

t, _ = load_trace(0)
w = load_weights(ROOT / "base.npz")
rows, q, h = common.run_forward(w, t)
err = np.abs(q - t["q"][rows])
print("rows", len(rows), "max |dQ| vs recorded %.2e" % err.max(), "argmax agreement %.5f" % np.mean(q.argmax(1) == t["q"][rows].argmax(1)))
np.savez(HERE / "hidden_exact.npz", rows=rows, q=q, h=h)
print("saved")
