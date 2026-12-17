"""Check that rebuilt 4-picture inputs + forward() reproduce the recorded Q values. python check_recon.py CALL"""
import sys

import numpy as np

from common import ROOT, load_trace, load_weights, run_forward, stack_index

call = int(sys.argv[1])
t, _ = load_trace(call)
w = load_weights(ROOT / "log" / "calls" / f"{call:03d}" / "weights.npz")
idx, valid, pos = stack_index(t)
print("rows", len(valid), "reconstructible", int(valid.sum()))
rows, q, h = run_forward(w, t)
err = np.abs(q - t["q"][rows])
print("max |dQ| %.5f, mean %.6f" % (err.max(), err.mean()))
print("argmax agreement: %.5f" % np.mean(q.argmax(1) == t["q"][rows].argmax(1)))
herr = np.abs(h - t["hidden"][rows].astype(np.float32))
print("max |dHidden| %.4f (hidden stored as float16)" % herr.max())
