"""Sanity check: Q recomputed from reconstructed 4-frame stacks equals the recorded Q."""
import numpy as np
from util import load_call, valid_rows, obs_for, qh, base

res, tr = load_call(0)
rows = valid_rows(tr)
print("rows", len(tr["episode"]), "valid (full stack recorded)", len(rows))
w = base()
q, h = qh(w, obs_for(tr, rows))
dq = np.abs(q - tr["q"][rows]).max()
dh = np.abs(h - tr["hidden"][rows].astype(np.float32)).max()
print("max |dQ| =", dq, " max |dHidden| (float16 storage) =", dh)
agree = (q.argmax(1) == tr["q"][rows].argmax(1)).mean()
print("argmax agreement", agree)
