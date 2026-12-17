"""Conv features (input of Linear 7, 3136 = 64 channels x 7 x 7) for every valid row of calls 0-4, float16.
Writes feat_CCC.npy (same row order as cache3_CCC.npz 'rows'). The features do not depend on the edits.
Check: max |feature - float32 feature| is printed for the zone rows stored in cache3 (float32).
Usage: python p10_featcache.py
"""
import numpy as np

from p1lib import HERE, CALLS, load_call, valid_rows, obs_for, features, load_weights, TRY3, cache

w = load_weights(TRY3)
for call in CALLS:
    res, tr = load_call(call)
    c = cache(call)
    rows = c["rows"]
    out = np.zeros((len(rows), 3136), np.float16)
    for s in range(0, len(rows), 1024):
        f = features(w, obs_for(tr, rows[s:s + 1024]))
        out[s:s + 1024] = f.astype(np.float16)
    np.save(HERE / f"feat_{call:03d}.npy", out)
    pos = {r: i for i, r in enumerate(rows)}
    idx = np.array([pos[r] for r in c["zrows"]])
    err = np.abs(out[idx].astype(np.float32) - c["feat"]).max() if len(idx) else 0.0
    print(f"call {call}: {len(rows)} rows, float16 max abs error vs float32 zone cache {err:.4f}, max feature {out.max():.1f}",
          flush=True)
