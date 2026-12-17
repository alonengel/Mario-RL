"""Cache exact base-network hidden activations and Q for all valid rows of call 0 (offline forward on recorded observations).
Usage: python work/analysis/stuck/s09_cache.py
Writes work/analysis/stuck/cache_000.npz with rows (trace row ids), H (float32, 512), Q (float32, 12)."""
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, valid_rows, obs_for, qh  # noqa: E402

t = time.time()
res, tr = load_call(0)
rows = valid_rows(tr)
w = base()
Q, H = qh(w, obs_for(tr, rows))
np.savez_compressed(HERE / "cache_000.npz", rows=rows, H=H.astype(np.float32), Q=Q.astype(np.float32))
d = np.abs(Q - tr["q"][rows]).max()
agree = (Q.argmax(1) == tr["q"][rows].argmax(1)).mean()
print(f"rows {len(rows)}; max |Q - trace q| {d:.2e}; argmax agreement {agree:.4f}; {time.time()-t:.1f}s")
