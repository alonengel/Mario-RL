"""Cache for calls 0 and 1 (valid rows only = all 4 pictures recorded):
  rows, Q and hidden of the step-1 network (work/try1.npz), Linear-7 pre-activations (512) of try1.
Exactness check against the recorded q (call 1 was played with try1; call 0 with base -> compare with base there).
Writes work/analysis/g1/cache_CALL.npz.
Usage: python work/analysis/g1/g01_cache.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, valid_rows, obs_for, qh, features, load_weights, base, ROOT  # noqa: E402

w1 = load_weights(ROOT / "work" / "try1.npz")
w0 = base()
for call in (0, 1):
    res, tr = load_call(call)
    rows = valid_rows(tr)
    obs = obs_for(tr, rows)
    F = features(w1, obs)
    pre = F.astype(np.float64) @ w1["7.weight"].T.astype(np.float64) + w1["7.bias"].astype(np.float64)
    Q1, H1 = qh(w1, obs)
    Q0, H0 = qh(w0, obs)
    rec = tr["q"][rows].astype(np.float64)
    ref = Q1 if call == 1 else Q0
    print(f"call {call}: valid rows {len(rows)} of {len(tr['episode'])}; max |Q - recorded| {np.abs(ref - rec).max():.2e};"
          f" argmax agreement {(ref.argmax(1) == rec.argmax(1)).mean():.4f}")
    print(f"   pre->relu check vs try1 hidden: {np.abs(np.maximum(pre, 0) - H1).max():.2e}")
    print(f"   try1 vs base greedy differ on {(Q1.argmax(1) != Q0.argmax(1)).sum()} rows")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, Q1=Q1.astype(np.float32), H1=H1.astype(np.float32),
                        pre=pre.astype(np.float32), Q0=Q0.astype(np.float32))
    np.save(HERE / f"feat_{call:03d}.npy", F.astype(np.float16))
