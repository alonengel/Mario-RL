"""Which frozen conv features tell that Mario is falling (moving down in the air)? Statistics only.
Labels come from the pictures (work/lab.py): U rising, D falling, G on the ground."""
import sys

import numpy as np

sys.path.insert(0, "work")
from lab import labels  # noqa: E402

t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz")
F, valid = z["feat"].astype(np.float32), z["valid"]
top, state = labels(t)
np.savez("work/lab_000.npz", top=top, state=state)
print({s: int(((state == s) & valid).sum()) for s in "GUDA?"})
D, U, G = valid & (state == "D"), valid & (state == "U"), valid & (state == "G")
Fc = F.reshape(len(F), 64, 7, 7)
# per channel: strongest response anywhere in the columns around Mario (cols 2..5), any row
A = Fc[:, :, :, 2:6].max(axis=(2, 3))
print("channel: mean of (max over rows, cols 2-5)  falling / rising / ground | share of decisions with value > 0.2: falling rising ground other")
oth = valid & ~D & ~U & ~G
sc = A[D].mean(0) - np.maximum(A[U].mean(0), A[G].mean(0))
for k in np.argsort(-sc)[:15]:
    print(f"ch {k:2d}: {A[D, k].mean():5.2f} {A[U, k].mean():5.2f} {A[G, k].mean():5.2f} | "
          f"{(A[D, k] > 0.2).mean():.2f} {(A[U, k] > 0.2).mean():.2f} {(A[G, k] > 0.2).mean():.2f} {(A[oth, k] > 0.2).mean():.2f}")
print("same for rising:")
sc = A[U].mean(0) - np.maximum(A[D].mean(0), A[G].mean(0))
for k in np.argsort(-sc)[:15]:
    print(f"ch {k:2d}: {A[D, k].mean():5.2f} {A[U, k].mean():5.2f} {A[G, k].mean():5.2f} | "
          f"{(A[D, k] > 0.2).mean():.2f} {(A[U, k] > 0.2).mean():.2f} {(A[G, k] > 0.2).mean():.2f} {(A[oth, k] > 0.2).mean():.2f}")
