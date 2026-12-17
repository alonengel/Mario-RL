"""The random-action schedule is fixed per episode (rng seeded by (SEED, episode); one rng.random() per decision plus one
rng.integers() when the decision is random), so it does not depend on the network. For the long-stuck episodes, list the
random NON-A actions (A releases) after the step where Mario first reached the pipe-3 base (or the pipe-4 base for ep 24),
i.e. the earliest release opportunities if an edit keeps Mario pressed against the pipe with R+A.
Also prints, for all episodes, the empirical rate of random non-A actions.
Usage: python work/analysis/stuck/s24_schedule.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
res, tr = load_call(0)
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
print(f"random decisions: {rnd.mean():.4f} of all; random non-A: {(rnd & ~HOLDS_A[act]).mean():.4f} (expected 0.05*7/12 = {0.05*7/12:.4f})")
for e, x0 in [(3, 719), (4, 719), (15, 719), (28, 719), (24, 895)]:
    m = np.flatnonzero(ep == e)
    arr = m[np.flatnonzero(xb[m] >= x0)[0]] if e != 24 else m[np.flatnonzero((xb[m] >= x0) & (st[m] > 280))[0]]
    s0 = st[arr]
    after = m[(st[m] > s0) & rnd[m] & ~HOLDS_A[act[m]]]
    rA = m[(st[m] > s0) & rnd[m] & HOLDS_A[act[m]]]
    print(f"ep {e:2d}: reached base at step {s0} (x {xb[arr]}); random non-A (release) steps after that: "
          + " ".join(f"{st[i]}:{SHORT[act[i]]}" for i in after[:8]) + f" ... (total {len(after)} by step 2000)")
    if len(after):
        print(f"        wait until first release: {st[after[0]] - s0} decisions; random A-actions in between (could also start/cut jumps): "
              + " ".join(f"{st[i]}:{SHORT[act[i]]}" for i in rA if st[i] < st[after[0]]))
