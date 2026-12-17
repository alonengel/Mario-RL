"""How did the pipe-3/pipe-4 base stalls of call 001 end? For every fresh standing press within 3 px of 722/898: the
release decision before it (action, random or policy) and the hold length of the press."""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace

t, _ = load_trace(1)
P = np.load(HERE / "lab_001.npz")
ep, x, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]
for i in range(1, len(ep) - 1):
    if ep[i] != ep[i - 1] or min(abs(x[i] - 722), abs(x[i] - 898)) > 3 or P["phase"][i] != 0:
        continue
    if not HAS_A[act[i]] or HAS_A[act[i - 1]]:
        continue
    h = 0
    while i + h < len(ep) and ep[i + h] == ep[i] and HAS_A[act[i + h]]:
        h += 1
    print(f"ep {ep[i]:2d} x {x[i]}: release {SHORT[act[i - 1]]}{'*' if rnd[i - 1] else ' (policy)'} -> press "
          f"{SHORT[act[i]]}{'*' if rnd[i] else ''}, hold {h}")
