"""Stuck-mode units that carry distance-to-pipe information: activation vs x in stuck states (Q<10)."""
import numpy as np

from common import load

d = load()
ep, x, q, H, rmax = d["ep"], d["x"], d["q"], d["H"], d["rmax"]
mq = q.max(1)
units = [335, 244, 463, 137, 367, 349, 322, 379, 432, 129, 93]
print("pipe 4 stuck states (rmax<905, Q<10): mean activation per x bin")
print("  x bin       n | " + " ".join(f"{u:6d}" for u in units))
for b in range(800, 905, 10):
    m = (rmax < 905) & (rmax >= 860) & (mq < 10) & (x >= b) & (x < b + 10)
    if m.sum():
        print(f"  {b:4d}-{b+10:4d} {m.sum():5d} | " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
print("pipe 3 stuck states (rmax<=724, Q<10): mean activation per x bin")
for b in range(600, 730, 10):
    m = (rmax <= 724) & (mq < 10) & (x >= b) & (x < b + 10)
    if m.sum():
        print(f"  {b:4d}-{b+10:4d} {m.sum():5d} | " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
print("between pipe 1 and 2 stuck states (x 470-600, Q<10):")
for b in range(470, 600, 20):
    m = (mq < 10) & (x >= b) & (x < b + 20)
    if m.sum():
        print(f"  {b:4d}-{b+20:4d} {m.sum():5d} | " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
