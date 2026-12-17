import sys
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
names = ["NOOP","R","R+A","R+B","RAB","A","L","L+A","L+B","LAB","D","U"]
stuck = [322, 349, 432, 379, 367, 137, 463, 244]
normal = [92, 310, 267, 102, 313, 471]
alw = [148, 446]
e, s0, s1 = map(int, sys.argv[1].split(":"))
print("step    x  act    maxQ | stuck units " + " ".join(f"{u:4d}" for u in stuck) + " | normal " + " ".join(f"{u:4d}" for u in normal) + " | " + " ".join(f"{u:4d}" for u in alw))
for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
    print(f"{st[i]:4d} {xb[i]:4d} {names[act[i]]:5s}{'*' if rnd[i] else ' '} {q[i].max():6.1f} |             " + " ".join(f"{H[i,u]:4.0f}" for u in stuck)
          + " |        " + " ".join(f"{H[i,u]:4.0f}" for u in normal) + " | " + " ".join(f"{H[i,u]:4.0f}" for u in alw))
