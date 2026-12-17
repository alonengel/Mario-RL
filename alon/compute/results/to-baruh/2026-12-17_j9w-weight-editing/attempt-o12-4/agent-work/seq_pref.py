import sys
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
A = [2, 4, 5, 7, 9]; N = [0, 1, 3, 6, 8, 10, 11]
for spec in sys.argv[1:]:
    e, s0, s1 = map(int, spec.split(":"))
    print(f"--- ep {e}")
    for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
        qa = q[i]
        print(f"  s{st[i]:4d} x{xb[i]:5d} {names[act[i]]:6s}{'*' if rnd[i] else ' '} maxQ {qa.max():6.1f} "
              f"prefA {qa[A].max()-qa[N].max():6.2f}  RAB-RB {qa[4]-qa[3]:6.2f}  RA-R {qa[2]-qa[1]:6.2f}  RB-R {qa[3]-qa[1]:6.2f}")
