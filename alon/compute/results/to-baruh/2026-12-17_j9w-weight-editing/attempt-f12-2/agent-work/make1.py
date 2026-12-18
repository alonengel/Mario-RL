import sys; sys.path.insert(0,'work')
from edits import *
w = circuit_wall2(load(), spares=(177, 374), theta=6.0, c=4.0, X=10.0, delta=3.0, src=349)
save(w, "work/try1.npz")
b = load()
for k in w:
    d = (w[k] != b[k]).sum()
    if d: print(k, "changed entries:", int(d))
