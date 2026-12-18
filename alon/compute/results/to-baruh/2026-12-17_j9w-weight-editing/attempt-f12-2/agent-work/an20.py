import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
T=Trace(int(sys.argv[1]))
n=int(sys.argv[2])
for ep in [int(e) for e in sys.argv[3:]]:
    rows=np.flatnonzero(T.ep==ep)[-n:]
    print(f"ep {ep} max {T.result['episodes'][ep]['max_x']}")
    print("   x  :", " ".join(f"{T.x[i]:5d}" for i in rows))
    print("   act:", " ".join(f"{T.a[i]:4d}{'*' if T.rnd[i] else ' '}" for i in rows))
    print("   V  :", " ".join(f"{T.q[i].max():5.0f}" for i in rows))
    print("   4-3:", " ".join(f"{T.q[i,4]-T.q[i,3]:5.1f}" for i in rows))
    print("   2-3:", " ".join(f"{T.q[i,2]-T.q[i,3]:5.1f}" for i in rows))
    print("   h432:", " ".join(f"{T.h[i,432]:5.1f}" for i in rows))
    print("   h322:", " ".join(f"{T.h[i,322]:5.1f}" for i in rows))
    print("   h429:", " ".join(f"{T.h[i,429]:5.1f}" for i in rows))
