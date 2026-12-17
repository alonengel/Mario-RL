"""List call-001 landings (LAND rows) per episode with x, regime and A state, to pick validation montages."""
import numpy as np
from ld_common import load, NAMES, HAS_A

d = load(features=False, hidden=False, call=1)
print("call 001 rebuilt rows:", len(d["R"]), " LAND:", int(d["land"].sum()), " FG:", int(d["fg"].sum()))
for e in range(30):
    ii = np.flatnonzero(d["land"] & (d["ep"] == e))
    print(f"e{e:2d}: " + " ".join(f"p{d['pos'][i]}:x{d['x'][i]}:{'A' if HAS_A[d['act'][i]] else '-'}" for i in ii))
