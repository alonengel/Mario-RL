import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
T=Trace(int(sys.argv[1]))
eps=[int(e) for e in sys.argv[2:]]
for ep in eps:
    rows=np.flatnonzero((T.ep==ep)&(T.x>=590))
    rows=rows[:60] if T.result['episodes'][ep]['max_x']>800 else rows
    s=' '.join(f'{T.x[i]}:{T.a[i]}'+('*' if T.rnd[i] else '') for i in rows[-34:])
    print('ep',ep,'max',T.result['episodes'][ep]['max_x'],T.result['episodes'][ep]['end'],'|',s)
