import sys; sys.path.insert(0,"work")
from lib import *
call = sys.argv[1]; eps = [int(e) for e in sys.argv[2].split(",")]; n = int(sys.argv[3]) if len(sys.argv)>3 else 10
t, r = load(call)
for e in eps:
    idx = np.flatnonzero(t["episode"]==e)[-n:]
    print(f"=== episode {e} {r['episodes'][e]}")
    for a in range(0, len(idx), 6):
        ii = idx[a:a+6]
        print("  ".join(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d}  " for i in ii))
        print("  ".join((f"a={ACT[t['action'][i]]}"+("*" if t['random'][i] else "")).ljust(16) for i in ii))
        print(show_seq([t["picture"][i] for i in ii]))
        print()
