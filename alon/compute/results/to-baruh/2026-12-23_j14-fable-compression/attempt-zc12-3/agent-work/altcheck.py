import sys, numpy as np, importlib
sys.path.insert(0, "work")
from route import *
mk = importlib.import_module(sys.argv[1])
S, C, X, EP = load_frames(mk.CALLS)
w, lms = mk.design(S, C, EP)
q, h2 = mlp(w, C); act = q.argmax(1)
# 1) start run: episodes with a spurious A before the first jump interval
m = (S >= 58) & (S < 138)
eps = np.unique(EP[m]); bad = [e for e in eps if (act[m & (EP == e)] == 4).any()]
print(f"start run (camera 58..138): {len(bad)} of {len(eps)} recorded games would get at least one A there; frames with A: {(act[m]==4).sum()} of {m.sum()}")
# 2) after pipe 4 (camera 892..914): must be 'no A'
m = (S >= 893) & (S < 914)
eps = np.unique(EP[m]); bad = [e for e in eps if (act[m & (EP == e)] == 4).any()]
print(f"before pit 1 (camera 893..914): games with an A: {len(bad)} of {len(eps)}")
# 3) the question-block zone: frames on the ground region
for a, b in ((1617, 1630), (1630, 1650), (1650, 1700)):
    m = (S >= a) & (S < b)
    print(f"camera {a}..{b}: A in {(act[m]==4).sum()} of {m.sum()} frames")
# 4) generic: per interval agreement
check(w, mk.ZONES, mk.S_END, S, C, "all:", verbose=False)
want = np.full(len(S), 3)
for a, b in mk.ZONES: want[(S >= a) & (S < b)] = 4
print("overall agreement %.3f" % (act == want).mean())
