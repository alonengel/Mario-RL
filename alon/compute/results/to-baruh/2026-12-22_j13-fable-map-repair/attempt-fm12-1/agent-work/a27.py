import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
w0 = dict(np.load("base.npz"))
def analyse(call):
    t, r = load(call); L = labels(t); S, valid = stacks(t)
    F = feats(w0, S)
    H = t["hidden"]; bs = H[:,edits.BB].sum(1)
    n = len(S)
    def mp(p):
        rc = np.argwhere(p==3); return tuple(rc[-1]) if len(rc) else None
    cells = [[mp(S[i,k]) for k in range(4)] for i in range(n)]
    moved = np.array([len(set(c))>1 for c in cells])            # Mario's cell not identical in the 4 frames
    age = np.zeros(n, int)                                       # how many of the older frames differ from the newest cell
    for i in range(n): age[i] = sum(cells[i][k] != cells[i][3] for k in range(3))
    bgsame = np.array([all(((S[i,k]==3)|(S[i,3]==3)|(S[i,k]==S[i,3])).all() for k in range(3)) for i in range(n)])  # nothing but Mario changed
    silent = bs < 5
    ms = F.sum(axis=(2,3))
    print(f"== call {call}: n={n} silent={silent.sum()}")
    for k in (48, 21, 35, 11):
        a = ms[:,k]
        def q(m): 
            return f"n={m.sum():5d} " + (" ".join(f"{x:5.2f}" for x in np.quantile(a[m],[0,.05,.25,.5,.75,.95,1])) if m.sum() else "")
        print(f" ch{k}: silent & Mario static (4 same cells) & background static: {q(silent&valid&~moved&bgsame)}")
        print(f"        silent & Mario static & background changed (enemy moved): {q(silent&valid&~moved&~bgsame)}")
        for ag in (1,2,3):
            print(f"        silent & Mario moved, {ag} older frame(s) differ:           {q(silent&valid&moved&(age==ag))}")
        print(f"        normal(bs>150) & Mario static cells:                      {q((bs>150)&valid&~moved)}")
        print(f"        normal(bs>150) & Mario moved:                             {q((bs>150)&valid&moved)}")
    return t, L, S, valid, F, moved, age, bgsame, silent
if __name__ == "__main__":
    analyse("000"); analyse("001")
