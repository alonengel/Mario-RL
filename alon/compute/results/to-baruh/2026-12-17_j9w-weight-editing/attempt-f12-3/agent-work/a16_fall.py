"""Do conv features tell 'Mario moving down' from 'Mario moving up' / 'standing'?
Labels come from tracking Mario in a stretch without scrolling (call 1, episode 2, hops at pipe 3).
Statistics only."""
import sys
import numpy as np
from lib import load_call, load_w, episodes, feats, ACT
from track import mario_rows

np.set_printoptions(precision=2, suppress=True, linewidth=250)
call, ep, start, count, c0, c1 = 1, 2, 100, 480, 36, 47
if len(sys.argv) > 6:
    call, ep, start, count, c0, c1 = (int(v) for v in sys.argv[1:7])
tr, res = load_call(call)
w = load_w()
sl = dict(episodes(tr))[ep]
pic = tr["picture"][sl]
seg = pic[start:start + count]
mr = mario_rows(seg, c0, c1)
top = mr[:, 0].astype(float)
# stacks for rows start+3 .. start+count-1
st = np.stack([seg[i - 3:i + 1] for i in range(3, count)])
F = feats(w, st).reshape(-1, 64, 7, 7)
t = top[3:]
tp = top[2:-1]  # previous frame
ground = (t >= 68) & (tp >= 68)
falling = (t > tp + 1) & (tp > 0) & (tp < 68)
rising = (t < tp - 1) & (t > 0)
apex = ~ground & ~falling & ~rising
print("labels: ground", ground.sum(), "rising", rising.sum(), "falling", falling.sum(), "other", apex.sum())
print("ground-level top row values:", np.unique(t[ground], return_counts=True))


def report(A, B, name, k=14):
    """features with the largest separation between sets A and B."""
    ma, mb = F[A].mean(0), F[B].mean(0)
    sa, sb = F[A].std(0), F[B].std(0)
    d = (ma - mb) / (0.5 * (sa + sb) + 0.05)
    order = np.argsort(-d.ravel())[:k]
    print(f"\n{name}: (channel,row,col) d', mean A, mean B, min A, max B")
    for o in order:
        c, r, kk = np.unravel_index(o, d.shape)
        print(f"  ({c:2d},{r},{kk}) d'={d[c, r, kk]:6.2f} A {ma[c, r, kk]:6.2f} B {mb[c, r, kk]:6.2f} minA {F[A][:, c, r, kk].min():6.2f} maxB {F[B][:, c, r, kk].max():6.2f}")


report(falling, rising | ground, "falling vs (rising or ground)")
report(falling, rising, "falling vs rising")
report(rising, falling | ground, "rising vs (falling or ground)")
report(ground, falling | rising | apex, "ground vs air")
# per-channel spatial sums (a unit can add a channel over all cells with one weight)
S = F.sum(axis=(2, 3))
for nameA, A, B in (("falling", falling, rising | ground), ("rising", rising, falling | ground), ("ground", ground, rising | falling | apex)):
    d = (S[A].mean(0) - S[B].mean(0)) / (0.5 * (S[A].std(0) + S[B].std(0)) + 0.05)
    o = np.argsort(-np.abs(d))[:8]
    print(f"\nchannel sums over the whole map, {nameA} vs rest:", [(int(c), round(float(d[c]), 2), round(float(S[A][:, c].mean()), 2), round(float(S[B][:, c].mean()), 2)) for c in o])
