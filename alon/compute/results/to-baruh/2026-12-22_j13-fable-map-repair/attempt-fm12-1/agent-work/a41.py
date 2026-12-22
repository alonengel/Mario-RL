import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
call, e = sys.argv[1], int(sys.argv[2])
t, r = load(call); L = labels(t)
idx = np.flatnonzero(t["episode"]==e)
x = t["x_before"][idx]; a = t["action"][idx]; q = t["q"][idx]; H = t["hidden"][idx]
im = int(np.argmax(x)); s = max(0, im-int(sys.argv[3]) if len(sys.argv)>3 else im-30)
out=[]; prev=None; cnt=0
for k in range(s, len(idx)):
    mp = mario_pos(t["picture"][idx[k]])
    key = (int(x[k]), ACT[a[k]] + ("*" if t["random"][idx[k]] else ""), (int(mp[0]), int(mp[1])) if mp else None)
    if key==prev: cnt+=1
    else:
        if prev is not None: out.append(f"{prev[0]}:{prev[1]}@{prev[2]}x{cnt}")
        prev=key; cnt=1
out.append(f"{prev[0]}:{prev[1]}@{prev[2]}x{cnt}")
print(f"ep {e}: n={len(idx)}, max x at local step {im}")
print(" ".join(out[:int(sys.argv[4]) if len(sys.argv)>4 else 150]))
# most common frozen state: picture + q
from collections import Counter
c = Counter(t["picture"][i].tobytes() for i in idx if L["same4"][i])
if c:
    key, n = c.most_common(1)[0]
    i = next(i for i in idx if t["picture"][i].tobytes()==key and L["same4"][i])
    print(f"most common frozen state ({n} decisions):"); print(show(t["picture"][i]))
    qq = t["q"][i]; print(" ".join(f"{ACT[k]}:{qq[k]-qq.max():+.2f}" for k in range(12)))
    print("active units:", [(int(h), round(float(t['hidden'][i,h]),1)) for h in np.flatnonzero(t['hidden'][i]>0.01)])
