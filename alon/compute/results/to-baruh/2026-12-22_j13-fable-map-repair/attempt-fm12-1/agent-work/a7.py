import sys; sys.path.insert(0,"work")
from lib import *
t, r = load("000")
for e in (17,19):
    idx = np.flatnonzero(t["episode"]==e)
    x = t["x_before"][idx]; a = t["action"][idx]
    # find the first time max x reached
    im = int(np.argmax(x))
    print(f"ep {e}: n={len(idx)} argmax x at local step {im} x={x[im]}")
    # compress the action sequence from im-40 on as run-lengths
    s = max(0, im-60); out=[]; prev=None; cnt=0
    for k in range(s, len(idx)):
        key = (int(x[k]), ACT[a[k]] + ("*" if t["random"][idx[k]] else ""), mario_pos(t["picture"][idx[k]]))
        key = (key[0], key[1], (int(key[2][0]), int(key[2][1])) if key[2] else None)
        if key==prev: cnt+=1
        else:
            if prev is not None: out.append(f"{prev[0]}:{prev[1]}@{prev[2]}x{cnt}")
            prev=key; cnt=1
    out.append(f"{prev[0]}:{prev[1]}@{prev[2]}x{cnt}")
    print(" ".join(out[:400]))
    print()
