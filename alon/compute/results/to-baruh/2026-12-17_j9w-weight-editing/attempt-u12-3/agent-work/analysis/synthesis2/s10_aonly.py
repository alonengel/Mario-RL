"""Statistics only: where does try1 choose action 5 ('A', no direction) and what is the runner-up? Split by call,
regime, phase and A state; plus the gap to the best non-A action and to R+A+B."""
import numpy as np
from syn2 import HERE, HAS_A, SHORT, load

out = []
for call in (1, 0):
    d = load(call)
    q = d["q_ref"]
    a = d["a_ref"]
    s5 = a == 5
    out.append(f"\ncall {call:03d}: try1 picks 'A' in {int(s5.sum())} of {len(a)} rows")
    for reg in ("HIGH", "MID", "LOW"):
        for ph, pn in ((0, "G"), (1, "U"), (2, "D")):
            for held in (True, False):
                m = s5 & (d["reg"] == reg) & (d["ph"] == ph) & (d["prevA"] == held)
                if m.sum() == 0:
                    continue
                qq = q[m].copy()
                qq[:, 5] = -1e9
                ru = qq.argmax(1)
                gapN = q[m, 5] - np.where(~HAS_A[None, :], q[m], -1e9).max(1)
                gapR = q[m, 5] - q[m, 4]
                cnt = np.bincount(ru, minlength=12)
                top = ", ".join(f"{SHORT[k]} {cnt[k]}" for k in np.argsort(-cnt)[:3] if cnt[k])
                zc = {}
                for z in d["zone"][m]:
                    zc[z] = zc.get(z, 0) + 1
                ztop = ", ".join(f"{k} {v}" for k, v in sorted(zc.items(), key=lambda kv: -kv[1])[:4])
                out.append(f"  {reg:4s} {pn} A{'held' if held else 'free'}: n {int(m.sum()):4d} | runner-up {top} | "
                           f"gap to best non-A med {np.median(gapN):.2f} (p25 {np.percentile(gapN, 25):.2f}) | "
                           f"gap to RAB med {np.median(gapR):.2f} | zones {ztop}")
txt = "\n".join(out)
print(txt)
(HERE / "s10_aonly.txt").write_text(txt, encoding="utf-8")
