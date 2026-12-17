"""What would a PERFECT landing detector buy? Oracle pushes on R+B at exactly the landing rows (or exactly the last
falling decision PRE), evaluated with try3's Q on the recorded observations of calls 0-4.

For a push P on Q[R+B] at a row: the row releases A if try3 held A there and P > Q3[greedy] - Q3[R+B] (= RB_need).
Oracle LAND(P): push at every ground-level touchdown row.
  F2 released  = F2w events (A held before, try3 holds A at the landing, wants A at the next decision) with RB_need < P
                 -> the next decision becomes a take-off (on the recorded next observation, try3 wants A there)
  LFT delayed  = LFT events (A released before, try3 presses at the landing) with RB_need < P
Oracle PRE(P): push at every last falling decision before a ground-level touchdown.
  F2 released early = PRE rows where try3 holds A and RB_need(PRE) < P, followed by an F2w/F2n landing
                 -> the landing becomes a can_jump frame and try3's own press there (a_pref3 at the landing > 0)
                    starts the jump one decision earlier than the LAND oracle
  LFT cost     = none (A is already released at PRE for every LFT; the push only changes direction/B in the air)
Tables by zone, call 4 listed separately. Writes out_la10_oracle.txt.
Usage: python work/analysis/landing/la10_oracle.py"""
import numpy as np

from lalib import HERE, CALLS, ZNAMES, HA

E = dict(np.load(HERE / "events.npz", allow_pickle=True))
Q = {c: np.load(HERE / f"cache_{c:03d}.npz")["Q3"].astype(np.float64) for c in CALLS}
n = len(E["call"])
ground = (E["ft"] >= 69) & (E["ft"] <= 74)
cls = E["cls"]
rb_need_i = E["rb_need"]
rb_need_p = np.full(n, np.nan)
holdA_p = np.zeros(n, bool)
for j in range(n):
    kp = E["k_p"][j]
    if kp >= 0:
        q = Q[E["call"][j]][kp]
        rb_need_p[j] = q.max() - q[3]
        holdA_p[j] = HA[q.argmax()]
lines = ["ground-level events by class and zone (calls 0-4):"]
F2 = ground & (cls == "F2w")
LFT = ground & (cls == "LFT")
lines.append(f"  F2w {F2.sum()}  LFT {LFT.sum()}")
Ps = [0.5, 1, 2, 3, 4, 5, 6, 8, 11]
lines.append("\nORACLE LAND(P): F2w released / LFT delayed, per zone (all calls; call 4 in brackets)")
lines.append("zone      n F2w/LFT   " + " ".join(f"P={p:<9}" for p in Ps))
for zi, zn in enumerate(ZNAMES):
    zm = E["zone"] == zi
    if not ((F2 | LFT) & zm).any():
        continue
    parts = []
    for p in Ps:
        a = (F2 & zm & (rb_need_i < p)).sum()
        b = (LFT & zm & (rb_need_i < p)).sum()
        a4 = (F2 & zm & (rb_need_i < p) & (E["call"] == 4)).sum()
        b4 = (LFT & zm & (rb_need_i < p) & (E["call"] == 4)).sum()
        parts.append(f"{a:3d}/{b:<3d}({a4}/{b4})")
    lines.append(f"{zn:8s} {(F2 & zm).sum():3d}/{(LFT & zm).sum():<3d}  " + " ".join(f"{s:11s}" for s in parts))
lines.append("\nORACLE PRE(P): F2 landings (F2w or F2n) whose last falling decision holds A and would be released (no LFT cost)")
F2any = ground & np.isin(cls, ["F2w", "F2n"])
lines.append("zone      n F2   " + " ".join(f"P={p:<6}" for p in Ps))
for zi, zn in enumerate(ZNAMES):
    zm = E["zone"] == zi
    if not (F2any & zm).any():
        continue
    parts = []
    for p in Ps:
        a = (F2any & zm & holdA_p & (rb_need_p < p)).sum()
        a4 = (F2any & zm & holdA_p & (rb_need_p < p) & (E["call"] == 4)).sum()
        parts.append(f"{a:3d}({a4})")
    lines.append(f"{zn:8s} {(F2any & zm).sum():4d}   " + " ".join(f"{s:8s}" for s in parts))
lines.append("\ncall-4 F2w landings and LFTs at ground level, with RB_need at the landing and at PRE:")
for j in np.flatnonzero((E["call"] == 4) & (F2 | LFT)):
    lines.append(f"  ep{E['ep'][j]:2d} s{E['step'][j]:4d} x{E['x'][j]:5d} {ZNAMES[E['zone'][j]]:8s} {cls[j]:4s} "
                 f"RB_need LAND {rb_need_i[j]:6.2f}  a_pref LAND {E['ap3_i'][j]:6.2f} next {E['ap3_n'][j]:6.2f} | PRE holdsA "
                 f"{int(holdA_p[j])} RB_need PRE {rb_need_p[j]:6.2f} | end {E['end'][j]} after {E['to_end'][j]}")
txt = "\n".join(lines)
print(txt)
(HERE / "out_la10_oracle.txt").write_text(txt, encoding="utf-8")
