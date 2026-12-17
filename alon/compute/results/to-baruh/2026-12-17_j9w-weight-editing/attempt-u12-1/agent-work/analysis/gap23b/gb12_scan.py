"""Generic unit scan for the upstream levers (step-4 pre-activations, valid rows of calls 0-5).
For a named question, builds target and protected row sets and lists, for every live unit, the share of targets above
the maximum (and the 99.9 % quantile) of the protected rows, plus the unit's maximum over ALL rows outside the
target set (a thresholded copy fires wherever pre > T). Sorted by the clean coverage.

Questions:
  a1  targets: on the ground at x 530-592 with A HELD (a_held_prev = 1) where step 4 wants A (the run-up holds that
      lead into the base route); protected: take-off rows (can_jump & step 4 presses A) at x 480-600, and K1-K3 of
      long jumps (LJA) - a release push there would delay or cut them
  a3  targets: pipe-2 apex rows (gb07 APEX) of mid take-offs (take-off x 541-560) where step 4 brakes (Left);
      protected: apex rows of early take-offs (x <= 537) where step 4 brakes
  a4  targets: airborne, descending, x 626-640, feet 50-55 (about to land on the pipe-2 corner) where step 4 holds A;
      protected: apex brakes (APEX rows where step 4 chooses Left), top hops (TH) and pipe-2-top take-offs
      (on the ground at x 596-640, feet <= 58, can_jump, step 4 presses A)
Usage: python work/analysis/gap23b/gb12_scan.py a1|a3|a4"""
import sys
import numpy as np
from gblib import load, HERE, CALLS, cache, HA, HL

q = sys.argv[1]
S = dict(np.load(HERE / "sets_gb.npz"))
P, T, PR = [], [], []
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    g4 = c["q"].argmax(1)
    x = tr["x_before"][rows]
    ft = z["mario_row_bottom"][rows]
    og = z["on_ground"][rows].astype(bool)
    cj = z["can_jump"][rows].astype(bool)
    ahp = z["a_held_prev"][rows]
    dsc = z["descending"][rows].astype(bool)
    rnd = tr["random"][rows]
    P.append(c["pre"])
    if q == "a1":
        t = og & (x >= 530) & (x <= 592) & (ahp == 1) & HA[g4] & ~rnd
        p = (cj & HA[g4] & (x >= 480) & (x <= 600)) | (S[f"c{call}_LJA"] & HA[g4] & (S[f"c{call}_k"] <= 3))
        # K for LJA is not stored; use the first 3 rising rows of each long jump instead
        lja = S[f"c{call}_LJA"]
        first3 = np.zeros(len(rows), bool)
        ep = tr["episode"][rows]
        st = tr["step"][rows]
        for k in np.flatnonzero(lja):
            # count how many LJA rows of the same flight precede k
            j, n = k - 1, 0
            while j >= 0 and lja[j] and ep[j] == ep[k] and st[j] == st[k] - (k - j):
                n += 1
                j -= 1
            if n < 3:
                first3[k] = True
        p = (cj & HA[g4] & (x >= 480) & (x <= 600)) | (first3 & HA[g4])
    elif q == "a3":
        apex = S[f"c{call}_APEX"]
        # take-off x of the flight of each apex row: walk back to the ground row
        ep = tr["episode"][rows]
        st = tr["step"][rows]
        xb = tr["x_before"]
        ogz = z["on_ground"].astype(bool)
        tox = np.full(len(rows), -1)
        for k in np.flatnonzero(apex):
            i = rows[k]
            while i - 1 >= 0 and tr["episode"][i - 1] == tr["episode"][i] and not ogz[i - 1]:
                i -= 1
            tox[k] = xb[i - 1] if i - 1 >= 0 else -1
        t = apex & HL[g4] & (tox >= 541) & (tox <= 560)
        p = apex & HL[g4] & (tox >= 480) & (tox <= 537)
    elif q == "a4":
        t = ~og & dsc & (x >= 626) & (x <= 640) & (ft >= 50) & (ft <= 55) & HA[g4]
        top_to = og & (x >= 596) & (x <= 640) & (ft >= 0) & (ft <= 58) & cj & HA[g4]
        p = (S[f"c{call}_APEX"] & HL[g4]) | (S[f"c{call}_TH"] & HA[g4]) | top_to
    elif q == "a5":
        # base-jump apex over the pipe-2 top: rows of flights that start with a ground jump at x 586-596 (feet >= 66),
        # x 600-618, feet 48-53 (where e2 / e20 release and then hop from the top with hold 1)
        ep = tr["episode"][rows]
        xb = tr["x_before"]
        ftz = z["mario_row_bottom"]
        ogz = z["on_ground"].astype(bool)
        jsz = z["jump_start"].astype(bool)
        bj = np.zeros(len(tr["episode"]), bool)
        for i in np.flatnonzero(jsz & (xb >= 586) & (xb <= 596) & (ftz >= 66)):
            j = i + 1
            while j < len(xb) and tr["episode"][j] == tr["episode"][i] and not ogz[j]:
                bj[j] = True
                j += 1
        bj = bj[rows]
        t = bj & (x >= 600) & (x <= 618) & (ft >= 48) & (ft <= 53)
        # protected: apex brakes, and airborne descending rows anywhere where step 4 releases A (an A push there
        # would create an A-held landing), and ground rows where step 4 releases A
        p = (S[f"c{call}_APEX"] & HL[g4]) | (~og & dsc & ~HA[g4]) | (og & ~HA[g4] & (ahp == 1))
    T.append(t)
    PR.append(p)
P = np.concatenate(P)
T = np.concatenate(T)
PR = np.concatenate(PR)
print(f"question {q}: targets {T.sum()}, protected {PR.sum()}, all rows {len(P)}")
live = np.flatnonzero(P.max(0) > 0)
out = []
for u in live:
    p = P[:, u]
    if T.sum() == 0 or PR.sum() == 0:
        continue
    m = p[PR].max()
    m999 = np.quantile(p[PR], 0.999)
    other = p[~T]
    out.append((u, np.median(p[T]), p[T].max(), m, m999, (p[T] > m).mean(), (p[T] > m999).mean(),
                (other > m).sum()))
out.sort(key=lambda r: (-r[5], -r[6]))
print("unit | target med max | protected max q99.9 | share targets > max, > q99.9 | non-target rows above protected max")
for r in out[:20]:
    print(f"{r[0]:4d} | {r[1]:7.2f} {r[2]:7.2f} | {r[3]:7.2f} {r[4]:7.2f} | {r[5]:.3f} {r[6]:.3f} | {r[7]}")
