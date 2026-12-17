"""Label every recorded decision near pipe 3 (calls 000-002) with a motion class, using the tracker.

Classes (x = Mario's x before the decision; h tracker height; s surface height; dh = h - h_prev):
  RISEk  : k-th decision after a real jump start J (k=1..4), Mario still above the surface
  FALL   : airborne (h - s > 6) and dh < -3
  APEX   : airborne, |dh| <= 3
  LANDF / LANDH : first ground decision after airborne, previous action without / with A
  GNDF / GNDH   : later ground decisions, previous action without / with A
Saved to classes{CALL}.npz: cls (str), k_since_jump, jx (x of that jump start), dh, prevA, dup (episode duplicates
an episode of a later call with identical actions)."""
import numpy as np

from common import HAS_A, ME, load_call


def surface(x):
    s = np.zeros(len(x))
    s[(x > 595) & (x < 637)] = 48
    s[(x > 723) & (x < 768)] = 64
    s[(x > 899) & (x < 944)] = 64
    s[(x > 435) & (x < 480)] = 32
    return s


def label(c):
    d = load_call(c, feat=False)
    tr = np.load(ME / f"track{c:03d}.npz")
    ep, x, a = d["episode"], d["x_before"].astype(int), d["action"]
    h = tr["height"]
    s = surface(x)
    N = len(x)
    A = HAS_A[a]
    cls = np.array(["?"] * N, dtype=object)
    ksince = np.full(N, -1)
    jx = np.full(N, -1)
    dh = np.full(N, np.nan)
    prevA = np.zeros(N, bool)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        n = len(m)
        hh, ss = h[m], s[m]
        gnd = np.isfinite(hh) & (np.abs(hh - ss) <= 6)
        pA = np.r_[False, A[m][:-1]]
        press = A[m] & ~pA
        jump = np.zeros(n, bool)
        for k in range(n):
            if press[k] and np.isfinite(hh[k]) and hh[k] - ss[k] <= 12:
                nxt = [hh[j] for j in (k + 1, k + 2) if j < n and np.isfinite(hh[j])]
                if nxt and max(nxt) - hh[k] >= 8:
                    jump[k] = True
        lastj = -1
        for k in range(n):
            i = m[k]
            prevA[i] = pA[k]
            if k > 0 and np.isfinite(hh[k]) and np.isfinite(hh[k - 1]):
                dh[i] = hh[k] - hh[k - 1]
            if jump[k]:
                lastj = k
            if not np.isfinite(hh[k]):
                continue
            if gnd[k] and not jump[k]:
                lastj = -1 if (k > 0 and not gnd[k - 1]) or lastj < 0 else lastj
            if lastj >= 0 and k > lastj:
                ksince[i] = k - lastj
                jx[i] = x[m[lastj]]
            if gnd[k]:
                newl = k > 0 and np.isfinite(hh[k - 1]) and not gnd[k - 1]
                cls[i] = ("LAND" if newl else "GND") + ("H" if pA[k] else "F")
                if not jump[k]:
                    lastj = -1
            else:
                if 0 < ksince[i] <= 4 and (np.isnan(dh[i]) or dh[i] > -3):
                    cls[i] = f"RISE{ksince[i]}"
                elif np.isfinite(dh[i]) and dh[i] < -3:
                    cls[i] = "FALL"
                else:
                    cls[i] = "APEX"
    return cls, ksince, jx, dh, prevA


def main():
    acts = {}
    for c in (0, 1, 2):
        d = load_call(c, feat=False)
        acts[c] = {int(e): d["action"][d["episode"] == e].tobytes() for e in np.unique(d["episode"])}
    for c in (0, 1, 2):
        cls, ks, jx, dh, pA = label(c)
        d = load_call(c, feat=False)
        ep = d["episode"]
        dup = np.zeros(len(ep), bool)
        for e in np.unique(ep):
            rows = np.flatnonzero(ep == e)
            a1 = np.frombuffer(acts[c][int(e)], dtype=d["action"].dtype)
            best = 0
            for cc in (0, 1, 2):
                if cc <= c or int(e) not in acts[cc]:
                    continue
                a2 = np.frombuffer(acts[cc][int(e)], dtype=d["action"].dtype)
                n = min(len(a1), len(a2))
                k = 0
                while k < n and a1[k] == a2[k]:
                    k += 1
                best = max(best, k)
            dup[rows[:best]] = True  # identical action prefix in a later call: same game states
        np.savez(ME / f"classes{c:03d}.npz", cls=cls.astype(str), ksince=ks, jx=jx, dh=dh, prevA=pA, dup=dup)
        u, n = np.unique(cls[(d["x_before"] >= 641) & (d["x_before"] <= 722) & ~dup].astype(str), return_counts=True)
        print(f"call {c}: rows duplicated in a later call: {dup.sum()} of {len(dup)}")
        print("   x641-722 unique classes:", dict(zip(u.tolist(), n.tolist())))


if __name__ == "__main__":
    main()
