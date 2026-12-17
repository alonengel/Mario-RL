"""Hidden units along base arrivals from the air (calls 000 + 001; W7 unchanged, so hidden is the same function of the
input in both calls). Event = first GROUND picture with x within 3 px of a pipe block (594, 722, 898) whose previous
picture is airborne (UP/DOWN/APEX). Rows rel -5..+6 around the landing (rel 0 = landing picture), only while the episode
continues and Mario stays within 25 px of the block. Prints the mean activation per rel for units that matter, plus the
fraction of events with the unit > 1. Also a contrast: rising rows of fresh base jumps (UP within 30 px of the block,
first 6 decisions after a fresh press made at the base)."""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace, exact_hidden

BLOCKS = np.array([594, 722, 898])
REL = range(-5, 7)
events = []   # (call, row index in trace, rows list by rel)
data = {}
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    P = np.load(HERE / f"lab_{call:03d}.npz")
    j_of = np.full(len(t["episode"]), -1)
    j_of[rows] = np.arange(len(rows))
    data[call] = (t, h, q, P, j_of)
    ep, x, ph = t["episode"], t["x_before"], P["phase"]
    for i in range(1, len(ep)):
        if ep[i] != ep[i - 1] or ph[i] != 0 or ph[i - 1] not in (1, 2, 3):
            continue
        d = np.abs(BLOCKS - x[i]).min()
        if d > 3:
            continue
        blk = BLOCKS[np.abs(BLOCKS - x[i]).argmin()]
        rr = {}
        for r in REL:
            k = i + r
            if 0 <= k < len(ep) and ep[k] == ep[i] and j_of[k] >= 0 and abs(x[k] - blk) <= 25 and (r <= 0 or ph[k] == 0 or r <= 1):
                rr[r] = k
            elif r > 0:
                break
        events.append((call, i, blk, rr))
print("arrival events:", len(events), " by block:", {int(b): sum(1 for e in events if e[2] == b) for b in BLOCKS})
units = set()
M = {}
for r in REL:
    hs = []
    for call, i, blk, rr in events:
        if r in rr:
            t, h, q, P, j_of = data[call]
            hs.append(h[j_of[rr[r]]])
    M[r] = np.array(hs)
    units |= set(np.flatnonzero(M[r].mean(0) > 1.0).tolist())
units = sorted(units, key=lambda u: -max(M[r][:, u].mean() for r in REL if len(M[r])))
print("rel:            " + " ".join(f"{r:>5d}" for r in REL))
print("n:              " + " ".join(f"{len(M[r]):>5d}" for r in REL))
for u in units:
    print(f"u{u:<4d} mean      " + " ".join(f"{M[r][:, u].mean():5.1f}" for r in REL)
          + "   frac>1 " + " ".join(f"{(M[r][:, u] > 1).mean():.1f}" for r in REL))
# rising rows of fresh base jumps
rise = []
for call in (0, 1):
    t, h, q, P, j_of = data[call]
    ep, x, act, ph = t["episode"], t["x_before"], t["action"], P["phase"]
    for i in range(1, len(ep) - 7):
        if ep[i] != ep[i - 1] or not HAS_A[act[i]] or HAS_A[act[i - 1]] or ph[i] != 0:
            continue
        if np.abs(BLOCKS - x[i]).min() > 6:
            continue
        for k in range(i + 1, i + 7):
            if ep[k] == ep[i] and ph[k] == 1 and j_of[k] >= 0:
                rise.append(h[j_of[k]])
rise = np.array(rise)
settled = M[max(r for r in REL if len(M[r]) > 20)]
print(f"\nrising rows of fresh base jumps: n={len(rise)}")
for u in units:
    print(f"u{u:<4d} rise mean {rise[:, u].mean():5.1f} frac>1 {(rise[:, u] > 1).mean():.2f}")
np.savez(HERE / "arrivals.npz", events=np.array([(c, i, b) for c, i, b, _ in events]))
