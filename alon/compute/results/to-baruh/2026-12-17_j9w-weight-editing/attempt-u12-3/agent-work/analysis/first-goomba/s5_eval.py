"""Offline effect of hand-specified edits (no game play). Usage: python s5_eval.py EDITNAME
Edits are defined in EDITS below (each is a function of a copy of the base weights).
Outputs: argmax-change fractions per regime on all 13053 reconstructible rows, changed rows with Qmax>50,
and counterfactual walks through the first-Goomba region for all 30 episodes.

Counterfactual walk (exact up to the first real take-off): random actions recur at the same decisions (the env
RNG draws do not depend on the policy); while Mario is airborne-descending or standing with A already held,
an A action and its no-A twin are physically identical, so recorded frames stay valid until the edited policy
(a) chooses buttons other than the recorded ones apart from A ('diverge'), or (b) creates an A edge while
standing ('JUMP'). Ground labels for the deaths are hand-labelled from montages/pixel dumps (GROUND_FROM)."""
import sys
from fg import *  # noqa

TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
ABUT = [2, 4, 5, 7, 9]


def strip_a(k):
    return TWIN.get(k, k)


def edit_139(w, d=0.35):
    w["9.weight"][ABUT, 139] -= d
    return w


def edit_122(w, d=0.18):
    w["9.weight"][4, 122] -= d  # R+A+B only
    return w


def edit_both(w):
    return edit_122(edit_139(w))


EDITS = {"e139": edit_139, "e122": edit_122, "both": edit_both}

t, res, w0 = load_all()
rows, feat = cached_features(0)
F = feat.astype(np.float32)


def forward_lin(w):
    z = F @ w["7.weight"].T + w["7.bias"]
    h = np.maximum(z, 0)
    return h, h @ w["9.weight"].T + w["9.bias"]


h0, q0 = forward_lin(w0)
assert np.abs(q0 - t["q"][rows]).max() < 0.05, np.abs(q0 - t["q"][rows]).max()
name = sys.argv[1]
w1 = {k: v.copy() for k, v in w0.items()}
w1 = EDITS[name](w1)
h1, q1 = forward_lin(w1)
a0, a1 = q0.argmax(1), q1.argmax(1)
qmax = q0.max(1)
rnd = t["random"][rows]
ep, x = t["episode"][rows], t["x_before"][rows]
chg = a0 != a1
print(f"edit {name}: changed argmax on {chg.sum()} of {len(rows)} rows ({chg.mean():.4f})")
for lab, s in [("LOW Qmax<=5", qmax <= 5), ("MID 5<Qmax<=50", (qmax > 5) & (qmax <= 50)), ("HIGH Qmax>50", qmax > 50)]:
    print(f"  {lab:15s} n={s.sum():5d}  changed {chg[s].sum():4d} ({chg[s].mean():.4f})   policy rows only: "
          f"{(chg & s & ~rnd).sum()} / {(s & ~rnd).sum()}")
    if s.any():
        trans = {}
        for i in np.flatnonzero(chg & s):
            k = f"{SHORT[a0[i]]}->{SHORT[a1[i]]}"
            trans[k] = trans.get(k, 0) + 1
        print("     transitions:", dict(sorted(trans.items(), key=lambda kv: -kv[1])[:10]))
print("  changed rows with Qmax>50 (ep pos x old->new  old-margin):")
pos_in_ep = {}
for e in range(30):
    r = ep_rows(t, e)
    for p, i in enumerate(r):
        pos_in_ep[i] = p
lst = []
for j in np.flatnonzero(chg & (qmax > 50)):
    i = rows[j]
    srt = np.sort(q0[j])
    lst.append(f"e{ep[j]}p{pos_in_ep[i]}x{x[j]}:{SHORT[a0[j]]}->{SHORT[a1[j]]}({srt[-1] - q0[j, a1[j]]:.2f})")
for k in range(0, len(lst), 6):
    print("    " + "  ".join(lst[k:k + 6]))

# ---------------- counterfactual walks
rowpos = {r: j for j, r in enumerate(rows)}
GROUND_FROM = {0: 21, 7: 25, 8: 21, 11: 25, 16: 24, 27: 17, 29: 22}
dist = np.load(HERE / "s4_dist.npy")
A_t, R_t = t["action"], t["random"]


def walk(e):
    r = ep_rows(t, e)
    xs = t["x_before"][r]
    # start 3 decisions before x reaches 230, end at x>345 or episode end
    p0 = max(3, int(np.argmax(xs >= 230)) - 3)
    prevA = HAS_A[A_t[r[p0 - 1]]]
    survivor = e not in DEATHS
    for p in range(p0, len(r)):
        i = r[p]
        if xs[p] > 345:
            return "no change through x345" if not survivor else "unchanged"
        rec = A_t[i]
        new = rec if R_t[i] else int(q1[rowpos[i]].argmax())
        rec_edge = HAS_A[rec] and not HAS_A[A_t[r[p - 1]]]
        if survivor:
            if new != rec:
                kind = "PRESS-EARLY" if HAS_A[new] and not HAS_A[rec] else ("RELEASE" if not HAS_A[new] and HAS_A[rec] else "OTHER")
                return f"CHANGED at p{p} x{xs[p]} {SHORT[rec]}->{SHORT[new]} ({kind}; recorded edge here: {rec_edge})"
            continue
        ground = p >= GROUND_FROM[e]
        if strip_a(new) != strip_a(rec):
            return f"diverge at p{p} x{xs[p]}: recorded {SHORT[rec]} vs edited {SHORT[new]} (d{dist[i]:.1f})"
        if HAS_A[new] and not prevA and ground:
            return f"JUMP at p{p} x{xs[p]} d{dist[i]:.1f} with {SHORT[new]}{' (random)' if R_t[i] else ''}"
        prevA = HAS_A[new]
    return "no jump before death"


print("\ncounterfactual walks:")
for e in range(30):
    print(f"  ep {e:2d} {'DEATH' if e in DEATHS else 'surv '}: {walk(e)}")
