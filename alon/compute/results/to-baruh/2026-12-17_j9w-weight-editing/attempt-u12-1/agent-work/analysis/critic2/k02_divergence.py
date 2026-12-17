"""First divergence of every game between two calls (default: call 4 = try3 vs call 2 = try2).
Both calls have the same random start and the same random schedule per decision index, so a game is identical in both
calls up to the first decision whose recorded action differs; that decision has the same observation in both calls.
The change is attributed to the three step-3 edits by evaluating, on that observation (exact pre-activations of the
cache), try2 + each single edit and try3 - each single edit:
    E122: 9.weight[5,122] += 0.6;  E10: 9.weight[3,10] 2 -> 10;  E4: unit 4 = relu(pre230 - 31) -> Left -2.0
Prints per game: divergence step, x, zone, state, actions, deciding edit(s), h122/h10/h4, max x in both calls, and the
end positions; then sums of max-x changes per deciding edit.
Usage: python work/analysis/critic2/k02_divergence.py [LATER EARLIER]"""
import sys

import numpy as np

from k00_lib import load, nets, ZNAMES, SH, HA, HL, full_rows, state_str, zone_idx

later, earlier = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (4, 2)
W = nets(["try2", "try3"])
d = load(later)
res_e, tr_e, z_e = full_rows(earlier)
res_l, tr_l, z_l = full_rows(later)
pre = d["pre3"].astype(np.float64)
h = np.maximum(pre, 0)
W2 = W["try2"]["9.weight"].astype(np.float64)
W3 = W["try3"]["9.weight"].astype(np.float64)
b9 = W["try3"]["9.bias"].astype(np.float64)
assert np.array_equal(W["try2"]["9.bias"], W["try3"]["9.bias"])

# reconstruct try2 Q from try3 pre-activations, unit 4 dead in try2 (checked against the exact Q_try2)
h2 = h.copy()
h2[:, 4] = 0.0
q2 = h2 @ W2.T + b9
print(f"try2 reconstruction from pre3 (unit 4 off): max |dQ| vs exact {np.abs(q2 - d['Q_try2']).max():.2e}")
q3 = h @ W3.T + b9
print(f"try3 reconstruction: max |dQ| vs exact {np.abs(q3 - d['Q_try3']).max():.2e}")


def edit_term(name):
    t = np.zeros_like(q2)
    if name == "E122":
        t[:, 5] = 0.6 * h[:, 122]
    elif name == "E10":
        t[:, 3] = 8.0 * h[:, 10]
    elif name == "E4":
        t += h[:, [4]] * W3[:, 4][None, :]
    return t


EDITS = ["E122", "E10", "E4"]
T = {e: edit_term(e) for e in EDITS}
g2 = d["Q_try2"].argmax(1)
g3 = d["Q_try3"].argmax(1)
single_on = {e: (q2 + T[e]).argmax(1) for e in EDITS}
single_off = {e: (q3 - T[e]).argmax(1) for e in EDITS}

row_of = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(d["episode"], d["step"]))}
sums = {}
print(f"\n===== call {later} vs call {earlier}: first decision whose recorded action differs")
for ep in range(30):
    me = np.flatnonzero(tr_e["episode"] == ep)
    ml = np.flatnonzero(tr_l["episode"] == ep)
    n = min(len(me), len(ml))
    diff = np.flatnonzero(tr_e["action"][me[:n]] != tr_l["action"][ml[:n]])
    mx_e = res_e["episodes"][ep]["max_x"]
    mx_l = res_l["episodes"][ep]["max_x"]
    if not len(diff):
        print(f"ep{ep:2d}: identical over {n} decisions; max x {mx_e} -> {mx_l}")
        sums.setdefault("none", []).append(mx_l - mx_e)
        continue
    k = diff[0]
    il = ml[k]
    st = int(tr_l["step"][il])
    i = row_of.get((ep, st))
    rnd = bool(tr_l["random"][il]) or bool(tr_e["random"][me[k]])
    a_e, a_l = int(tr_e["action"][me[k]]), int(tr_l["action"][ml[k]])
    x = int(tr_l["x_before"][il])
    if i is None:
        print(f"ep{ep:2d}: s{st} x{x} (no valid observation) {SH[a_e]}->{SH[a_l]} random={rnd}; max x {mx_e} -> {mx_l}")
        continue
    who_on = [e for e in EDITS if single_on[e][i] != g2[i]]
    who_off = [e for e in EDITS if single_off[e][i] != g3[i]]
    deciding = sorted(set(who_on) | set(who_off))
    key = "+".join(deciding) if deciding else "joint"
    sums.setdefault(key, []).append(mx_l - mx_e)
    aflip = ("A->noA" if HA[a_e] and not HA[a_l] else "noA->A" if HA[a_l] and not HA[a_e] else "")
    lflip = ("L->noL" if HL[a_e] and not HL[a_l] else "noL->L" if HL[a_l] and not HL[a_e] else "")
    print(f"ep{ep:2d}: s{st:3d} x{x:5d} {ZNAMES[d['zone'][i]]:7s} {state_str(d, i):4s} feet{d['mario_row_bottom'][i]:3d} "
          f"Aprev{d['a_held_prev'][i]:2d} {SH[a_e]:>3s}->{SH[a_l]:<3s} {aflip:6s} {lflip:6s} by {key:9s} "
          f"h122 {h[i,122]:5.1f} h10 {h[i,10]:4.1f} h4 {h[i,4]:4.1f} pre230 {pre[i,230]:5.1f} | max x {mx_e} -> {mx_l} "
          f"({mx_l - mx_e:+d}); later-call decisions after divergence {res_l['episodes'][ep]['length'] - st}")
print("\nsum of max-x changes by deciding edit of the first divergence:")
for k, v in sums.items():
    print(f"  {k:10s}: {len(v):2d} games, sum {sum(v):+6d}, mean {np.mean(v):+7.1f}, list {v}")
tot = sum(sum(v) for v in sums.values())
print(f"  total {tot:+d} = 30 x {tot / 30:+.2f}")
