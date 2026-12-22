"""Design of step 3: hold A while rising only up to a height. A-rate of candidate networks on rising states,
by Mario's row, evaluated on the recorded states of the baseline (call 0) and step 2 (call 2)."""
import numpy as np

from conv import head
from phases import phases, setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A_ACTIONS = [2, 4, 5, 7, 9]
NOTBACK = [2, 4, 5]
AWAKE = 426


def build(rising, c=0.6, e=0.03, veto=None):
    w = dict(np.load("base.npz"))
    for u in rising:
        w["8.weight"][NOTBACK, u] += np.float32(c)
    w["8.weight"][A_ACTIONS, AWAKE] -= np.float32(e)
    for u, v in (veto or {}).items():
        w["8.weight"][A_ACTIONS, u] -= np.float32(v)
    return w


def byrow(w, title):
    out = []
    for call in (0, 2):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, h = head(w, f)
        isA = np.isin(q.argmax(1), A_ACTIONS)
        non = (t["hidden"] > 0.05).sum(1)
        ok = valid & L["ok"] & (non >= 20)
        rise = ok & (rk >= 0)
        s = " ".join(f"{isA[rise & (L['row'] == r)].mean():.2f}" if (rise & (L["row"] == r)).sum() > 5 else " -- " for r in range(1, 10))
        air_high = ok & (L["row"] <= 3) & (rk < 0)
        out.append(f"call {call}: rising rows 1..9: {s} | not rising, rows<=3: {isA[air_high].mean():.2f}")
    print(f"{title:44s} " + "  ||  ".join(out))


S2 = [277, 289, 254, 503, 469, 402, 318, 113, 141]
cands = {
    "step 2": build(S2),
    "no 141": build([277, 289, 254, 503, 469, 402, 318, 113]),
    "no 141, veto141 0.3": build([277, 289, 254, 503, 469, 402, 318, 113], veto={141: 0.3}),
    "no 141/469, veto141 0.3": build([277, 289, 254, 503, 402, 318, 113], veto={141: 0.3}),
    "no 141/469, veto141 0.6": build([277, 289, 254, 503, 402, 318, 113], veto={141: 0.6}),
    "no 141/469, veto141 0.6 246 0.6": build([277, 289, 254, 503, 402, 318, 113], veto={141: 0.6, 246: 0.6}),
    "no 141/469/318, veto141 0.6": build([277, 289, 254, 503, 402, 113], veto={141: 0.6}),
}
byrow(dict(np.load("base.npz")), "baseline network")
for k, w in cands.items():
    byrow(w, k)
print()
for k, w in cands.items():
    phases(w, call=0, title=k[:28])
