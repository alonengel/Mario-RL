"""Diagnostic probe (forward pass of the protected conv layers only; no fitting): do the conv features encode the
TEMPORAL ORDER of the 4 stacked pictures at Mario's location?  For SC-GND rows we compare the features of the real
stack [p(i-3), p(i-2), p(i-1), p(i)] with those of the time-reversed stack [p(i), p(i-1), p(i-2), p(i-3)].
A reversed LAND stack shows the same scene with Mario moving UP, so any feature with real > reversed in most LAND
rows (and real < reversed in most ascent rows) responds to the direction of Mario's vertical motion.
Writes s11_reverse_probe.txt and s11_reverse_probe.npz (paired differences)."""
import numpy as np
import torch
import torch.nn.functional as Fn
from ld_common import load, categories, positions, levels, stack_index, fname, HERE

d = load(hidden=False)
C = categories(d)
P = positions(d)
L = levels(d)
t = d["t"]
idx, valid, _ = stack_index(t)
w = d["w"]
tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}


def conv(stacks):
    out = []
    with torch.no_grad():
        for s in range(0, len(stacks), 256):
            x = torch.from_numpy(stacks[s:s + 256]).float().div_(255.0)
            x = Fn.relu(Fn.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
            x = Fn.relu(Fn.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
            x = Fn.relu(Fn.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
            out.append(x.numpy())
    return np.concatenate(out)


base = P["SC"] & L["GND"]
uk = d["uk"]
sets = {"LAND": C["LAND"], "FG": C["FG"], "UP1": C["UP1-4"] & (uk == 1), "UP2": C["UP1-4"] & (uk == 2),
        "UP3": C["UP1-4"] & (uk == 3), "UP4": C["UP1-4"] & (uk == 4), "G3+": C["G3+"]}
lines = []


def out(s=""):
    lines.append(s)
    print(s)


Ffull = d["F"]
store = {}
sd_all = Ffull[np.flatnonzero(P["SC"])].astype(np.float32).std(0) + 1e-3
for k, m in sets.items():
    ii = np.flatnonzero(m & base)
    rf = d["R"][ii]
    stacks = t["picture"][idx[rf]]                 # (n, 4, 84, 84) real order
    real = conv(stacks)
    rev = conv(stacks[:, ::-1].copy())
    chk = np.abs(real - Ffull[ii].astype(np.float32)).max()
    diff = real - rev
    store[k] = diff
    cons = (diff > 0).mean(0) + 0.5 * (diff == 0).mean(0)
    eff = diff.mean(0) / sd_all
    out(f"\n{k}: n={len(ii)} (max |recomputed - cached| = {chk:.3f})")
    o = np.argsort(-eff)[:10]
    out("  real > reversed (largest mean diff / SC SD): " + " ".join(f"{fname(j)}:{eff[j]:+.2f}({cons[j]:.2f})" for j in o))
    o = np.argsort(eff)[:10]
    out("  real < reversed: " + " ".join(f"{fname(j)}:{eff[j]:+.2f}({cons[j]:.2f})" for j in o))
    out(f"  overall: mean |diff|/SD over all features {np.abs(eff).mean():.3f}; features with |mean diff| > 0.5 SD: "
        f"{(np.abs(eff) > 0.5).sum()}; > 1 SD: {(np.abs(eff) > 1).sum()}")
# direction-coding features: positive in LAND & FG, negative in UP1-4
eL = store["LAND"].mean(0) / sd_all
eF = store["FG"].mean(0) / sd_all
eU = np.mean([store[k].mean(0) for k in ["UP1", "UP2", "UP3", "UP4"]], 0) / sd_all
score = np.minimum(eL, -eU)
o = np.argsort(-score)[:15]
out("\nfeatures with real>reversed in LAND and real<reversed in UP1-4 (min of the two effects): " +
    " ".join(f"{fname(j)}:{score[j]:.2f}[L{eL[j]:+.2f} F{eF[j]:+.2f} U{eU[j]:+.2f}]" for j in o))
score2 = np.minimum(-eL, eU)
o = np.argsort(-score2)[:10]
out("features with real<reversed in LAND and real>reversed in UP1-4: " +
    " ".join(f"{fname(j)}:{score2[j]:.2f}[L{eL[j]:+.2f} F{eF[j]:+.2f} U{eU[j]:+.2f}]" for j in o))
np.savez(HERE / "s11_reverse_probe.npz", **store, sd=sd_all)
(HERE / "s11_reverse_probe.txt").write_text("\n".join(lines), encoding="utf-8")
