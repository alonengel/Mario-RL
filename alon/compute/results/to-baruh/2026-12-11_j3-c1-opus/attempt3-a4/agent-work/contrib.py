"""Per-hidden-unit contributions to dQ = Q1-Q0 on chosen decision sets of a trace."""
import numpy as np, json
W = dict(np.load("<packet>/base.npz"))
d = W["9.weight"][1] - W["9.weight"][0]
db = W["9.bias"][1] - W["9.bias"][0]

def load(call):
    t = dict(np.load(f"<packet>/log/calls/{call}/trace.npz"))
    t["h"] = t["hidden"].astype(np.float32)
    t["dq"] = t["q"][:, 1] - t["q"][:, 0]
    ep = t["episode"]
    prev = np.full(len(ep), -1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    prev[1:] = np.where(same[1:], t["action"][:-1], -1)
    t["prev"] = prev
    return t

def top(t, sel, k=12, label=""):
    c = t["h"][sel] * d
    mc = c.mean(0)
    order = np.argsort(mc)
    print(f"== {label}: n={sel.sum() if sel.dtype==bool else len(sel)} mean dQ={t['dq'][sel].mean():+.2f} (bias part {db:+.2f})")
    print("   most +:", [(int(i), round(float(mc[i]), 2), round(float(t['h'][sel][:, i].mean()), 2)) for i in order[::-1][:k]])
    print("   most -:", [(int(i), round(float(mc[i]), 2), round(float(t['h'][sel][:, i].mean()), 2)) for i in order[:k]])
    return mc

if __name__ == "__main__":
    t = load("000")
    x, a, r, p = t["x_before"], t["action"], t["random"], t["prev"]
    early = (x >= 1020) & (x <= 1040) & (a == 1) & (p == 0) & ~r
    good = (x >= 1041) & (x <= 1066) & (a == 1) & (p == 0) & ~r
    walk = (x >= 1000) & (x <= 1045) & (a == 0) & (p == 0) & ~r
    rel = (x >= 1075) & (x <= 1085) & (a == 0) & (p == 1) & ~r
    top(t, early, label="early jump onset at pit1 x1020-1040")
    top(t, good, label="later jump onset at pit1 x1041-1066")
    top(t, walk, label="walking (0 after 0) x1000-1045")
    top(t, rel, label="mid-air release x1075-1085")
    print("onset x early:", sorted(x[early].tolist()), " good:", sorted(x[good].tolist()))
