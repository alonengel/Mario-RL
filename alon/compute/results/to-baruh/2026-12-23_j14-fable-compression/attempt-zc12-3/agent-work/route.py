import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from net import *

def load_frames(calls):
    S, C, X, EP = [], [], [], []
    for call in calls:
        t = load(call)
        S.append(np.load(f"work/S{call}.npy")); C.append(t["hidden"][:, :32].astype(np.float64))
        X.append(t["x_before"]); EP.append(t["episode"] + 1000 * call)
    return np.concatenate(S), np.concatenate(C), np.concatenate(X), np.concatenate(EP)

def segments(zones, s_end):
    """zones: list of (start, end) camera intervals where A is pressed. Returns all segments [(a, b, label)] up to s_end."""
    out, pos = [], 0.0
    for a, b in zones:
        if a > pos: out.append((pos, a, "n"))
        out.append((a, b, "A")); pos = b
    if pos < s_end: out.append((pos, s_end, "n"))
    return out

def make_landmarks(zones, s_end, S, C, EP, spacing=12.0, R2=9.0, gains=None, min_frames=1):
    """One landmark per ~spacing px of camera travel inside each segment; its code is the mean recorded code of
    the pictures whose camera position falls in that piece (each episode weighted equally)."""
    lms = []
    for a, b, lab in segments(zones, s_end):
        n = max(1, int(round((b - a) / spacing)))
        edges = np.linspace(a, b, n + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (S >= lo) & (S < hi)
            if m.sum() < min_frames:
                continue
            # mean over episodes of the per-episode mean, so that one stuck episode does not dominate
            g = np.mean([C[m & (EP == e)].mean(0) for e in np.unique(EP[m])], axis=0)
            gain = (hi - lo) / spacing
            if gains and (a, b) in gains: gain *= gains[(a, b)]
            lms.append(dict(g=g, R2=R2, act=4 if lab == "A" else 3, gain=gain, lo=lo, hi=hi, lab=lab, n=int(m.sum())))
    return lms

def check(w, zones, s_end, S, C, label="", verbose=True):
    q, h2 = mlp(w, C)
    act = q.argmax(1)
    want = np.full(len(S), 3)
    for a, b in zones: want[(S >= a) & (S < b)] = 4
    known = S < s_end
    nob = (h2[:, :255] > 0).sum(1) == 0
    if verbose:
        print(f"{label} frames {len(S)}  known {known.sum()}  agree {(act[known] == want[known]).mean():.3f}  no-landmark-active {nob[known].sum()}")
        for a, b, lab in segments(zones, s_end):
            m = (S >= a) & (S < b)
            if m.sum() == 0: continue
            wa = 4 if lab == "A" else 3
            bad = m & (act != wa)
            where = np.round(np.sort(S[bad])[:12], 0).tolist()
            print(f"   [{a:6.0f},{b:6.0f}) {lab}: frames {m.sum():4d} wrong {bad.sum():3d}  at S={where}")
    return act, want, q, h2

def set_radii(lms, factor=1.5, rmin=1.3, rmax=3.0, spacing=12.0):
    """Radius of each landmark = factor x the local distance (in code space) between neighbouring landmarks,
    kept between rmin (noise floor) and rmax.  The vote of every landmark is scaled to peak at 1."""
    G = np.stack([l["g"] for l in lms])
    d = np.linalg.norm(G[1:] - G[:-1], axis=1)
    for k, l in enumerate(lms):
        near = [d[j] for j in (k - 1, k) if 0 <= j < len(d)]
        R = float(np.clip(factor * np.mean(near), rmin, rmax))
        l["R2"] = R * R
        l["gain"] = ((l["hi"] - l["lo"]) / spacing) / l["R2"] * l.get("boost", 1.0)
    return lms

def make_landmarks2(zones, s_end, S, C, EP, spacing=12.0, fine=(), min_frames=1):
    """Like make_landmarks, but inside the intervals listed in `fine` [(lo, hi, spacing)] the pieces are shorter
    (sharper interval edges). The vote of a piece is proportional to its length."""
    cuts = set()
    for a, b, lab in segments(zones, s_end):
        cuts.add(a); cuts.add(b)
    for lo, hi, sp in fine:
        cuts.add(lo); cuts.add(hi)
    cuts = sorted(c for c in cuts if 0 <= c <= s_end)
    def lab_of(x):
        for a, b in zones:
            if a <= x < b: return "A"
        return "n"
    def sp_of(x):
        for lo, hi, sp in fine:
            if lo <= x < hi: return sp
        return spacing
    lms = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b); sp = sp_of(mid); lab = lab_of(mid)
        n = max(1, int(round((b - a) / sp)))
        edges = np.linspace(a, b, n + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (S >= lo) & (S < hi)
            if m.sum() < min_frames: continue
            g = np.mean([C[m & (EP == e)].mean(0) for e in np.unique(EP[m])], axis=0)
            lms.append(dict(g=g, R2=9.0, act=4 if lab == "A" else 3, gain=(hi - lo) / spacing, lo=lo, hi=hi, lab=lab, n=int(m.sum())))
    return lms
