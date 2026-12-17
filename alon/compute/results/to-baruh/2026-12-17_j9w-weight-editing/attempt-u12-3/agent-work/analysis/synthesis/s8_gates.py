"""Candidate 'gate' units: mean activation per state for every alive unit (LOW states vs MID/HIGH approach and rising)."""
import numpy as np
import evalx as E

alive = np.load(E.D["t"]["episode"].__class__ and str(E.__file__).replace("evalx.py", "") + "../../alive_units.npy") if False else None
alive = np.flatnonzero(E.H.max(0) > 0)
# rising-from-base rows: MID, at base (|d|<=6) or within 10 px after, phase U
rising_base = E.mid & (np.abs(E.dnext) <= 10) & (E.ph == 1)
# press+1 rows in the approach (MID/HIGH, 6<d<=80, previous action had A, phase G/U)
appr = (E.mid | E.high) & (E.dnext > 6) & (E.dnext <= 80)
S = {
    "edge611": E.CATS["LOW edge x600-640"], "edge812": E.CATS["LOW edge x800-830"],
    "baseSet": E.CATS["LOW base settled(G k>=3)"], "baseG0-2": E.CATS["LOW base first G (k0-2)"],
    "baseAir": E.CATS["LOW base airborne"], "retrMv": E.CATS["LOW retreat-move"],
    "MIDrise": rising_base, "MIDappr": E.mid & (E.dnext > 6) & (E.dnext <= 80),
    "HIGHappr": E.high & (E.dnext > 6) & (E.dnext <= 80), "HIGHother": E.high & ~((E.dnext > 6) & (E.dnext <= 80)),
}
M = {k: E.H[s].mean(0) for k, s in S.items()}
print("n per state:", {k: int(s.sum()) for k, s in S.items()})
print("unit " + " ".join(f"{k:>9s}" for k in S) + "   lowmin/(MIDappr+HIGHappr)")
score = []
for u in alive:
    lowmin = min(M[k][u] for k in ("edge611", "edge812", "baseSet", "baseG0-2", "baseAir"))
    leak = M["MIDappr"][u] + M["HIGHappr"][u] + M["MIDrise"][u]
    score.append((lowmin / (leak + 1.0), u))
for sc, u in sorted(score, reverse=True)[:16]:
    print(f"{u:4d} " + " ".join(f"{M[k][u]:9.2f}" for k in S) + f"   {sc:.2f}")
