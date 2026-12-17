"""Which A-held landings cost the game? (recorded play of each call; calls 0-3 were played by earlier networks)
An A-held landing (a_held_prev = 1 at the touchdown, any network decision) is marked F2-FATAL when
  - the game ended with a death within 15 decisions of the landing,
  - no jump started between the landing and the death (state-table jump_start), and
  - the recorded action at the landing and at the next decision both held A (the hold went on after the landing).
Also counted: the same for A-released landings (a death within 15 decisions without a jump start, 'AR-death').
Per call and zone; call 4 listed in full. Writes out_la21_f2_fatal.txt.
Usage: python work/analysis/landing/la21_f2_fatal.py"""
import numpy as np

from lalib import HERE, CALLS, load, HA, ZNAMES, SH

E = dict(np.load(HERE / "events.npz", allow_pickle=True))
lines = []
tot = {}
for c in CALLS:
    d = load(c)
    z = d["z_all"]
    tr = d["tr"]
    ep_all = tr["episode"]
    me = np.flatnonzero(E["call"] == c)
    for j in me:
        i = E["trace_row"][j]
        if E["end"][j] != "died" or E["to_end"][j] > 15:
            continue
        rows = np.flatnonzero(ep_all == ep_all[i])
        after = rows[rows >= i]
        js = z["jump_start"][after].any()
        held2 = len(after) >= 2 and HA[tr["action"][after[0]]] and HA[tr["action"][after[1]]]
        zn = ZNAMES[E["zone"][j]] if E["zone"][j] >= 0 else "?"
        if E["ahp"][j] == 1:
            kind = "F2-FATAL" if (not js and held2) else "AH-death-other"
        else:
            kind = "AR-death" if not js else "AR-death-after-jump"
        tot[(c, zn, kind)] = tot.get((c, zn, kind), 0) + 1
        if c == 4:
            seq = " ".join(SH[tr["action"][k]] + ("*" if tr["random"][k] else "") for k in after[:8])
            lines.append(f"  c4 e{E['ep'][j]:2d} s{E['step'][j]:4d} x{E['x'][j]:5d} {zn:8s} {kind:20s} cls {E['cls'][j]:4s} "
                         f"to_end {E['to_end'][j]:2d} ep max {E['ep_max'][j]} | actions from the landing: {seq}")
out = ["F2-FATAL / other deaths within 15 decisions after a landing, per call and zone:"]
for c in CALLS:
    parts = []
    for zn in ZNAMES:
        f = tot.get((c, zn, "F2-FATAL"), 0)
        o = tot.get((c, zn, "AH-death-other"), 0)
        a = tot.get((c, zn, "AR-death"), 0)
        if f or o or a:
            parts.append(f"{zn} {f}/{o}/{a}")
    out.append(f"  call {c} (F2-FATAL / AH-other / AR-death): " + ", ".join(parts))
out.append("\ncall 4 deaths within 15 decisions after a landing:")
out += lines
txt = "\n".join(out)
print(txt)
(HERE / "out_la21_f2_fatal.txt").write_text(txt, encoding="utf-8")
