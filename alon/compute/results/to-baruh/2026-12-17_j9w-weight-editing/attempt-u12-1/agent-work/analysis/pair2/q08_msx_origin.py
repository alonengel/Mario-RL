"""Where does Mario's screen x (camera lag) get set? For every game of calls 4-5 that reached x 1424, list the decisions
where the state table's mario_screen_x rose by >= 3 px while x grew (the screen did not follow Mario), with x, the
blocked flag, dx, the recorded action and feet row; and the final msx at x 1424-1440. Uses the full trace (all rows).
SMB1 scrolls only when Mario is right of screen x 80 and then by his own movement (minus 1 px/frame while he is left of
112), so msx can only ratchet upward when the screen fails to scroll (e.g. the side-collision timer after bumping a
pipe or block from the side), and it never returns while Mario runs right.
Output: out_q08_msx_origin.txt"""
import numpy as np

from q00_lib import HERE, ROOT, load_call, SH

lines = []
for call in (4, 5):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    ep_all = tr["episode"]
    for ep in range(30):
        if res["episodes"][ep]["max_x"] < 1424:
            continue
        idx = np.flatnonzero(ep_all == ep)
        msx = z["mario_screen_x"][idx].astype(int)
        x = tr["x_before"][idx].astype(int)
        cam = z["camera_x"][idx].astype(int)
        ev = []
        for j in range(1, len(idx)):
            dm = msx[j] - msx[j - 1]
            if dm >= 3 and x[j] > x[j - 1]:
                i = idx[j - 1]
                ev.append(f"x{x[j - 1]}->{x[j]} msx {msx[j - 1]}->{msx[j]} cam+{cam[j] - cam[j - 1]} "
                          f"{SH[tr['action'][i]]}{'*' if tr['random'][i] else ''} ft{z['mario_row_bottom'][i]}"
                          f"{' blk' if z['blocked'][idx[j]] else ''}")
        m = (x >= 1424) & (x <= 1440)
        fin = int(np.median(msx[m])) if m.any() else None
        lines.append(f"c{call} e{ep:2d} max {res['episodes'][ep]['max_x']:4d}: msx at 1424-1440 = {fin}; first-row msx "
                     f"{msx[0]} at x {x[0]}; rises: " + " | ".join(ev))
(HERE / "out_q08_msx_origin.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
