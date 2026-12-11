"""Mario's vertical position for both camera groups: scan columns 36-50 for the small sprite.
Returns (bottom_row, left_col) of the lowest compact non-sky blob above the ground line that has sky on both
sides within +-4 columns, else (-1,-1)."""
import numpy as np

def mario_pos(pic):
    p = pic.astype(np.int16)
    ns = (np.abs(p - 137) >= 8) & (p < 180)
    best = (-1, -1)
    for c0 in range(36, 47):
        band = ns[20:72, c0:c0 + 5]
        cnt = band.sum(1)
        rows = np.flatnonzero(cnt >= 2) + 20
        if rows.size < 3:
            continue
        # isolated: columns c0-2..c0-1 and c0+5..c0+6 mostly sky on those rows
        side = ns[rows][:, [max(c0 - 2, 0), c0 - 1, c0 + 5, min(c0 + 6, 83)]].sum()
        if side > rows.size:      # too much stuff beside: hill/pipe/bush
            continue
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        run = max(runs, key=len)
        if len(run) >= 4 and run[-1] > best[0]:
            best = (int(run[-1]), c0)
    return best

if __name__ == "__main__":
    import sys
    call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t = np.load(f"<packet>/log/calls/{call}/trace.npz")
    m = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    print(" ".join(f"{t['x_before'][i]}:{t['action'][i]}:{mario_pos(t['picture'][i])}" for i in m))
