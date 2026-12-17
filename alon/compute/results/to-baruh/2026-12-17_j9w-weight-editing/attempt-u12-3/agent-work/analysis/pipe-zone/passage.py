"""Per-episode, per-pipe passage table for the pipe zone (pipes 2, 3, 4).
Segment of pipe k: from the first decision with x >= start_k until the first decision with x > block_k + 3 (cleared)
or the end of the episode. start: pipe2 540, pipe3 640, pipe4 768.
Columns: decisions in segment, decisions at the base (x within 3 of the block x), first base contact pos, deepest
retreat (min x after first contact), policy L-actions after contact, 'A-trap' decisions (standing at the base while
A was held in the previous decision too), ground jump presses (x list), outcome.
python work/analysis/pipe-zone/passage.py > work/analysis/pipe-zone/passage.txt"""
import numpy as np

from jumps import standing
from pz import HAS_A, HAS_L, HERE, load_trace

PIPES = [("P2", 594, 540), ("P3", 722, 640), ("P4", 898, 768)]


def main():
    t, res = load_trace(0)
    mp = np.load(HERE / "mario_pos.npz")
    gb = np.load(HERE / "goombas.npz")
    rows_out = []
    print("ep  pipe  in_pos  n_dec  at_base  first_base  min_x_after  L_after  A_trap  ground_presses(x:hold)          outcome")
    for e in range(30):
        info = res["episodes"][e]
        rows = np.flatnonzero(t["episode"] == e)
        x = t["x_before"][rows].astype(int)
        act = t["action"][rows]
        rnd = t["random"][rows]
        top = mp["top"][rows]
        n = len(rows)
        if info["max_x"] < 560:
            continue
        for name, xb, xs in PIPES:
            ins = np.flatnonzero(x >= xs)
            if not len(ins):
                continue
            p0 = int(ins[0])
            cl = np.flatnonzero((x > xb + 3) & (np.arange(n) >= p0))
            p1 = int(cl[0]) if len(cl) else n
            seg = np.arange(p0, p1)
            base = seg[(x[seg] >= xb - 3) & (x[seg] <= xb)]
            fb = int(base[0]) if len(base) else -1
            after = seg[seg >= fb] if fb >= 0 else np.array([], int)
            minx = int(x[after].min()) if len(after) else -1
            n_l = int(sum(HAS_L[act[q]] and not rnd[q] for q in after))
            trap = 0
            for q in base:
                if q > 0 and HAS_A[act[q]] and HAS_A[act[q - 1]] and standing(x[q], top[q]):
                    trap += 1
            gp = []
            for q in seg:
                if q > 0 and HAS_A[act[q]] and not HAS_A[act[q - 1]] and standing(x[q], top[q]):
                    h = 0
                    while q + h < n and HAS_A[act[q + h]]:
                        h += 1
                    gp.append(f"{x[q]}:{h}")
            if p1 < n:
                outcome = f"cleared@pos{p1}"
            else:
                outcome = f"{info['end']}@x{info['max_x']}" if info["end"] != "died" else f"died@x{x[-1]}"
            gps = " ".join(gp[:8]) + (" ..." if len(gp) > 8 else "")
            print(f"{e:2d}  {name}  {p0:6d}  {p1 - p0:5d}  {len(base):7d}  {fb:10d}  {minx:11d}  {n_l:7d}  {trap:6d}  {gps:32s} {outcome}")
            rows_out.append((e, name, p0, p1 - p0, len(base), fb, minx, n_l, trap, outcome))
            if p1 >= n:
                break


if __name__ == "__main__":
    main()
