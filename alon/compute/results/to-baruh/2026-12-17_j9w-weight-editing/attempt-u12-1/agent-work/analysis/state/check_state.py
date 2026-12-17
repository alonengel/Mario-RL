"""Physics consistency checks of a state table (validation of on_ground / can_jump without looking at pictures).
Usage: python check_state.py CALL"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z = dict(np.load(HERE / f"state_{call:03d}.npz"))
n = len(z["episode"])
ep, st = z["episode"], z["step"]
nxt = np.full(n, -1)
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
nxt[:-1][same] = np.arange(1, n)[same]
hn = nxt >= 0
dy_next = np.where(hn, z["dy"][np.maximum(nxt, 0)], np.nan)
f = z["found"]
print(f"rows {n}  found {f.mean():.4f}  on_ground {z['on_ground'].mean():.3f}  airborne {z['airborne'].mean():.3f} "
      f"ascending {z['ascending'].mean():.3f} descending {z['descending'].mean():.3f} can_jump {z['can_jump'].mean():.3f}")


def rep(name, m, cond, cond_name):
    m = m & hn & ~np.isnan(dy_next)
    k = int(m.sum())
    if k == 0:
        print(f"{name}: none")
        return
    print(f"{name}: n {k:5d}  {cond_name}: {cond[m].mean():.3f}")


rep("jump_start (can_jump & holds A)", z["jump_start"], dy_next < 0, "next dy < 0 (Mario rises)")
rep("jump_start (can_jump & holds A)", z["jump_start"], dy_next <= -2, "next dy <= -2 (clear rise)")
rep("on_ground & holds A & A held before", z["on_ground"] & z["holds_A"] & (z["a_held_prev"] == 1), dy_next >= 0,
    "next dy >= 0 (no new jump)")
rep("on_ground & holds A & A held before", z["on_ground"] & z["holds_A"] & (z["a_held_prev"] == 1), dy_next >= -1,
    "next dy >= -1 (no new jump, 1-row jitter allowed)")
rep("on_ground & no A", z["on_ground"] & ~z["holds_A"], dy_next >= 0, "next dy >= 0")
rep("on_ground & no A", z["on_ground"] & ~z["holds_A"], dy_next >= -1, "next dy >= -1 (jitter allowed)")
rep("not on_ground & found & A pressed anew", z["found"] & ~z["on_ground"] & z["holds_A"] & (z["a_held_prev"] == 0),
    dy_next >= -1, "next dy >= -1 or continuing (no new jump from air)")
rep("airborne & holds A & A not held before (not ground)", z["airborne"] & z["holds_A"] & (z["a_held_prev"] == 0)
    & ~z["ascending"], dy_next >= 0, "next dy >= 0 (no jump from air)")
# rises without a recognised jump start: next dy < -1 while previous decision was not ascending
rise = hn & (dy_next < -1) & ~z["ascending"]
print(f"new rises (next dy < -1, not ascending now): {int(rise.sum())}; of these jump_start: {z['jump_start'][rise].mean():.3f}, "
      f"on_ground: {z['on_ground'][rise].mean():.3f}, holds_A: {z['holds_A'][rise].mean():.3f}, a_held_prev==0: {(z['a_held_prev'][rise]==0).mean():.3f}")
bad = np.flatnonzero(rise & ~z["jump_start"])
print("  rises without jump_start (first 25):")
for i in bad[:25]:
    print(f"    row {i} ep {ep[i]} st {st[i]} x {z['x_before'][i]} rows {z['mario_row_top'][i]}-{z['mario_row_bottom'][i]} "
          f"dy {z['dy'][i]} next dy {dy_next[i]} on_ground {z['on_ground'][i]} solid {z['solid_below'][i]} stand {z['at_stand_row'][i]} "
          f"act {z['action'][i]} prevA {z['a_held_prev'][i]}")
bad2 = np.flatnonzero(z["jump_start"] & hn & (dy_next >= 0))
print("  jump_start but no rise (first 25):")
for i in bad2[:25]:
    print(f"    row {i} ep {ep[i]} st {st[i]} x {z['x_before'][i]} rows {z['mario_row_top'][i]}-{z['mario_row_bottom'][i]} "
          f"dy {z['dy'][i]} next dy {dy_next[i]} act {z['action'][i]} prevA {z['a_held_prev'][i]} sx {z['mario_screen_x'][i]}")
