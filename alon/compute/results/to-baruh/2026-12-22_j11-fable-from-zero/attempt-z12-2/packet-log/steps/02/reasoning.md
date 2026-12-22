# Step 2 - short hops on stairs, no forced release, late-edge press

Built by `work/build2.py` (defaults). Checked with `work/check2.py` on hand-made maps (0 failures) and with
`work/replay.py` on the maps recorded in step 1: the step-1 network reproduces its recorded actions exactly, this
one differs in 201 of 9653 decisions, all of the three intended kinds listed below. Nothing was fitted.

## What step 1 showed (score 2253.6, 6 of 30 at the flag)
* 13 games died in the pit behind the second staircase (x about 2470). Mario stood on the third step, pressed
  against the fourth, and my rule "hold A while rising" made a full jump. Having lost his speed against the
  wall, he went over the 2-cell top and came down in the pit. The 6 games that finished either took that jump at
  full speed, or had it cut short by a random action and then jumped from the top.
* 5 games died right after the 3-cell pit: the running jump lands just in front of two Goombas. In two of them a
  random action replaced my press and the next decision was my own "release A once" rule, which was not needed.
* Measured from the trace (statistics only): a full walking jump from flat ground is 84 px in 12 decisions, a
  one-decision hop 42 px in 6, a running jump 143 px in 12. The bottom row of the map is empty only in the real
  pit columns, also in the last map columns, so pits can be read up to column 15.

## Changes
1. **Stair hop.** New conv-1 detector STAIR (centred one cell below Mario): Mario in the air exactly one row above
   the floor he left, the cell ahead empty and the cell below-ahead solid, i.e. the obstacle is a single step.
   It switches off both "keep A held" units, so a step is taken with a one-decision hop (peak about 30 px, enough
   for 16 px) and Mario lands on the next step instead of flying over the top. Pipes of 2 to 4 cells do not match
   (the cell ahead is solid while he rises), so they still get the full jump.
2. **No forced release.** A may start a jump whenever Mario stands and was in the same row one decision ago.
   The rule "release once two decisions after landing" is removed: in step 1 it cost more than it saved.
3. **Late-edge press.** New detector LATE: nothing under Mario's cell, solid below-left, same row as one decision
   ago, and (Linear 6) the bottom row of his own column empty. His centre has just passed a pit edge but he may
   still stand on it, so A is pressed. This gives one more chance when a landing or a random action used up the
   normal one.
4. **Pit distances from the measured jump lengths.** Rising and a pit starting 4, 5 or 6 columns ahead: release
   (a full jump of 5.25 columns would come down in it, a hop of 2.6 stops before it). Pit within 3 columns or
   under Mario: hold. Pits are now read in all 16 columns.

Unchanged: walk right, jump for a wall / enemy 1-2 cells ahead / end of a platform, B only 1-2 columns before a pit.

## Expectation
The staircase pit should stop being the main death (13 of the 19 games that reached it). If most of those games now
finish, the mean should be around 2500-2700 and about half the games should reach the flag. The Goomba pair after
the 3-cell pit stays the next problem.
