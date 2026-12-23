# Step 8 — press A at the Goomba pair in the medium blink phases too; later A on top of the second stairs

Step 7 scored 1768, 4 games at the flag (step 6: 1677, 1 game). Its trace:
- All 4 games that crossed the second pit also got over the last Goomba pair (presses at x 2729-2747, as designed)
  and up the final stairs to the flag (537-1581 decisions).
- Second stairs: 4 of 8 died in the pit. All four had come up quickly (one jump from the ground onto the third
  step) with a camera lag of 128-140, so standing against the last step they were at s 2262-2274, inside my "A" zone
  (from 2270): they pressed A while standing, jumped with A held, landed on the far end of the top with A still held
  and walked off. The games that passed stood at the last step without A and got up by a short random hop.
- Goomba pair met at x~1785: 9 of 17 games died there, as in every step so far.

The blink phase can be measured: the coin icon in the status bar goes through the same 12-decision colour cycle as
the ?-blocks (pixel row 9, col 29 of the picture: 163 six times, 120 twice, 67 twice, 120 twice). Labelling every
recorded decision with its phase 0-11 shows, for the stretch s 1627-1676 (x 1752-1800):
  share of decisions with A, by phase: 0 0 0 0 .03 0 | 0 .18 | .86 .97 | .83 0
  distance of the phase's mean code from the light-phase mean: .3-1.0 | 1.9 2.7 | 5.2 5.8 | 3.9 2.2
So the four ?-blocks on screen move the code by ~2 already in the medium phases, far more than the difference to the
look-alike places that forced "no A" (those have no ?-blocks or other ones). A was pressed in 3 of 12 phases only
because my cells cover a radius of 3.2 around the look-alikes.

Changes:
1. 11 new cells for that stretch: the mean code of each 12-px piece (1627-1639, 1639-1651, 1651-1663) in each of the
   medium phases 6, 7, 10, 11 (where at least 3 recorded decisions exist), action A, vote 5x, radius 1.1 or
   0.85 x the distance to the nearest recorded decision of the proven part s<1400 (that distance is 1.08-2.7).
   Held-out test (templates from the other games): 88-100% of the stretch's medium/dark decisions are within 1.0 of
   such a template, none of the light-phase ones. Replay on all recorded decisions: A in the stretch by phase becomes
   0 0 0 0 0 0 | .98 1.0 | .93 .95 | 1.0 .96; in the start region (s 60-140) and after pipe 4 (s 830-940) not one
   decision changes. The window with A is now 6 of 12 phases; a Mario needs one such decision among the 3-4 he has
   between x 1752 and 1791, so about 70% should pass instead of 47%.
2. Second stairs: "no A" now up to s=2282 (was 2270), A from 2282. Replay on step 7's 8 passages: "no A" at every
   standing position; first A on the top at x 2423-2439 (edge at 2446).
3. To make room (all 256 units of layer 2 are now used): the final stairs get one cell per 24 px instead of 16
   (replay of a finishing game: A in 95% of its decisions there, as before).
Replay over the proven part: 140 of 39183 recorded decisions change, all at the foot of pipe 3 (s 588-600, 135) or
at s 936 (5). forward() check as before.

Expected: 3-4 more games past x=1800 and 2-3 more across the second pit; with step 7's rates behind those points
that is roughly 3 more games at the flag. Mean maybe 1850-1950.
