# Step 2: near a blocking tall pipe, push right instead of retreating or hopping in place

## Starting point
Step 1 (call 001, score 979.67) removed the retreat-to-the-edge loops by giving R+A+B a bonus through unit 367
("pressed against a tall pipe below its lip"). But in call 001 the net still made 196 left-moves within 60 px of a
pipe face, mostly while approaching pipe 4 (x 860-899) or just after landing at a pipe base. In those states Q is
5-30, unit 367 is still weak, and the near-tied choices are L+A+B, L+A, A, noop, up. These retreats walked Mario into
the Goombas behind him (eps 15, 20, 21) and wasted time. Pipe-base stalls totalled 1415 decisions in 25 games,
13 stalls lasted >= 30 decisions, and 5 games died at a pipe face.

## Analysis that led here (offline, statistics only)
- Two independent attempts to hand-build a "descending" or "just landed" unit from the frozen conv features failed
  (best AUC ~0.75-0.8: Mario is a faint 5x5 sprite and scenery dominates). So the A-held trap cannot be fixed with a
  release-while-falling unit, and no constant R+B / R+A+B shift separates the arrival at a pipe base from the settled
  stall (Q[R+A+B]-Q[R+B] is 6.9 vs 7.4 in those two states).
- Unit 349 fires whenever a tall pipe at screen centre blocks Mario (13-22 in blocked states; active in only 4.5% of
  normal running decisions, mean 3.7 there).
- Adding the SAME amount to R+B and R+A+B leaves their mutual order unchanged: the net's own choice between releasing
  A (R+B) and pressing/holding it (R+A+B) is unchanged. Only actions outside this pair lose: L+A+B, L+A, L, L+B,
  A, noop, up, down. In call-001 blocked states the needed bonus is median 0.3, p75 0.4-0.55, p90 0.6-1.0 per unit of
  h349.

## The change (2 more entries of 9.weight, on top of step 1)
- `9.weight[3, 349]` (R+B) -0.434 -> +0.166 (+0.60)
- `9.weight[4, 349]` (R+A+B) -1.306 -> -0.706 (+0.60)
Step 1's entries are unchanged (`9.weight[4,367]` +0.90 and `9.weight[4,122]` -0.18 vs base).

## Evidence (trial call 002, scored before this step, identical network)
- Score 979.67 -> 1049.33; median 898.5 -> 1006; best 1527 -> 2025.
- Most games diverge early (pipe-1/pipe-2 approach), so per-game outcomes are largely re-rolls (10 better, 16 worse,
  4 same, with large swings), and the score gain is within noise. The mechanism metrics move as intended:
  left-moves within 60 px of a pipe face 196 -> 69, decisions stalled at pipe faces 1415 -> 1028, stalls >= 30
  decisions 13 -> 10, deaths at a pipe face 5 -> 3. No new failure cluster appeared.

## Expected effect on unseen games
Small but positive: less time lost at pipes 2-4, fewer retreats into Goombas. Side effect: a few pipe-2 take-offs that
used the in-place "A" become R+B for one decision, so the jump starts a little later, or later still as a standing
jump at the face.
