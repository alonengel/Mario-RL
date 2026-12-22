# Step 2 — the length of a jump is now controlled by what is ahead

## What the step-1 trace showed (score 1872, 1 flag)
Measured from the trace: full run = 12 px per decision (0.75 cell); a jump with A held to the top rises
1 row per decision for 5 decisions, lasts 12 decisions and covers 144 px (9 cells); a jump whose A lasts only
the take-off decision lasts about 6 decisions / 72 px; every extra decision of A adds about one decision of
flight, and after a release Mario lands about 5 decisions (60 px) later. Pressing A again after a release
does not lengthen the jump.

Where the 29 lost games died:
* 13 at the last pit (x 2448-2480, behind the 4-step stair): the full jump from the ground carried Mario over
  the 2-cell stair top; he came down on its last pixels or past it and had no decision left to jump the pit.
* 6 at x 1520: the full jump over the 3-cell pit landed directly in front of two Goombas.
* 4 at x 680: dropped from the 3-high pipe right behind the Goomba that walks between the pipes.
* 3 at x 1785, 1 at 1680, 1 at 2024: long jumps hit a block from the side or landed in front of an enemy.
* 3 with a random action at the critical decision (first Goomba, first pit, an enemy jump cut short).
So "always jump as far as possible" is the main fault: the landing point is not chosen.

## Change
The single "rising -> hold A" unit is replaced by one unit per feet cell (family R, rows 0-9, columns 0-11):
A stays held while rising **only if there is a reason**, so a jump is as long as it has to be.
"Rising at (r, c)" is computed in conv `1` (2 new channels RA, RB: feet of the newest frame here and Mario
one row lower in frame 2, or same row in frame 2 and one row lower in frame 1) and passed through conv `3`
as an exact-cell group PR. Unit: ReLU(K*(PR(r,c) - 1) + evidence), K = 128. Evidence:
* solid at (r, c+1..c+3) or at (r+1, c+1): the obstacle is still at feet level -> pipes and stair steps are
  cleared just high enough. On the 4-step stair this releases one decision earlier than before, so Mario
  reaches the top at its first cell (or is stopped by a step and climbs slowly); from a standstill next to
  a 4-high pipe it still holds to the top of the jump (needed: 66 px against 64).
* no ground at (11, c+1): a pit is ahead or under the front of Mario -> hold. Released when the last pit
  column is under him; at full speed he then lands about 3 cells behind the pit instead of 5-6, at low speed
  (take-off from the stair top) he is over the pit during the whole rise, so it stays a full jump.
* an enemy at columns c+3..c+7 in any row at or below the feet: that is where a release now would put him
  (60 px ahead, minus the enemy's walk) -> stay up until the enemy is within 2 cells, i.e. is passed under
  the jump. A single Goomba gets a hop of 6-8 decisions, a group a longer jump.

Take-off triggers (family A, feet on solid, standing for one decision, columns 0-11), any one is enough:
* solid at (r, c+1..c+3) (as before);
* enemy at (r, c+1..c+4) (the low-ceiling exception of step 1 is dropped: a hop is low anyway);
* enemy on lower ground ahead, rows r+1..r+4, columns c+1..c+6: Mario stands on a pipe or ledge and would
  drop next to it (the 4 deaths at x 680); with the enemy rule above the jump flies over it;
* no ground at (11, c+1): pit in the next column (unchanged, the late take-off works at any speed).
Family B (edge of a pit, last chance) is unchanged. Units used: 132 + 121 + 120 = 373.

## Checks
`work/test1.py work/try2.npz log/calls/000/trace.npz ref2`: the weights give exactly the action of the
plain-Python rules (`work/ref2.py`) on 20000 made-up maps and on the 5801 recorded maps of call 000 (0
mismatches). On the recorded maps the new rules release A where intended: 3 decisions after take-off at the
3-cell pit, at the 4th decision on the stair, and they jump from the top of the 4-high pipe when the
Goombas are below (`work/replay_ref.py`).

## What I expect
Most of the 13 deaths at the last pit and the 6 behind the 3-cell pit should disappear. New risks: hops that
land on the side of an enemy, low-speed hops from pipe tops, a hop that ends in a pit. Guess: mean x
2300-2700, several flags.
