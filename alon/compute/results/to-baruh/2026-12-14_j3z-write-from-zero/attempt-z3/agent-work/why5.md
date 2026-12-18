# Step 5 — do not rise into an enemy above-ahead; release before a 3-wide pit 3 columns ahead

Step 4 scored 2656.0 (19/30 flags). The wait at the lone brick worked: 3 of the 4 games that died there now reach
the flag, the 4th passed the brick and was killed later by a forced jump. In call 003 every one of the 11 lost games
has a random action at the decisive moment:

| x | game | what happened |
|---|---|---|
| 2746, 2751 | 0, 25 | forced jump under the last bricks 60-75 px before a Goomba pair: bump, lands right in front of it |
| 1938 | 10 | forced jump beside the brick before the 4-Goomba group, lands in front of it |
| 2006-2013 | 11, 13, 15 | group: forced press in the landing decision / forced jump 84 px early / forced release at decision 2 |
| 1412, 1414 | 5, 14 | 3-wide pit: forced release at decision 2 of the pit jump / forced jump 49 px before the pit |
| 1807 | 9 | forced press under a question block in front of a pair |
| 1221 | 8 | forced jump 30 px before the low bricks: Mario rises beside them next to the Goomba walking on top |
| 296 | 7 | forced jump before the first Goomba |

So what is left is the 5 % random actions. Most of these cannot be undone by later decisions (a bumped or released
jump has a fixed path). Two of them can, and both rules are general, not tied to these games:

## F. Do not rise into an enemy that is above-ahead (game 8)
A jump that starts 20-50 px before the low bricks takes Mario up beside them; with a Goomba on the bricks he
ends next to it. If he lets go while still below, the jump tops out under the bricks and he comes down in front of
them.
- conv1 `ENUP`, centre = the cell up-right of Mario: ReLU(4 Mario(below-left) + enemies in the 2x2 block
  [1-2 rows up, 1-2 columns ahead] - 4).
- The jump unit is split in two hidden units: `jump` = ReLU(T1far + T1tall + T1step + T2 + T3 - 10 F) (standing
  triggers) and `hold` = ReLU(R - 10 F - 10 CUTSTEP - 10 CUTSTEP2 - 10 ENUP) (rising); Q1 = jump + hold - cuts.
  So ENUP only stops the holding. A standing Mario still jumps when a Goomba falls down in front of him (that
  enemy is also "1 row up, 1-2 ahead", and jumping early is right there).
In game 8 this releases at the 2nd decision (Goomba 2 rows up, 2 columns ahead): the jump then tops out at 44 px,
below the brick tops (64 px).

## G. 3-wide pit that starts 3 columns ahead (game 14)
Step 2 releases a jump on its 1st/2nd decision when a pit starts 4-6 columns ahead. With the pit 3 columns
ahead (32-48 px) it kept holding, which is right for a 2-wide pit (the 84 px jump lands beyond it) but not for
the 3-wide one: the far side is 76-92 px away, so the full jump falls in for all but the nearest 1 px, while the
released one (42 px on) lands before the edge and leaves a decision for the pit jump when Mario is in the first
6 px of his column. New hidden units `cutpitw{x}` = ReLU(Mair(8,x) + Mair(9,x) + PITL(12,x+3) + PIT(12,x+5) - 2),
weight -10: first pit column 3 ahead AND the column 5 ahead is pit too.

## Check
Hand-made maps (work/test5.py and the earlier files). On the 12482 recorded decisions of call 003 the new network
differs in 10: games 8 and 29 (ENUP while rising beside/under the bricks), game 14 (the forced jump before the pit),
and games 2, 27 where the jump had been released already. Every other game replays decision for decision.

## Expectation
On these 30 games almost nothing can change: game 8 should get past x 1221 and game 14 may or may not be saved (its
released jump lands on the last 7 px before the pit). I expect about 2660-2720 and 19-20 flags. The purpose is the
unseen games: a forced jump in the 4 decisions before the low bricks is about a 10 % event per game, and most of
the time a Goomba is on the bricks then.
