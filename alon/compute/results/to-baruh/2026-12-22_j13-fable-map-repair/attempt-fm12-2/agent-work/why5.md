# Step 5: in silent states run right and jump (small weights this time)

## What step 4 did (call 004, score 1854.57; baseline 1496.37, step 2 1602.47)
The predictions held: x 675-706 4 deaths (step 3: 20), pit 1 no death (step 2: 8), pit 3 3 deaths of 11 arrivals
(step 2: 6 of 10). Median 1884. What is left:
- 10 deaths at x 1783-2023 (pairs of Goombas under the rows of blocks: Mario jumps, bumps his head in row 8 and
  comes down either on the Goombas or just in front of them - looks like a matter of a few pixels),
- **5 games that end by the 2000-decision limit**: 2 in the valley between the stair pyramids (x 2206) and 3 at
  the last staircase (x 2914-2930),
- 3 at the first Goomba, 4 at x 685, 3 in pit 3.

## The time-limit games
All five sit in silent states (4 or fewer hidden units on; 8361 of the 14600 decisions of call 004):
- Valley, x 2206: only unit 487 is on (12.6). Q is -1.66 ... -1.94 for all actions, `left+A+B` wins by 0.04
  over `right+A` and by 0.28 over `right+A+B`. A stays down, no jump starts; after a random release he jumps to
  the left.
- Last staircase: Mario lands on the second step (x 2914) with A down, `right+A+B` twice without effect, then
  the layer goes silent and `left+A+B` takes him back to the left edge of the screen (x 2796-2834). There only
  units 457, 204 (and 185) are on, with activations 1-4, and their output weights prefer left
  (457: +0.13 `left+A+B` against -0.02 `right+A+B`; 204: +0.11 `left`; 185: +0.41 `left`).
The games that passed the same places did it with a fresh `right+A+B` held for 5-6 decisions (step 4 episode 3 at
x 2913, episode 11 after a random release; in step 2 the valley was left this way five times).

In step 1 I tried `right+A+B` as the silent default through unit 487 with weight 0.30 and it cost 300 points:
at the foot of a pipe unit 487 is even more active (about 20) while other units still make the network back off
and take a run-up, and the large weight overrode that. Over all recorded silent states the weight that
`right+A+B` needs to win is below 0.03 in 90 % and below 0.07 in 95 % of them, so a weight of 0.04 decides the
silent states and adds only about 0.8 Q at the foot of a pipe (the back-off there wins by about 2).

## The edit (step 4 plus 4 numbers in `8.weight`)
`W8[right+A+B, 487] += 0.04`, `W8[right+A+B, 457] += 0.20`, `W8[right+A+B, 204] += 0.15`,
`W8[right+A+B, 185] += 0.20`.
Units 457, 204 and 185 have small activations (1-4), so they need the larger numbers; in awake states they are
on in 22 %, 18 % and 4 % of the decisions with activation about 1.5.

## Check on recorded states (forward pass only, no game)
- silent states: `right+A+B` is chosen in 96-99 % (with unit 487 on), 100 % (left edge), 99 % (other); before:
  `left` actions in 56-83 %.
- states with 5-19 units on: 21-33 % of the decisions change; with 20-39 on: 4-5 %; awake states: 1 %.
- foot of pipe 4 (x 880-900, on the floor): 7-15 % change; foot of pipe 3: 0 % on the step-4 states, 40 % on
  the baseline states (those are the baseline's dithering in front of the Goomba).

## What I expect
- The valley: `right+A+B` is held; about every 30 decisions a random action releases A, the next press starts
  a standing jump that is held (the states during the jump are silent too), and a held standing jump gets on top
  of the 4-block wall. Same on the second step of the last staircase.
- Time-limit games: from 5 to 0-1. Each valley game that finishes is worth about +30 on the score, each
  staircase game +8, so the expected gain is modest: about +50 to +100, within the noise of one call.
- Risk: more standing with A down at the foot of pipes 3 and 4. I will count the deaths at x 700-722 and
  x 880-900 and the time-limit games.
