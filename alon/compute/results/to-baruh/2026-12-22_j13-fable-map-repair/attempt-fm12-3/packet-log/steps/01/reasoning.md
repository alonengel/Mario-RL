# Step 1 — while Mario is moving up, keep A held (and keep moving right)

## What I saw in the baseline (call 000, score 1496.37, 4/30 finished)
- A jump in this game only reaches full height/length if A stays held for the whole ascent; one decision without A
  ends the "floaty" ascent for good.
- In the baseline trace the network holds an A-action in only 61 % of the decisions in which Mario is moving up
  (67 % in the first rows after take-off, 46 % higher up). Its preference between A and non-A actions while in the air is
  noise: the jump contrast (mean Q of A-actions minus mean Q of non-A actions) has an inter-quartile range of about
  -1.3 .. +3.6 on a Q scale of ~100, made of many small cancelling unit contributions.
- Consequence: most jumps are cut short. Four games died in the 3-tile pit at x ~ 1410 and one in the pit at x ~ 1137
  after a one-decision hop that started 1-2 tiles before the edge; tall pipes (x ~ 900) and the stairs cost many
  attempts, during which Goombas arrive.

## What the network already knows
The hidden layer has units that fire almost only when Mario's row decreased during the last one or two decisions
(statistics on 5985 baseline states; "precision" = share of the unit's active states that are rising states):

| unit | precision | share of rising states where active |
|---|---|---|
| 503 | 0.98 | 0.23 |
| 113 | 0.93 | 0.21 |
| 277 | 0.90 | 0.41 |
| 254 | 0.85 | 0.39 |
| 289 | 0.84 | 0.38 |
| 402 | 0.78 | 0.38 |
| 318 | 0.77 | 0.52 |
| 469 | 0.73 | 0.32 |
| 95  | 0.71 | 0.52 |
| 158 | 0.65 | 0.65 |

Each covers different heights (e.g. 469/95 the upper rows, 113/402 the rows just above the ground); together at least one
is clearly active in 94 % of fast-rising states. Their present output weights barely distinguish A from non-A actions
(jump contrast between -0.13 and +0.17), so the network does not use this knowledge.

## The edit (8.weight only, 20 numbers)
For these ten units add a positive weight to the two actions "right + A" (2) and "right + A + B" (4):
+0.9 for units 503, 113, 277; +0.6 for 254, 289; +0.45 for 402, 318; +0.225 for 469, 95, 158
(graded by how specific the unit is to rising). Typical activation when active is 5-10, so one clearly active pure unit
adds +5..+9 to Q(R+A) and Q(R+A+B), more than the usual gap between actions. Which of the two wins (B or no B) is
still decided by the network. Nothing else changes.

## What I expect
- Recomputed on the recorded baseline states: an A-action becomes the greedy action in 97 % (was 67 %) of fast-rising
  states in rows 7-9 and 87 % (was 46 %) higher up; greedy action moves right in 98 % of rising states (was 77-80 %).
- Side effects measured on the same states: A while falling fast 40 % -> 48 %, spurious A on clear ground
  15 % -> 23 % (the less specific units 469/95/158 cause most of this; they carry the small weights).
- In the game: longer, higher jumps -> fewer deaths in the two pits, faster passage of the tall pipes and the stairs,
  so a higher mean x. Risk: longer flights give less control, and A is held a little more often when landing (a jump
  cannot start on landing while A is still held) - that problem is not addressed by this step.
