# Step 4 — keep the forced A-hold to rows 5-7 (do not force it higher than a ground jump can reach)

Starts from step 3 (1769.8). One change: the input weights of unit 3 ("moving up, 3-6 rows above the ground").

## What step 3 showed (call 005)
- The repair worked where it was aimed: only 3 games died at the Goomba behind the second pipe (7 in call 003,
  12 in call 004). With A held through rows 6 and 5 the flight ends on top of the Goomba or behind it.
- But 9 games died in the first pit (x 1122-1152), where step 2 had lost none. All nine take off from the top of the
  fourth pipe (4 tiles high, Mario in row 6) at x ~ 933 and, with step 3, keep A all the way up to row 1:
  a flight of about 190 px that comes down exactly into the pit, which begins 160 px behind the pipe.
  In step 2 the same take-off released A at row 4 ("955: row 4, action R"), landed at x ~ 1065 on the ground, ran on
  and cleared the pit with a normal jump (0 of 22 died there).
  The cause is the part of unit 3 that I had added for rows <= 4 (channel 38 @ (2,4), channel 11 @ (1,4),
  channel 54 @ (2,3), full weight on channel 11 @ (2,4)): A was greedy in 100 % of rising decisions in row 4 and 93 %
  above (80 % / 70-80 % in step 2).
- A jump that starts on the ground cannot rise above row 5 (5 tiles is the maximum of a running jump), so holding A
  above row 5 only matters for jumps that start on a pipe, a block or a stair - exactly the jumps that are too long.

## The edit (6.weight of unit 3 only, 4 numbers)
unit 3 = ReLU(ch11@(3,3) + ch11@(3,4) + ch54@(3,3) + ch37@(2,3) + 0.5*ch11@(2,4) - 1.0), output weight +5 on
R+A and R+A+B as before. Removed: ch38@(2,4), ch11@(1,4), ch54@(2,3); ch11@(2,4) reduced from 1 to 0.5
(in column 8 it also fires in row 4, and half of it stays below the threshold there).
On the recorded states the unit is active in 99-100 % of rising decisions in rows 7, 6 and 5 in column 7
(94-100 % in column 8), 8 % in row 4 and 0 % above (was 100 % / 52-81 %); 0 % while standing on the ground.
With the whole network: A greedy in 97-100 % of rising decisions in rows 5-7 (unchanged), 76 % in row 4 and
70-81 % above (step 2 level).

## What I expect
- The pipe-2 repair of step 3 stays (it needs rows 6 and 5 only).
- Jumps from the fourth pipe go back to the step-2 length: no systematic landing in the first pit.
- So roughly step 2 without most of its 7 deaths behind the second pipe: a score above 1962.
- Not addressed: the top of the second staircase (8 of 12 arrivals died there in call 005; a flight at full speed
  ends on the last tile before the pit and there is no decision left to jump).
