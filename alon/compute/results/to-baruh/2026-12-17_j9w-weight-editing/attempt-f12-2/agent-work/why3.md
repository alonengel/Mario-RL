# Step 3 - make Mario re-press A at the foot of the tall pipes (pipes 3 and 4)

## What step 2 did (call 002, score 946.5; step 1: 851.7; baseline 758.8)
As predicted, 4 of the 7 first-Goomba deaths now survive (episodes 7, 11, 16, 27: A released at x 265-274,
right+A+B one decision later, a real jump). Episodes 0 and 8 release A but the network's wish to jump never
exceeds the 3.7 margin again, so they still die; 29 is a random action in mid-jump.

## The failure addressed now
12 of 30 games end between pipe 2 and pipe 3; 5 of them (1, 7, 13, 16, 19) at x = 722, the foot of pipe 3:
Mario hits the side of the pipe, lands, and then chooses action 3 (right+B, no A) on every decision -
4 to 17 decisions in a row - until Goomba 2 walks into him. Episode 18 does the same at pipe 4 (50 decisions).
In the other games the same "3 3 3 3 ..." lasts 12 to 140 decisions and only a random A press ends it.

Why step 1 does not alternate there (it does at pipes 1 and 2, "3 3 4 4 4 4"):
I located Mario in the pictures to label ground / rising / falling. On the ground at the foot of pipe 3 or 4
unit 349 is 20.9-27.5 (median 23.3) and the network's own Q[4]-Q[3] is -6.6 (-7.9 to -5.6); step 1 adds +3,
so action 3 always wins. While rising along the pipe unit 349 is 12.6-18.9 and Q[4]-Q[3] is about -1, so the
+3 of step 1 keeps A held (good). At pipe 2 the ground level is lower (median 16.7) and Q[4]-Q[3] is -1.2.
I could not centre this better with one number: the level shifts by 1-3 units with how the screen is scrolled.
But on the ground the level swings between two walking frames about 2.5 apart (21.5 / 24.0, 22.9 / 25.2,
24.4 / 27.2, 22 / 25.5 in four different games), and it climbs by 2 per decision when a Goomba approaches.

## The edit: a square wave of the level of unit 349, added to Q[4] only above 20.25
16 more spare units (254, 43, 482, 503, 496, 220, 319, 500, 311, 450, 266, 138, 435, 504, 151, 390; all
silent in calls 000-002, largest pre-activation below -3.4). Each is a copy of unit 349's input row with a
shifted bias, ReLU(pre349 - h), with one output weight on action 4. Together they add to Q[4]:
   0 below 20.25 | -3 on 20.75-23 | +10 on 23.5-25.5 | -3 on 26-28 | +10 on 28.5-30.5 | -3 on 31-33 |
   +10 on 33.5-35.5 | -3 on 36-38 | +10 above 38.5      (linear ramps 0.5 wide in between)
So on the ground at a tall pipe: level in a "-3" band -> action 3 (A released); level in a "+10" band ->
action 4 (right+A+B). Whatever the offset of the level, two walking frames 2.5 apart, or a level climbing
past a band edge, give "3 then 4" within a few decisions = a jump from the foot of the pipe. Once Mario is
in the air the level drops below 19 at the first decision (measured on 4 take-offs: 18.9, 16.7, 15.6, 14.0),
the wave is 0 there and step 1 keeps A held as before.

Everything below 20.25 is untouched, so pipes 1 and 2 and all normal play are unchanged: on the recorded
states of call 002 no decision with max Q >= 40 changes; on the ground at pipe 3 the choice goes from
3:4 = 212:0 to 124:88, at pipe 4 from 52:1 to 29:24.

## What I expect
- Pipes 3 and 4 are left within about 5 decisions instead of 12-140.
- Of the 5 deaths at x = 722, episodes 7 and 16 should jump in time, 1 and 19 perhaps, 13 probably not;
  episode 18 should pass pipe 4. Games that already passed will pass earlier and then play differently.
- Expected score about 980-1010.
