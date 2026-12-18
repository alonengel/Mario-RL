# Step 2 - same goal as step 1 (get over the tall pipes), with the two faults of step 1 removed

## What step 1 showed (call 001, score 824.0, baseline 758.8)
Good: wherever Mario reached the foot of a pipe with A released, the sequence "no-A, right+A, right+A+B ..." appeared
and he climbed over (pipe 2 in many games, pipes 3/4 in some).
Two faults, both visible in the trace:
1. I had raised the plain "right" actions through unit 349. Unit 349 is already on 2-3 decisions BEFORE the pipe,
   while Mario is still in the air and the network wants to keep A down (it chooses "A" or "left+A+B", max Q 15-60).
   In 62 such decisions my edit turned that into a no-A action. Result: jumps over pipe 2 were cut short in most games,
   Mario came down next to pipe 2, climbed it slowly and 7 games died on the goomba at x = 700-710.
2. Standing at the foot of pipe 3, unit 463 (d) is not a fixed fraction of unit 349 (s): with "right" held it is
   d/s = 0.63-0.8, not the 0.86-0.98 I had measured with "right+A" held. With my threshold 0.93 the edit then said
   "release" for ever (1750 decisions of action 1 in games 14 and 24 = both time-outs), and also in the first
   decisions of a rise (d drops when Mario leaves the ground), which cut the jumps to 2.5 blocks.

## New facts used
* Unit 367 (call it b) is the cleaner "blocked" signal: it is 0 in all 62 harmful approach states above
  (Mario in the air with prospects), 7-10 when he is falling along the side of the pipe, 10-19 when he stands at the foot.
  It is active in only 4% of normal running states (mean 0.1).
* The walking-animation wobble at the foot is too small and its centre differs from pipe to pipe (gap between best no-A
  and best A action from -1.0 to +1.0 across 20 recorded standing phases), so it cannot be used as a release clock.
  At pipe 4 the base network even prefers no-A for ever. So at the foot the safe choice is "press", and a missed
  release has to come from one of the 5% random actions (any no-A action; then the fresh press gives the full jump,
  which the base network holds with action 4 after a quiet stand, as seen 8 times in the baseline).

## The edit (starting again from base.npz; 6 numbers of 9.weight)
    9.weight[1..4, 367] += 0.40     all four right actions beat left / A-only / up / down when blocked at a pipe
                                    (stops the retreat to the left that ended in time-outs; untouched before the pipe, b = 0)
    9.weight[2, 463]    += 0.45     standing or just taken off (d > 0): prefer right+A  -> press at the foot, hold in the rise
    9.weight[2, 349]    -= 0.1575   (= 0.45 * 0.35) arriving from the air: s is 13-25 while d is still 0-5, so right+A loses
                                    about 1.5 against "right" / "right+B" -> A is released before he lands; one or two
                                    decisions later d has caught up and right+A wins again = fresh press = jump
The step-1 boost of actions 1, 3, 4 through unit 349 is gone. The release threshold is now d < 0.35*s instead of 0.93*s,
so it only fires for a real arrival from the air (d near 0), not while standing (d/s >= 0.6) and not in a rise that
started from the ground (d = 4-15 there).

## Check without playing (argmax recomputed on the recorded states of calls 000 and 001)
* arrivals at the pipes: "4 5 4 9 2 9 9 9" (base) -> "4 5 4 1 2 2 2 2" in 7 of the 10 recorded first arrivals at x=722/898;
  the other 3 arrive with action 4 natively or by a random action and will wait for a random release.
* standing at the foot: right+A throughout (no more endless action 1, no more left+A+B).
* running states (mean Q > 20): 0.7-0.9% of decisions change, 1-2 of them from an A action to a no-A action
  (step 1: 3%, 25 such). The 62 harmful approach decisions of step 1 are all back to the base choice.
* recorded climbs and flights keep action 4.

## Expectation
The 7 deaths at x=700-710 and the 2 time-outs of step 1 disappear; fewer games end at 722 / 898 than in the baseline.
Guess: 900-1000. Still unsolved after this step: the first goomba (7 games), and the second pit at x=1376-1424
(the base network lets go of A one decision after take-off; 4 of the 5 games that got there died in it).
