# Step 4 — re-arm the jump button when the screen stops scrolling, and hold jumps at pipe 4

## What step 3 showed (call 003, score 824.1; steps 1-2: 782.0, 771.4; baseline 758.8)
- The release bands work as designed: waits at pipe 3 fell from 20-51 decisions to 8, 9, 10, 10, 10, 13, 17.
- Two things at the pipes still fail:
  1. Pipe 4, episodes 26 (died there) and 17 (40 decisions): the jump starts but in the air (sigma 35-41) the
     network prefers R+B to R+A by up to 3.5, more than the +0.05*sigma I gave R+A in step 2. A is released after
     one or two decisions and the jump is cut (tracked: Mario rises 13 picture rows, the pipe needs 22).
  2. Mario still usually ARRIVES at a pipe with A held down, so he must first stand and wait for a band.
- Where the 30 games end now: first goomba 7; between pipes 2 and 3 (goomba, or foot of pipe 3) 12;
  pipes 3-4: 2; first pit 3; second pit 4; later 2.
- The 12 deaths between pipes 2 and 3 all look alike: after the jump over pipe 2 Mario comes down, the network
  presses A while he is still in the air, he lands with A held and runs into the goomba or the pipe, asking for
  a jump (R+A+B, 3-6 decisions in a row) that cannot start. In exactly these moments the screen has stopped
  scrolling (he fell behind the scroll line on pipe 2), so sigma = pre349 + pre322 climbs from below 0 through
  1..9 to 13-21 in one or two decisions. In those first decisions the network's wish for A is weak
  (A beats the best no-A action by 0.2-2.7 in the eight cases I looked at), while in real jumps in progress
  at the same sigma it is strong (5-27).

## The edit (built from base.npz; the step-3 parts are kept)
sigma is computed by spare hidden units with `7.weight row = row349 + row322` (13 spare units now).
1. **Re-arm band**: while sigma is in [1, 8] (ramps 0-1 and 8-9) every A action loses 3.5.
   Weak wishes for A are overruled for one decision (the best no-A action is taken, mostly R+B or noop);
   strong ones are not. On the next decision sigma is past the band, the network asks for A again, and
   now the press is fresh, so a jump starts — over the goomba, or at the pipe instead of after a wait.
2. **Hold unit** relu(sigma - 14): R+A and R+A+B gain 0.2 per unit above 14 (+4.2 at sigma 35, +5.4 at 41).
   This beats the 3.5 that R+B had in the air at pipe 4, so a jump that has started there is held.
3. The two pipe bands of step 3 ([43, 44.5] and [51, 53]) are made deeper (20 instead of 8), because of item 2.
Steps 1-2 on units 349/322 are unchanged (+0.07 R, R+B, R+A+B; +0.12 R+A).

## Offline check on the recorded step-3 states
- sigma < 0 (normal running, 2,070 states): Q unchanged (difference 1e-7).
- sigma in [1, 8]: 25 of 100 choices change from an A action to a no-A action; 59 keep R+A+B.
- sigma in [20, 42] (in the air at pipes): A is held in 97-100 % of states (before: 87-89 %).
- 82 of 2,722 choices change in total; 32 of them before pipe 2 (x < 600).

## What I expect, and what could go wrong
- Fewer deaths between pipes 2 and 3: I count 4-5 of the 12 where the band would have given a release followed by
  a press at least one decision before the death; I expect to save perhaps 3.
- Pipes 3 and 4 are often cleared on arrival (release at sigma ~5, jump at ~17, held by item 2).
- Risk: a jump at pipe 1 or pipe 2 whose wish for A is weak gets cut by the band. No enemy lives there, so the
  cost should be time, not lives. If deaths appear before x = 600 the band is wrong.
- First goomba (7) and the pits (7) are not touched: sigma is far below 0 there.
- Score: +30 to +60 if the re-arm band works as hoped; the death counts per place are the test.
