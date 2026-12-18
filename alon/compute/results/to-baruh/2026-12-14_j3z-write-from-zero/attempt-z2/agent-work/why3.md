# Step 3 - design 3 = design 2 + two narrow changes (work/design3.py -> work/try3.npz)

Step 2 scored 2641.8 with 18 of 30 finishes (step 1: 2136.6, 12 finishes).

## The 12 deaths of step 2 (from its trace)
| where | games | what happened |
|---|---|---|
| x 2009-2013, second Goomba pair | 4 | 3: a forced random A started a hop when the first pair was 4-5 cells ahead; the (now held) jump came down on the second Goomba of that pair = a stomp, and the fixed stomp bounce lands about 24 px in front of the next pair. 1: a random release on the 2nd decision of the planned jump, same ending. The planned "let go and land between the groups" itself worked 19 times out of 19. |
| pit 2 (3 wide) | 4 | 2: random hop that started about 50 px before the edge: my new pit hold turned it into a full jump, which is 84 px and falls 8-11 px short. 1: random release on the decision after take-off. 1: random release exactly on the take-off decision. |
| pit 3 | 1 | random release exactly on the take-off decision |
| x 2750, last Goomba pair | 2 | random hop under the low blocks at x 2688-2751: head bump, down in front of the pair |
| x 665 | 1 | two random releases spoiled two jumps onto the 3-high pipe; 14 decisions later than usual the Goomba behind that pipe had walked to exactly where Mario drops off it |

Eleven of the twelve involve forced random actions at a bad moment. Also learned: a jump can no longer be started
once Mario's centre is about 2 px past an edge (presses at x = edge-11 or earlier all worked, at edge-5 and edge-4
did not), so "press on the next decision" is not a usable second chance at a pit.

Important about the test itself: each of the 30 games replays the same forced actions at the same decision numbers
on every call (episodes 4 and 24 got a random A at the same spot in steps 1 and 2). So a change that shifts Mario's
timing reshuffles which games are hit, and a score difference of one or two games between two networks is mostly
that reshuffling. For this step I therefore only add rules that are silent in every game that already finished:
on the recorded maps of step 2 the new network decides differently in 4 episodes only (1, 18, 22 = three of the
deaths, and episode 8 where the only difference is a useless re-press in mid-air that is now gone).

## Changes
1. Pit hold, term "- PIT(c+5)": if a pit starts 3 columns ahead AND is 3 wide, do not hold. A full jump is 84 px,
   such a pit needs up to 96; a 1-decision hop (42 px) comes down before the edge and the normal pit jump follows.
   (2-wide pits 3 columns ahead are still jumped in one go; nearer pits are unchanged.)
2. New LEDGE rule (10 units, gate GJ, only Mario row 7 = the top of the 3-high pipe): no floor in the next column,
   an enemy 3-4 columns ahead on lower ground, none nearer -> press A. Walking off there takes 5 decisions to reach
   the ground, in which an oncoming Goomba comes 45 px closer: exactly the "right in front of it" landing. Jumping off
   instead flies over it (the enemy-hold rules then keep A down until it is behind). In the normal timing the Goomba
   is 5 columns away at that moment and the rule is silent; on the 4-high pipe the usual two Goombas below are
   stomped by simply walking off (30 of 30), so the rule is not used there.
Not used after testing on the recorded maps: a "press at once when landing next to an enemy" rule. It would also
fire in a game that survives today, and it fails whenever the first map in the ground row is still mid-air.
Also tidied: the let-go units only for rows 6-9 and pit-press units for rows 6-10 (the other rows never fired).

Units: 2 + 121 press + 55 pit press + 121 enemy hold + 121 pit hold + 44 let go + 10 ledge = 474 of 512.
Checked with forward() against the boolean reference: 0 disagreements on the recorded maps of calls 001 and 002
and on 100,000 made-up maps.

## What I expect
The 18 finishes stay (their decisions are identical). Episode 22 should get past x 665 and episode 1 past pit 2;
episode 18 is a coin flip (it lands 6 px before the edge). So 2641.8 or a little more, perhaps +100 to +200.
The big remaining losses (random hop in front of the double Goomba pair, random release over the 3-wide pit) are
not touched by this step; I do not see a cell-level rule that removes them.
