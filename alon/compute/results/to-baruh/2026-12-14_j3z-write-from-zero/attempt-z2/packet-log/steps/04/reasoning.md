# Step 4 - design 4 = design 3 + pre-hop before the 3-wide pit + press at once after a stomp bounce

Step 3 scored 2841.0 with 21 of 30 finishes. Its three targeted games (1, 18, 22) all finished and the 18 earlier
finishes were unchanged, as predicted from the recorded maps.

## The 9 deaths left (same games and places as in step 2)
- 4 at the second Goomba pair (x 2009-2013): forced random A when the first pair is 4-5 cells ahead (3 games) or a
  forced release on the 2nd decision of the planned jump (1 game) -> stomp on the pair's second Goomba -> the stomp
  bounce (always about 4.5 decisions, A has no effect on it) lands ~24 px in front of the next pair.
- 2 at the 3-wide pit: forced release on the take-off decision / on the decision after it.
- 1 at pit 3: forced release on the take-off decision.
- 2 at the last Goomba pair: forced random A under the low blocks at x 2688-2751 (head bump, down in front of them).
All nine are forced actions at a bad moment. I looked for cell-level rules for each and found none that is safe;
e.g. a deliberate early hop before the double pair would in 1 case out of 5 be turned by my own "enemy 5 ahead"
hold into exactly the fatal full jump.

## A fact that makes a new kind of rule possible
Jumping does not change Mario's horizontal speed (7 px per decision in the air as on the ground). So a 1-decision
hop that I add well before a planned jump leaves the timing of everything afterwards unchanged - but while he is
in the air a forced random A does nothing.

## Changes
1. PRE-HOP (11 units, gate GJ, ground row only): if the ground is missing exactly 5, 6 and 7 columns ahead (only the
   3-wide pit; he is then 73-80 px from the edge), press A for this one decision. No hold rule extends it (the pit
   hold ignores a 3-wide pit that starts 3 or more columns ahead), so it is a 42 px hop that lands 29-36 px before
   the edge, 2-3 decisions before the real take-off. Reason: a forced random A on the ground 37-50 px before that
   pit is lethal either way (hop lands on the edge with no time to jump, full jump is 4-13 px short); that is a
   window of about 2 decisions = about 5 % of all games. With the pre-hop he is in the air during that window.
   After landing, a random hop starts at most 36 px from the edge, which the full jump clears.
2. BOUNCE PRESS (11 units, new conv-1 detector GL2 = Mario here + solid below + he was one row higher both 1 and 2
   decisions ago, ground row only): if an enemy is in the very next cell, press at once. A stomp bounce ends with
   two or more maps in the row above the ground (a real fall or a hop crosses a row per decision, so those do not
   trigger it). In that situation the normal rule ("stood here one decision") comes one decision too late; pressing
   at once works if he has already touched down (about half the time) and the enemy is still ~20 px away.

Checked with forward() against the boolean reference: 0 disagreements on recorded maps of calls 002 and 003 and on
100,000 made-up maps. On the recorded maps of step 3 the new network differs only by the pre-hop near x 1290 (all
games) and by the bounce press in episodes 0 and 4. I went through the forced actions of every game between
x 1285 and 1372: in each of them the pit take-off stays on the same decision as before.

## What I expect
The 21 finishes should stay (episodes 1 and 18 take off one decision earlier than in step 3, everything else is
identical). Episode 4 has a fair chance and episode 0 a small one to get past x 2011 through the bounce press.
So about 2841, perhaps +40 to +80. The real gain of the pre-hop (about 4-5 % more games passing the 3-wide pit) cannot
show on these 30 games, because none of them currently dies in that window.
