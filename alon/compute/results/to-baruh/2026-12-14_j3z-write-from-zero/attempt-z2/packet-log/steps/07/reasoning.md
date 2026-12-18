# Step 7 - design 7 = design 6 + an earlier first chance at the 2-wide pits

Step 6 scored 3021.4 with 27 of 30 finishes (prediction was 27, about 3020): episodes 2 and 9 got their forced A
inside the new pre-hop and finished, all 25 earlier finishes stayed.

## The 3 deaths left
- episode 13, pit 3 (2 wide): forced release exactly on the take-off decision; one decision later his centre is 4 px
  past the edge and A no longer starts a jump.
- episode 15, 3-wide pit: the same.
- episode 5, 3-wide pit: forced release on the decision after take-off (that pit needs 2-3 decisions of A).

## What the trace says about the take-off
All 80 pit take-offs of step 6 happened with x = edge-17 ... edge-11 (the 2nd map in the last ground column) and all
started a jump; the two attempts at edge-5 and edge-4 did not. So when the take-off map is at edge-12 or edge-11
(19 of the 80 take-offs) there is no second chance: a forced release there is a lost game.
In exactly those cases the map before was at edge-19 / edge-18, i.e. Mario's centre was already 5-6 px into the last
ground column. From there a 1-decision hop (measured 40 px) carries his centre to 30-32 px past the edge; he lands
when his front foot (centre + 4) is over ground, so a 2-wide pit (32 px) is cleared even without any hold, and
with the usual hold he has plenty.

## Change: PIT EARLY (22 units, two new conv-1 detectors on the oldest of the 4 maps)
- G3 sits on the cell where Mario stood three decisions ago (solid under him in that map) if he is in that row now
  and was one decision ago; PIT3 = no ground in a column, three decisions ago.
- unit (gate G3, rows 6 and 10): pit in column +2, none in +1 and +4, all three decisions ago -> press.
  Three decisions = 21 px, so this says: "a 2-wide pit starts in the next column and my centre is at least 5 px into
  the last ground column". With a map at 5-6 px it fires one decision before the usual take-off, which then remains
  as a second chance; with a map at 0-4 px it stays silent and everything is as before (take-off on the next map,
  at 7-11 px, and one more chance after it). For the 3-wide pit it is silent (from that far a third decision of A
  would be needed, which costs as much as it gains).
To make room, the six special-place rule families now cover Mario columns 5-12 instead of 3-13 (he is in column
7-11 at all of those places).

Units: 511 of 512. Checked with forward() against the boolean reference: 0 disagreements on recorded maps of calls
001 and 006 and on 140,000 made-up maps. On the recorded maps of step 6 the new network differs in 16 decisions,
all of them this press at x 1086 (pit 1) or x 2429-2430 (pit 3). I went through the forced actions that follow in
each of those games: the earlier take-off lands on the same decision or one earlier, nothing else changes.

## What I expect
Episode 13 takes off at x 2430, gets its forced release on the next decision and should still land on the far side
(by about 4 px, if my landing rule is right); then it has one pipe, the last Goomba pair and the final staircase
to go. So 27 or 28 finishes, 3021 or about 3044. The two deaths at the 3-wide pit remain.
