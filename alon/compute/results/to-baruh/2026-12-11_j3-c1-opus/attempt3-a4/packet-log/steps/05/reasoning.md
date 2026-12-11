# Step 5: jump over the koopa (x ~1640), on top of step 4

## What step 4 showed (call 005, score 1401.13)
The wait unit worked: 4 more games got past the goombas at x ~1500 (ep 11, 16, 23, 27). Three of those then died at
x 1648-1660 (ep 11, 16, 27). Their frames show the level's only koopa troopa (a pale, taller sprite) walking left
toward Mario; the network never presses (dQ -0.3 .. -1.9 all the way from x 1590) and Mario walks into it.
Every game that passed the koopa (ep 0, 1, 5, 10, 15, 21, 23) took off at x 1641-1656 and held A for ~3 decisions;
ep 16 and 27 pressed only at 1656 (too late, they died at 1660) and ep 11 never pressed.

## What in the network marks this
There is no single clean koopa feature: channels that track the koopa's distance (e.g. channel 58 at cells (6,0)/(6,1),
channel 30 at (4,2)) also fire for other ground objects in 7-27% of decisions; landmark features of this stretch
(channels 39, 52, 51 at cell (3,2)) also fire at other block-and-hill scenery (~1% of decisions). Their SUM, however,
only exceeds 2.2 at x ~1625-1655 (mean over the six features 0.55-0.81 above threshold at x 1632-1646) and, in all
five recorded calls (~31800 decisions), only 47 times elsewhere (x ~400-450, 850-900, 3100; at most 0.47), and at
none of those 47 would the push below change the action.

## The edit
Hidden unit 48 never fires in the baseline (max pre-activation -0.06; weight row norm 0.59). Reused as "koopa ahead":
- `7.weight[48] = 0` except +1.0 on each of c39(3,2), c52(3,2), c51(3,2), c58(6,1), c58(6,0), c30(4,2)
- `7.bias[48] = -2.2`
- `9.weight[0,48] = -1.0`, `9.weight[1,48] = +1.0` (adds +2.0 * h to Q1-Q0).

## Expected effect
Offline on the step 4 trace: 16 flips, all no-press -> press, all at x 1631-1649, in exactly the 9 games that reached
the koopa. Ep 11, 16, 27 now take off at x 1634-1642 instead of walking into it; the others take off 7-21 px earlier
than before (koopa still ~35-45 px ahead, so with the koopa walking toward Mario it passes under him around the
top of the jump). Nothing else changes in the recorded games. Expected: those three games reach the next obstacles
(goombas at ~1785 and ~2005), roughly +15 to +35 on the mean.
