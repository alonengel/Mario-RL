# Step 6 — three local repairs from the trace of step 5 (score 1592)

What step 5 showed:
- The 2.5x vote works: from the ground the full jump J11 is now held (A for 8 decisions) and lands at x~2060 behind
  both Goomba pairs (4 of 4 such games). But 5 games died at x 1955-1966: they came out of the previous jump on top
  of the single brick at x 1888-1904, the J11 zone began at s=1781 = x 1899-1913 for them, i.e. as they ran off the
  brick; the press came 1-2 frames after leaving it, no jump, and they dropped in front of the Goombas.
- Valley behind the first stairs (x=2226): 3 games stood there until the time limit. My 5 valley cells fired in only
  2 of every 8 decisions (A, A, then six times no A), so each jump from standing was cut after 2 decisions (peak 43 px,
  the wall is 64). The code of a Mario standing there runs through a cycle of exactly 8 decisions (mean change 0.5
  between phases, 0.08 after 8, 16, 24 decisions); my templates were averages over the cycle.
- Second stairs: 3 games reached the top and still ran into the pit: the "no A" cell did release A (x 2424-2433)
  but the new press came at x=2443, 3 px before the edge, too late.
- Unchanged: 7 deaths at the Goomba pair at x~1790 (blink phase), 12 games lost before x=1550 to random actions
  (early or cut jumps at pipe 2, random hops before the pits).

Changes:
| what | step 5 | step 6 |
|---|---|---|
| J11 start | s 1781 | s 1766: a Mario on the single brick presses one decision earlier (replay of the 5 lost games: A at x 1887-1892, on the brick); from the ground the press at x~1890-1905 still reaches head height only behind the brick |
| valley cells | 5 cells, radius 0.6, vote 3x | 40 cells: one per phase of the 8-decision cycle for each of the 5 recorded stays, radius 0.75, vote 5x. Replay on the recorded stays: A in 79-100% of the decisions with runs of 142-300 in a row. In the corridor that looks like the valley no recorded decision changes its action at x 665-685; over the whole proven part (s<1400) 35 of 27992 recorded decisions change |
| top of the second stairs | A to s 2278, no A 2278-2292, A from 2292 | A to 2266, no A 2266-2280 (vote 3x), A from 2280. Replay on the 5 recorded passages: release at x 2399-2428, new press at x 2420-2437 (edge at 2446) |
190 place cells along the level (s 0 to 2334) + 40 valley cells + 2 stripe units = 232 of the 256 units of layer 2.

Expected: the 5 brick games now fly over both Goomba pairs (from a brick 64 px up they should land on the low
bricks at x~2060 or behind them); the valley is left by a jump from standing after a few attempts; some games cross
the second pit and run into unknown level beyond x=2550. Mean maybe 1700-1800; first games beyond 2600.
