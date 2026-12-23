# Step 4 — extend the place table from x=1550 to the first stairs (x~2200)

Step 3 scored 1525 (median 1789, best 2226). Both repairs worked: 20 of 21 games crossed pit 2 and passed the two
Goombas behind it. Beyond s=1390 the network had no place cells, only the default (hold A) and whatever earlier
places happened to look similar, and Mario hopped more or less at random. Deaths: 2 at x~1675, 9 at 1786-1803,
5 at 1958-1962, 2 at 2018-2023; one game stood in the valley behind the first stairs (x=2226) until the time limit.

What the trace of step 3 taught me
- Enemy rule, confirmed by every death cluster so far: an enemy starts walking left (0.5 px/frame) when the camera is
  ~310 px before it, so a Mario running at full speed (3 px/frame) meets it at x = (enemy start) - 39:
  Koopa 1712 -> 1673, Goombas 1824/1848 -> 1785, 1984/2008 -> 1945, 2048/2072 -> 2009.
- What worked, by where A was pressed: Koopa: hops pressed at x 1611-1639 came down on it or over it (7 of 7),
  presses at 1603-1604 landed in front of it (2 of 2 died); presses at 1654-1658 rose against the side of the
  ?-block at 1696, got on top, Koopa passed below (3 of 3). Goomba pair at 1785: presses at 1764-1791 survived
  (4 of 4), short hops pressed at 1738-1752 hit the side of the ?-block at 1792 and fell in front of them (3 died),
  no press died (5). Second pair: only running into them (5 died); one game pressed at 1935 and cleared both pairs.
- The code repeats: s and s+768 or s+1536 give almost the same code where the foreground is weak. Measured on
  held-out games: decisions at s 1640-1672 are closer to the templates of the start of the level (s 92-124) than to
  their own place in 35% of cases. So that stretch cannot get its own action; whatever it gets, the start gets too.
- New fact: the blinking of the ?-blocks changes the code. In the stretch s 1627-1676 (x 1752-1800) the code in the
  light phase equals that of s 859-894 (after pipe 4) and of the start, both "no A" places that must stay so; in
  the dark phase it matches nothing and the default presses A. That, not skill, decided who passed the Goomba pair
  in step 3 (pressed at 1775-1797 in the dark phase; games in the light phase ran into them).

The table now (new rows; rows up to s=1390 unchanged except J8). 174 place cells from s=0 to 2125.
| camera s | Mario x | action | why |
|---|---|---|---|
| 1354-1390 | 1479-1515 | A | J8 as it effectively was (3 decisions), so that Mario lands at x~1580-1640 |
| 1491-1513 | 1616-1638 | A | J9: hop that comes down on the Koopa |
| 1513-1525 | | no A | one cell, weight 1.35: lets a Mario who was still in the air at J9 release A |
| 1525-1565 | 1650-1690 | A | J9b: second chance, up the side of the ?-block at 1696 |
| 1565-1627 | 1690-1752 | no A | early presses here hit the ?-block at 1792 from the side (3 deaths) |
| 1627-1676 | 1752-1800 | no cells | left to the look-alikes (no A in the light phase) and to the default (A in the dark phase): I cannot do better there without endangering the start of the level |
| 1676-1725 | | A | hold after that take-off (same code as J1) |
| 1781-1885 | 1906-2010 | A | J11: one full jump pressed after the low brick at 1888, over both Goomba pairs |
| 1977-2084 | 2102-2209 | A | J12: full jump over the first stairs; x0 2108-2120 reaches the top of the far stairs, earlier ones drop into the valley |
| 2084-2125 | | no A | same code as the pipe-2 corridor (s 540-600), which must stay "no A" |

Construction changes: (1) cells of the proven part (s<1400) keep their radius whatever comes later; a later cell
that resembles one of them with the other action gets a radius at most max(0.45 d, d-0.8); (2) a zone of a single
cell votes with weight 1.35; (3) a stretch can be left without cells. Zone check on the four recorded calls: all
zones up to s=1390 at 0.94-1.00 except the corridor before pipe 3 (0.79: 286 of its 296 misses are Mario standing
at the foot of pipe 3 with a larger camera lag, where pressing A is what he needs); new zones 0.86-1.00, the hold
zone 1676-1725 only 0.63. forward() reproduces the recorded codes and my actions on all 1472 probe stacks.

Expected: Koopa deaths gone, about half of the games lost at the Goomba pair at 1785 (blink phase), the survivors
mostly over the next two pairs to the stairs, where I expect many to end in the valley at x=2226. Mean ~1650-1800.
