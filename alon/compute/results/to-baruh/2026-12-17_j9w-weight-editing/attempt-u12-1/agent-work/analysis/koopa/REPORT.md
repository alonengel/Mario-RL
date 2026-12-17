# Beyond the post-pit-2 pair: the Koopa, the x-1800 pair / ? block area, and game 3's death at 1965 (calls 0-5)

Area: `work/analysis/koopa/`. Data: `log/calls/000`-`005` (traces, results), the state tables `state_000`-`005.npz`, the far
panorama and object detector of `far/` (`pano_far.npz`, `f05_objects.py`) and the ground-Goomba detector `pairs/goomba.py`.
Network: step 4 (`work/try4.npz`), replayed exactly offline on every recorded observation of calls 0-5. `mario_tool.py` was
never run (only its `forward()` through `util.qh`). Nothing was trained, fitted or searched. **No candidate file was built**
(section 3.4 says why). All my files are in this folder; section 10 lists scripts, outputs and pictures.

Notation (as in the far report):
- `dK` = Koopa centre − (Mario x + 8); `dG1` = the same for the first Goomba of a pair.
- `a_pref` = best A action − best non-A action (try4). `RB_need` = Q[greedy] − Q[R+B].
- **F2** = A pressed in the last falling decision, so Mario lands with A held and cannot start a jump.
- `k0, k1, ...` = take-off decision and the decisions after it. "k1 release" = A released one decision after take-off.
- LAND / PRE / NEXT = the A-held landing row / the falling decision before it / the decision after it.

## 0. Short answer

1. **Arrivals (x > 1560).** 14 games in calls 0-5: c0 e2; c2 e21, e24; c4 e3, e4, e10, e18, e24; and **c5 e3, e4, e6, e10, e26,
   e28**. Only calls 4 and 5 are on-policy for steps 3 and 4: 11 arrivals.

   | hazard | arrivals | passed | died | how they died |
   |---|---|---|---|---|
   | Koopa (x ~1640-1700) | 14 | 9 | **5: c2 e21 1659, c4 e4 1674, c4 e24 1673, c5 e4 1659, c5 e10 1647** | **all F2**: A-held landing at dK 78 / 58 / 44 / 32 / 32. In 4 of 5, the hop or jump had bonked the bricks at x 1600-1631 first |
   | ? blocks + x-1800 pair (x 1700-1800) | 9 | 2 (c2 e24, c5 e3) | **7** | **4 hit the left face of the ? block at 1792** at mid height: c4 e10, c4 e18, **c5 e26, c5 e28**. 1 fell from the high ? block onto the pair (c4 e3). 1 stuck at the left face of the ? block at 1744 with 5 random actions (**c5 e6**). 1 F2 by the base network (c0 e2) |
   | x-1985 pair | 2 | 0 | **2: c2 e24 1953, c5 e3 1965** | F2 landing in front of the pair; c5 e3 also released A at k1 of its jump |

2. **Koopa: a step-4-style release is not possible.** I checked three things.
   - **(a) No trained unit sees the Koopa at the landing distances.** The Koopa-sensitive units (122, 159, 382, 510) rise only
     inside dK ≈ 50. Their medians on ground rows at dK 50-70 are −2.6 / −13.0 / −22.1 / −37.6, and lower further out
     (`out_ko11`). Units 129, 93 and 26 do not respond to the Koopa at all.
   - **(b) The thresholded-copy scan covers only one death.** Over the 5 A-held landings, only one row lies above the maximum
     of all protected rows (every try4 take-off and k1-k3 hold, calls 0-5): c5 e10's landing, on units 159 and 382. Margins
     are +3.6 and +2.5. At the falling decisions nothing is coverable (best −1.5). At the next decisions, only c5 e10 and c5 e4
     are; c5 e4 is then at dK 22, too late (`out_ko12`).
   - **(c) Even a perfect Koopa detector would not work with one push.** "Release at the landing, the network presses next"
     needs the A-preference to rise from LAND to NEXT. It falls in 3 of the 5 deaths (c2 e21 6.77 → 3.49; c4 e24 7.92 → 4.90;
     c5 e4 3.73 → 3.35). c5 e4 keeps an R+B-form window only because R+B itself gets worse, and that jump would start at
     dK 22, too late. The windows of the remaining two do not overlap (`out_ko20`):

     | game | R+B push window | A veto window |
     |---|---|---|
     | c4 e4 | 3.77-4.28 | 2.80-4.28 |
     | c5 e10 | 12.84-13.73 | 1.44-1.74 |

     Step 3's 122→A vote, which makes step 4's ramp work at the first Goomba, is 0 at all 5 Koopa landings.
3. **x-1800 pair: no handle either.**
   - The on-policy deaths there are not A-held landings. They are the face of the ? block at 1792, the high-block route, and
     a random-heavy trap. Only c0 e2 (base network) was F2.
   - No unit tracks the pair's distance. Unit 122 is flat at about −22 for every dG1 bin: the pair walks in front of the small
     hill and under the ? blocks (`out_ko19`).
   - Delay form (stop the jumps at dG1 64-73 from x 1740-1750 that meet the face): best margin −12.4, with about 1,000
     protected rows above the target (`out_ko10`).
   - Release form (A-held ground rows in front of the pair): best margin −5.5.
4. **Game 3 (1965).** Chain of events:
   - It passed the x-1800 pair from the top of the ? block at 1792 (s236, +7.15). A random R+B* at k1 (s237) cut that jump.
   - It hit the left face of the brick at 1888 (s243-244) and pressed A while falling (+0.52). It landed with A held at x 1874
     (dG1 95) and lost 4 decisions.
   - It then jumped at dG1 69 and released A at k1 (s250, R+B −1.73). The hop came down on the first Goomba of the x-1985
     pair.
   - Verdict: one random cut plus F2 plus the network's k1 release. No handle.
5. **Cross-area finding (pairs / landing areas): step 4's ramp misfired at the post-pit-2 pair in call 5** (`out_ko16`).
   - c5 e1 s151, x 1507: A released, can jump, first Goomba at dG1 20. Without units 5/6 try4 presses A (a_pref +5.30). The
     ramp (pre122 24.1, push 11.5) made it R+B, and the game died one decision later at 1515.
   - pre122 reached 24.1-26.4 at the pair in call 5. In calls 0-4 it never exceeded 16.22 outside the first Goomba. This
     range overlaps the first-Goomba A-held landings (20.6-24.3), so no threshold separates the two.
   - At the first Goomba the ramp worked as designed in call 5: games 0, 8 and 27 released at x 271-275, then pressed. They
     reached 699 / 681 / 1409 (about 300 in call 4).
6. **Verdict.**
   - The Koopa deaths are a systematic flaw (F2 after a slow or bonked jump). Expect about 1 in 3 arrivals to die there.
   - The x-1800 pair is a geometry trap for this policy: its usual take-off point leads into the ? block face.
   - Neither has a handle in the trained units. **I built no candidate and recommend no step here.**
   - Stakes are small (call-5 numbers, section 8): about +8.5 per call from the Koopa alone, +19 from the x-1800 pair alone,
     and about +39 if both were fixed completely.

## 1. Data, method and checks

- **Cache** (`ko01_cache.py` → `cache4_00N.npz`): exact try4 pre-activations of all 512 units and Q, for all valid rows of
  calls 0-5 (13,053 / 3,391 / 3,864 / 2,621 / 4,024 / 4,460 rows), plus the conv features of the rows with x ≥ 1380.
  - Against `util.qh`: max |ΔQ| 2.3e-5 (calls 0-4) and 3.8e-5 (call 5); argmax agreement 100%.
  - **Against the call-5 recording (played by try4):** max |ΔQ| 5.3e-5, argmax agreement 1.00000, hidden values within
    0.031 (float16).
  - The reserved units 11 and 13 are dead on every recorded observation: max pre −1.44 and −2.03.
- **Enemy tracks** (`ko04_tracks.py` → `tracks.npz`): far `f05_objects.objects_in` blobs and `pairs/goomba.py`, on every row
  with x ≥ 1500 of the 14 far games.
  - The Koopa was first seen at camera 1451-1464 (Mario x 1569-1591), centre 1702-1710, walking left at 2.0-2.7
    px/decision. Same as the far report, now 14 of 14 games.
- **Row sets** (`ko05_sets.py` → `sets.npz`), with try4's greedy action, a_pref and RB_need on every row:
  - **TK**: Koopa F2 rows. Ground, A held before, try4 greedy holds A, Koopa ahead at 0 < dK ≤ 90 (28 rows).
  - **TOFF**: every try4 take-off, i.e. can jump and try4 greedy holds A (1,968 rows, calls 0-5).
  - **K13**: every k1-k3 hold, i.e. rising or apex after a recorded jump start, try4 greedy holds A (3,798 rows).
  - **Protected** = TOFF ∪ K13: every row where a release would cut or delay a jump.
- **Pictures**: every death was read from the frames (section 10). The state table is less reliable beyond x 1300 (feet rows
  of 55 at c5 e10 s232-235 are a mis-detection; Mario is on the ground in the frames).

## 2. Every far arrival (calls 0-5)

Sources: `out_ko02_c5.txt` (every call-5 decision from x 1424, try4 greedy, a_pref, Koopa/Goomba distances, active copy units),
`out_ko17_events.txt` (jumps, holds, landings, blocked rows, random actions, all 14 games), `out_ko08_kzone.txt` and
`out_ko09_pairzone.txt` (zone rows with unit values), and the frame sheets in `img/`.

### 2.1 Call 5, game by game

| game | Koopa | ? blocks / x-1800 pair | end |
|---|---|---|---|
| **e3** (1965) | Take-off s206 x 1608, dK 77, +4.67, hold 4 (s207 random A* = greedy). Ran into the left face of the ? block at 1696 at s213 (dx −2); the Koopa walked under him. Landed behind it at s216 (dK −24) | Ground jump s220 x 1703 (+0.53). Stopped at the face of the ? block at 1744 (s223-225), climbed on top. Jumped from its top (s227, +3.24). Landed on top of the ? block at 1792 (s235). **Jumped from there over the pair** (s236 x 1800, +7.15); random R+B* at k1 (s237) | Hit the face of the brick at 1888 (s243-244). F2 landing x 1874 (s244 RAB falling +0.52). Jump at dG1 69 (s249). **k1 release** (s250 R+B −1.73). Died on the x-1985 pair at 1965 (section 5) |
| **e4** (1659) | Fell from the post-pit-2 jump into the left face of the bricks at 1586 (s197-199, dx 0-2). Slow restart (dx 2, 4, 6, 7). **L+A take-off s204 x 1607, dK 77, +0.36, dx 8 → 6**. **Bonked the star brick** (s207). s208 random L+A* while falling (greedy R+A+B +6.62: A pressed either way). **A-held landing s209 x 1641, dK 32** → R+A+B, R+A, A | — | died 1659 (Koopa) |
| **e6** (1756) | Jumped from the top of the bricks (s217 x 1613, ft 50, L+A +0.23, dK 83, hold 4, apex feet 24). Passed high over the Koopa | Came down at x 1729 (s229-230, random L* at the landing). Jump s231 x 1728 (dG1 81) **into the left face of the ? block at 1744**. Stuck at x 1724-1735 for 17 decisions, with random L* s230, L+A+B* s232, down* s238, L* s240, L+A+B* s241 (k1 released by the network). On the ground at x 1740 / 1748 with dG1 28 / 19, no jump (a_pref −1.69 / −0.18) | died 1756 (first Goomba of the x-1800 pair) |
| **e10** (1647) | Landed s212 x 1598 (A released, noop). **L+A take-off s213 x 1605, dK 84, a_pref +0.08**, dx 5-7. **Bonked the star brick** (s216, used block and Starman in the frames). Falling presses s217 R+A+B +0.27, s218 A +0.04. **A-held landing s219 x 1643, dK 32.** Then **16 more decisions with A held** (L+A+B / A / R+A, retreating from x 1647 to 1619) while the Koopa closed from dK 32 to 15. A was held for 23 decisions in a row (s213-s235) | — | died 1647 (Koopa) |
| **e26** (1782) | L+A take-off s248 x 1614, dK 78, +0.26. **k1 release** (s249 noop). Re-pressed in the air. Came down on the Koopa: **stomp** (s253-254) | Landed x 1717 (A released). **Ground jump s260 x 1750, dG1 64, +0.73, hold 3** → **left face of the ? block at 1792** at x 1778 (s263-267, dx 0). Slid down onto the first Goomba | died 1782 |
| **e28** (1782) | Take-off s216 x 1621, dK 68, +2.87. **k1 release** (s217 R+B). **Stomp** (s221-222) | A-held landing x 1713 (s224). Step 2's unit 1 released it (s225) and delayed the take-off at s226 (x 1730, dG1 83) by one decision (section 6). **Ground jump s227 x 1740, dG1 73, +1.03, hold 2** → **left face of the ? block at 1792** at x 1778 (s231-233; random R+B* s232 = greedy) | died 1782 |

### 2.2 The Koopa: 14 arrivals

**Passes (9).** All took off with A released, at dK 66-88:

| game | take-off x | dK | dx at k0 | hold | what happened |
|---|---|---|---|---|---|
| c0 e2 | 1610 | 80 | 12 | 3 | over the Koopa |
| c2 e24 | 1608 | 88 | 11 | long | over, onto the ? block at 1744 |
| c4 e3 | 1624 | 67 | 10 | 3 | onto the ? block at 1696 |
| c4 e10 | 1626 | 66 | 10 | 2 + re-press | stomp |
| c4 e18 | 1619 | 76 | 8 | 4 | onto the ? block at 1696 |
| c5 e3 | 1608 | 77 | 9 | 4 | face of the ? block at 1696, the Koopa walked under |
| c5 e6 | 1613 (from the brick top) | 83 | 8 | 4 | high over |
| c5 e26 | 1614 | 78 | 11 | k1 | stomp |
| c5 e28 | 1621 | 68 | 12 | k1 | stomp |

**Deaths (5), all F2:**

| game | what led there | A-held landing | after it |
|---|---|---|---|
| c2 e21 | early hop at x 1579 (dK 114, +10.09); k1 release; re-press while rising; bonk on the bricks; R+A+B while falling (+5.41) | x 1619, **dK 58** | R+A+B ×3, A |
| c4 e4 | from the post-pit-2 jump; L+A while falling (+0.50) | x 1615, **dK 78** | R+A+B ×5 |
| c4 e24 | early hop at x 1585 (dK 115, +4.22); k1 release; re-press; bonk on the star brick; R+A+B while falling (+3.73) | x 1643, **dK 44** | R+A+B ×3 |
| c5 e4 | brick face at x 1586; slow L+A take-off at 1607 (dK 77, dx 8); bonk on the star brick; A while falling | x 1641, **dK 32** | R+A+B, R+A, A |
| c5 e10 | slow L+A take-off at 1605 (dK 84, +0.08, dx 5); bonk on the star brick; A while falling (+0.27, +0.04) | x 1643, **dK 32** | A held 16 more decisions |

- **The bricks at 1600-1631 are the upstream cause in 4 of 5 deaths.**
  - Two were slow take-offs at x 1605-1607 (dx 5-8): Mario is still under the star brick (1616-1631) at k2-k3 and bonks.
  - Two were early hops at x 1579-1585, which bonk the bricks after a k1 release and a re-press.
  - After the bonk Mario comes down 4-6 decisions after take-off at dK 32-58 and presses A in the fall.
  - The faster take-offs at x ≥ 1608 (dx ≥ 9) and the ones from x ≥ 1619 cleared the bricks. c2 e24 (1608, dx 11) cleared
    them narrowly: at k2 it was at x 1630, and the brick ends at 1631.
- **The rule** (11 ground take-offs at dK 66-88 with A released):
  - 9 passed;
  - the 2 failures were the slow, bonked take-offs (c5 e4, c5 e10);
  - every death had A held at the landing.
- **Why a landing at dK 32-44 is fatal.** At full speed the closing speed is about 14 px/decision.
  - A jump one decision after such a landing starts at dK 18-32. That is inside the far report's "rises into the Koopa" range
    (c4 e24, model B).
  - Only c4 e4 (dK 78) and c2 e21 (dK 58) had time for "release at the landing, jump next".
  - c5 e10 was slow (Mario nearly standing, Koopa 2.4 px/decision). For 16 decisions any release followed by a press would
    have started a jump at dK 23-32, which most likely ends on the Koopa's back (a stomp).

### 2.3 The ? blocks and the x-1800 pair: 9 arrivals

| game | path | result |
|---|---|---|
| c2 e24 (step-2 play) | ground jump at x 1772, dG1 38 (k1 release); bonked the ? block at 1792 from below; stomp | **passed** |
| c5 e3 | climbed the ? blocks at 1744 and 1792; jumped from the top of 1792 at x 1800 | **passed** |
| c4 e10 | blocks at 1744, then stopped by the **left face of the ? block at 1792** (x 1779) | died 1794 |
| c4 e18 | block tops at 1696 and 1744, then the **left face of 1792** (x 1778) | died 1782 |
| **c5 e26** | ground jump x 1750, dG1 64, hold 3, into the **left face of 1792** (x 1778) | died 1782 |
| **c5 e28** | ground jump x 1740, dG1 73, hold 2, into the **left face of 1792** (x 1778) | died 1782 |
| c4 e3 | fell from the high ? block onto the pair | died 1794 |
| **c5 e6** | **left face of the ? block at 1744** (x 1724-1735, 17 decisions); 5 random actions; no jump at dG1 28 / 19 | died 1756 |
| c0 e2 (base play) | F2 landing at x 1727, dG1 87 | died 1792 |

**The face geometry** (frames `c5e26_pair.png`, `c5e28_pair.png`):
- A Mario with x ≈ 1776-1779 whose body overlaps the block rows 51-56 (feet rows ~49-62) is stopped by the ? block at
  1792-1807. He then slides down the face onto the first Goomba, which walks under the block.
- Ground jumps from x 1740-1750 (dG1 64-73), with any hold, reach x 1776 at k3-k4 with the feet at rows 53-55, exactly in
  the face.
- The two passes either went under the block (jump at x 1772: bonk, then stomp) or over it (from the top of 1792).
- The same trap exists at the ? block at 1744 (c5 e6, c4 e10) and at 1696 (c5 e3, c0 e2).

### 2.4 The x-1985 pair: 2 arrivals, 2 deaths

- **c2 e24** (step-2 play): F2 landing at x 1912 (dG1 63), then R+A+B ×3; died 1953.
- **c5 e3**: section 5.

### 2.5 Random actions beyond x 1560 in call 5

| game | random actions | decisive? |
|---|---|---|
| e3 | U* s198, A* s207 (= greedy), L+B* s230 (in the air), **R+B* s237** (cut the k1 hold of the jump over the x-1800 pair) | contributed to the brick-face hit at 1888 (section 5) |
| e4 | L+A* s208 | no: the greedy action R+A+B also holds A |
| e6 | U* s215, L* s230, L+A+B* s232, down* s238, L* s240, L+A+B* s241 | 5 random actions in the 17 decisions at the ? block face; an unlucky game |
| e28 | R+B* s232 | no: equal to greedy |
| e10, e26 | none | |

## 3. Koopa: is a step-4-style release possible?

### 3.1 Which units see the Koopa (`ko11_koopa_units.py`, `out_ko11_koopa_units.txt`)

66 ground rows in x 1560-1700 with the Koopa ahead. Median pre-activation per dK bin:

| unit | dK 0-30 | 30-50 | 50-70 | 70-90 | 90-130 | max over protected rows |
|---|---|---|---|---|---|---|
| 510 | +0.2 | −15.6 | −37.6 | −61.3 | −69.3 | 19.0 |
| **122** | +1.4 | +4.6 | −2.6 | −23.8 | −30.3 | 31.6 |
| **159** | +17.6 | +10.0 | −13.0 | −36.2 | −38.9 | 16.0 |
| 382 | +15.5 | +9.5 | −22.1 | −39.7 | −36.6 | 13.4 |
| 129 | +2.6 | +4.3 | +1.3 | +4.4 | +9.7 | 25.4 |
| 93 | +6.3 | +5.9 | −1.9 | −3.4 | −2.8 | 31.7 |
| 26 | −7.4 | −6.3 | −13.2 | −11.8 | −3.1 | 34.8 |

- Every unit that responds to the Koopa does so only inside dK ≈ 50.
- Unit 122, the first-Goomba handle, reaches a median of only +4.6 at dK 30-50. At the Koopa its maximum is 15.4 (c5 e10,
  dK 31), against up to 35.9 at the first Goomba.
- 129, 93 and 26 do not track the Koopa.
- The landings that a release could still save are at dK 58-78 (c2 e21, c4 e4). No unit sees the Koopa there.

### 3.2 Thresholded-copy scan (`ko06_scan.py`, `ko12_target_scan.py`; `out_ko06_scan.txt`, `out_ko12_target_scan.txt`)

Values at the 5 Koopa A-held landings (LAND), against the maximum over all 5,766 protected rows of calls 0-5:

| unit | c2 e21 | c4 e4 | c4 e24 | c5 e4 | c5 e10 | protected max |
|---|---|---|---|---|---|---|
| 122 | −4.2 | −17.5 | −18.2 | −4.2 | −1.1 | 31.6 |
| 129 | −6.7 | −1.7 | +2.6 | −6.3 | +1.1 | 25.4 |
| 93 | −1.9 | −5.2 | +4.4 | +1.4 | −2.0 | 31.7 |
| 26 | −10.1 | −19.9 | −13.4 | −10.9 | −11.0 | 34.8 |
| **159** | −13.0 | −23.4 | +10.3 | +7.1 | **+19.6** | 15.96 |
| **382** | −22.1 | −25.4 | +3.9 | −1.8 | **+15.9** | 13.41 |

- **LAND: 1 of 5 rows is coverable** (c5 e10, by 159 at +3.6 or by 382 at +2.5). Every other unit covers none.
- **PRE** (the falling decisions): 0 of 5. Best margin −1.5 (unit 343, only c4 e4's row).
- **NEXT**: 159 covers c5 e4 s210 (dK 22, too late) and c5 e10 s220. 382 covers c5 e10.
- Over all TK rows (28; any A-held ground row in front of the Koopa), per game: 159 rises above the protected maximum only in
  c5 e4 (s210, dK 22) and c5 e10; 382 only in c5 e10.
- For 122 / 129 / 93 / 26, the number of protected rows above each death game's best TK value:

  | unit | c2 e21 | c4 e4 | c4 e24 | c5 e4 | c5 e10 |
  |---|---|---|---|---|---|
  | 122 | 308 | 42 | 283 | 433 | 17 |
  | 129 | 3,874 | 66 | 832 | 4,377 | 115 |
  | 93 | 2,127 | 1,047 | 1,411 | 1,568 | 42 |
  | 26 | 1,392 | 200 | 2,972 | 1,078 | 10 |

### 3.3 The "release, then press" windows do not exist (`ko20_windows.py`, `out_ko20_windows.txt`)

This test does not depend on which unit carries the push. It asks: on the recorded observations (the same approximation step 4
used), is there a capped push that releases at LAND and lets the network's own press win at NEXT?

| death | LAND: a_pref / RB_need | NEXT: a_pref / best A − R+B | h122 at LAND → NEXT | R+B window | A-veto window |
|---|---|---|---|---|---|
| c2 e21 (dK 58) | 6.77 / 7.63 | 3.49 / 3.49 | 0 → 3.2 | empty | empty |
| c4 e4 (dK 78) | 2.80 / 3.77 | 4.28 / 4.28 | 0 → 3.5 | 3.77-4.28 | 2.80-4.28 |
| c4 e24 (dK 44) | 7.92 / 7.92 | 4.90 / 4.96 | 0 → 0 | empty | empty |
| c5 e4 (dK 32) | 3.73 / 5.84 | 3.35 / 9.25 | 0 → 0 | 5.84-9.25 (jump at dK 22: too late) | empty |
| c5 e10 (dK 32) | 1.44 / 12.84 | 1.74 / 13.73 | 0 → 0.7 | 12.84-13.73 | 1.44-1.74 |

- At the first Goomba, step 3's 122→A vote raises the A-preference by 3-5 per decision after the landing (landing report).
  That rise is what lets a capped push release once and then lose.
- At the Koopa that vote is 0 at every landing (h122 = 0). It reaches 2-6 only from dK 65 inward (c4 e4: 2.1 / 3.7 / 5.6 at
  dK 65 / 50 / 36).
- The A-preference falls after the landing in 3 of 5 deaths. The only useful windows (c4 e4, c5 e10) do not overlap in
  either form. c5 e4's R+B-form window would start the jump at dK 22.
- c5 e10 also shows that an R+B push is the wrong release here: R+B means running into the Koopa, so RB_need is 9-24 on
  those rows.

### 3.4 Unit 159, the one partial handle (`ko07_unit_rows.py 159`, `ko13_cells.py`, `ko18_whatif159.py`)

- **It is a whole-scene unit, not a Koopa detector.**
  - Its cell decomposition at the Koopa (`out_ko13_u159.txt`) spreads over the screen: the left hill cell (4,0) +2.5-3.2,
    the top-right cells, the row-5 cells.
  - In c4 e4, at dK 36 and 21 with Mario at full speed, it is −7.7 and −2.5 (cells (3,4), (3,5), (4,5) at −3.2 … −3.3).
  - Elsewhere it is high only in RUN1 at x 408-435, before pipe 1: up to 17.32 on an airborne row, and 15.96 on a pipe-1
    take-off (c0/c1 e5 s72).
- **What-if** (no file built; exact from the cache): ramp T1 17.5, T2 19.5, cap 3.0 as an A veto (or 13.0 on R+B).
  - Active on 10 recorded rows, all in the Koopa zone.
  - It changes 2 decisions (veto form: c5 e10 s219 and s230, L+A+B → L+B). The R+B form changes 4 (c5 e10 s219, s231, s234 and
    c5 e4 s210).
  - So it reaches exactly one game. Its margin above every recorded row outside the Koopa zone is 0.18 (17.32 at x 416, the
    pipe-1 approach).
- **Not built**, because the separation is not clean:
  - it covers 1 of 5 deaths;
  - it is a fit to c5 e10's slow "stand with A held" variant;
  - its margin against the pipe-1 rows is 0.2;
  - the unit's response depends on the scene, not on the Koopa distance.

### 3.5 Other Koopa ideas checked

- **Falling release (PRE)**: no unit (3.2). As the landing report found, the network has no falling signal.
- **Avoid the bonk** (no take-off under the bricks):
  - unit 189 ("overhead brick row") would carry it, but it is above 20 in 50 of 53 pit-2 run-up rows (step 2), where an A veto
    would stop the pit-2 jumps;
  - the bonks depend on pixel-level take-off x and speed (c2 e24 at 1608 / dx 11 passed, c5 e4 at 1607 / dx 8 bonked).
- **Left veto at the Koopa take-offs**:
  - 6 L+A take-offs or presses in the zone (c2 e24, c5 e6, c5 e26 passed; c4 e4, c5 e4, c5 e10 died);
  - no zone-specific unit, and too few cases to say that Left is the cause.
- **The early hops** (c2 e21, c4 e24 at dK 114-115): ordinary take-off mechanics (far report section 3.1). No call-5 case.

## 4. The x-1800 pair: same question

- **Which units see the pair?** (`ko19_pair_units.py`, `out_ko19_pair_units.txt`; 30 ground rows at x 1690-1800 with a
  Goomba ahead.)
  - 122 is flat: medians −21.9 / −22.4 / −23.5 / −21.0 / −22.7 for dG1 0-30 / 30-50 / 50-70 / 70-90 / 90-130.
  - 129, 93, 26 and 189 do not track dG1 either.
  - The best "rising" units (397, 298) stay below −25 in every bin.
  - The pair walks in front of the small hill (the 768-px repeat of the first-Goomba background) and under the ? blocks.
    Unit 122 is silent at the x-1985 pair too (c5 e3: −13 … −30).
- **Release form** (`ko10_pair_scan.py`, `out_ko10_pair_scan.txt`):
  - only 6 A-held ground rows exist in front of the pair: c0 e2 ×4 (base network), c5 e6 s230 (random L* at that landing),
    c5 e28 s224 (unit 1 released A at the next decision);
  - best margin against all protected rows: −5.5 (unit 20).
- **Delay form** (stop the fatal ground take-offs c5 e26 s260 and c5 e28 s227, but keep c2 e24 s352, c5 e3 s220 and every
  other take-off):
  - best margin −12.4 (unit 486), with 998 protected rows above the target minimum;
  - even with a unit, 2 target rows would be a fit.
- **Verdict.** No handle. The deaths come from the jump timing against the ? block faces and from the block-top routes, not
  from A-held landings.

## 5. Game 3's death at 1965 (`img/c5e3_qblk.png`, `img/c5e3_end.png`)

1. s235 Mario stands on top of the ? block at 1792. s236 R+A (+7.15) jumps from it over the x-1800 pair. **s237 random R+B***
   (greedy R+A +2.78) releases A at k1, so the jump is lower.
2. s241-242 L+A braking in the air. s243-244 he runs into the **left face of the mid-height brick at 1888** (x 1873, feet
   58-65, dx 0).
3. s244 R+A+B while falling (+0.52): **F2**. s245 A-held landing at x 1874, dG1 95. s245-246 R+A+B (+8.17, +3.07), no jump.
   s247-248 R+B (release).
4. s249 R+A+B jump at x 1896, dG1 69 (+5.55). **s250 R+B (−1.73): k1 release**, a short hop. s251 R+A re-press in the air (no
   effect).
5. s254 the hop comes down onto the first Goomba of the x-1985 pair (dG1 −4 / +18). Died at 1965.

**Cause:** a random cut (s237), then the network's own F2 (s244) and k1 release (s250). The k1 release is a common far-level
habit (c2 e21, c4 e24, c5 e26, c5 e28, c5 e3). It saved c5 e26 and c5 e28 at the Koopa (stomps) and killed c5 e3 here. No
handle: rising and falling are not encoded (landing report).

## 6. The step 1-4 edits beyond the pair (`ko14_edits_far.py`, `out_ko14_edits_far.txt`)

Rows where removing one edit's contribution changes try4's greedy action ("decides"), x ≥ 1424, calls 0-5:

| edit | decides (x ≥ 1424) | where, beyond the pair |
|---|---|---|
| unit 1 (step 2, 189 → R+B) | 14 | ? block zone, under the overhead blocks. c5 e28 s225 (A-held landing released) and s226 (**take-off at x 1730, dG1 83, delayed one decision**; the jump at x 1740 then met the face of the ? block at 1792). c5 e6 s237 (A → R+B in the air, A already released), c5 e6 s238 / s247, c5 e3 s225-226, c5 e26 s265 (non-A → R+B): no jump effect. The s226 counterfactual (a jump from x 1730) is unknown |
| P1 (step 3, 122 → A) | 83 (mostly the post-pit-2 pair) | c5 e10 s223-231 and c5 e4 s211: L+A / R+A → A with A already held. Direction only; no jump effect |
| unit 10 (step 2/3, 139 → R+B) | 3 | c5 e3 s189-190 at x 1490 (pair zone): A → R+B while falling onto the brick at 1504. This **prevented an F2 press**, and c5 e3 then jumped from the brick top and became the best game. s192: k1 release of that brick-top hop (harmless). Also fired at c5 e28 s232-234 (x 1778-1780), not decisive |
| units 5/6 (step 4 ramp) | 2 | the post-pit-2 pair: section 7 |
| units 0, 2, 4, 7, 12, E1 | 0 | |

## 7. Cross-area note: step 4's ramp at the post-pit-2 pair (`ko16_g1r_pair.py`, `out_ko16_g1r_pair.txt`, `img/c5e1_pair.png`)

| row | state | try4 | without units 5/6 | result |
|---|---|---|---|---|
| **c5 e1 s151** x 1507 | can jump, A released, dG1 20 / 45, pre122 24.1 | R+B (push 11.5) | **A, a_pref +5.30** | died at 1515 next decision |
| c5 e5 s164 x 1511 | A held, dG1 20, pre122 26.4 | R+B | A (held) | the intended release |
| c5 e5 s165 x 1512 | can jump, pre122 22.0 | R+B | R+B (a_pref −0.53 even without units 5/6/10) | died at 1516 |

- **Game 1.** After L / L+A braking over pit 2 (s145-147), game 1 landed with A held at x 1491 (dG1 45). It released by itself
  (s149-150, a_pref −0.98 / −0.37), and at s151 wanted to jump. The ramp blocked that one jump.
- **How likely the blocked jump was to survive.** The pairs report saw a take-off at dc1 20 (c4 e3) clear both Goombas; this
  one was slower (dx 6). So the ramp **plausibly cost game 1**, which died one decision later at 1515. The outcome of the
  jump is unknown.
- **This is the risk step 4 listed and had not observed.** pre122 at the pair reached 24.1-26.4 in call 5. Outside the first
  Goomba (x 200-330), calls 0-4 never exceeded 16.22 (`ko21_checks.py`).
- **No threshold can fix it.** The range overlaps the first-Goomba A-held landings (20.6-24.3). The cap cannot go below 5.3,
  because the first-Goomba landings need 6.3-10.4.
- **The ramp's first-Goomba benefit is real.** Call-5 games 0, 8 and 27 released at x 271-275, pressed one decision later
  (unit 6 lets the press through), and reached 699 / 681 / 1409.
- This belongs to the pairs / landing areas. I report it, but I did not work on it.

## 8. Luck versus flaw, and the stakes

- **Koopa: systematic.**
  - 5 of 5 deaths are F2; in 4 of them a bonk on the bricks at 1600-1631 (slow take-offs at x 1605-1607, or early hops) put
    Mario on the ground at dK 32-58 with A held.
  - No random action decided any of them (c5 e4's random L+A* equals the greedy choice in A).
  - On-policy rate: 4 of 11 arrivals (calls 4-5).
  - Not fixable with trained units (section 3).
- **x-1800 pair: a geometry trap for this policy.**
  - The network's ground take-offs at dG1 64-73 (x 1740-1750) and its block-top routes lead into the ? block faces.
  - 6 of 7 on-policy arrivals died: 4 at the face of 1792, 1 high-block fall, 1 random-heavy trap at the face of 1744.
  - The only passes went under the block (c2 e24) or over it (c5 e3).
  - Partly luck (which route Mario takes after the Koopa), but no handle.
- **x-1985 pair**: F2 plus a k1 release (2 of 2). c5 e3 was started by a random cut.
- **Stakes** (call 5):
  - Rescuing both Koopa deaths to about x 1780 (where 6 of 7 die) gains about +254 px, **+8.5 per call**.
  - Rescuing the 3 x-1800 deaths to about x 1960 (the x-1985 pair killed 2 of 2) gains about +560 px, **+19 per call**.
  - Both together, with the rescued Koopa games also passing the x-1800 pair (+360), give about +1,170 px: **at most about
    +39 per call**. That matches the far report's +34 for call 4.
  - These grow only if upstream steps send more games here.

## 9. Recommendations for the lead

1. **Do not spend a step beyond the pair.**
   - The Koopa F2 needs a release whose size would have to be both below and above the network's A-preference (section 3.3),
     on a unit that does not see the Koopa at the landing distances (section 3.1).
   - The x-1800 pair has no Goomba-distance unit at all (section 4).
2. **Look at the step-4 ramp's pair misfire** (section 7) together with the pairs area. It is the only call-5 effect of my
   scans that touches a step.
   - With the rules as they are, it cannot be removed without losing the first-Goomba releases.
   - Weigh about +60 per call at the first Goomba (games 0, 8, 27 of call 5) against the occasional blocked pair take-off.
3. **If a future step changes unit 189's copy (unit 1)** or adds R+B pushes in x 1700-1800, re-check c5 e28 s225-226.
   - Unit 1 already delays take-offs by a decision under the ? blocks there, and the outcome of the face geometry depends on
     that timing.
4. **If a general F2 fix ever appears**, it should be judged at the Koopa by c4 e4 s198 and c2 e21 s218 (the only landings
   with time to jump after a release) and by c5 e10 s219-231 (any release, then a press).
   - For the x-1800 pair it changes little.

## 10. Scripts, outputs and pictures

Run as `cd <packet> && <python> -B work/analysis/koopa/NAME.py ARGS`. `kolib.py` sets
`sys.dont_write_bytecode`, so importing the far / pairs modules writes no files anywhere.

| script | purpose | output |
|---|---|---|
| `kolib.py` | loaders, zones, `koopa_goombas` (far f05 + pairs/goomba.py), helpers | |
| `ko01_cache.py` | exact try4 cache for calls 0-5, with exactness checks (vs util.qh, vs the call-5 recording) and a check that units 11 and 13 are dead | `cache4_00N.npz` (stdout: checks) |
| `ko02_overview.py CALL.. [--xlo X]` | every far-game decision: try4 greedy, a_pref, gap, feet, A held, pre 122/129/93/26, dK, dG, copy units | `out_ko02_c5.txt`, `out_ko02_c5_from1380.txt` |
| `ko03_frames.py CALL EP FROM TO NAME [COLS SCALE R0 C0 C1]` | labelled frame sheets | `img/*.png` |
| `ko04_tracks.py` | Koopa / Goomba tracks of the 14 far games | `tracks.npz`, `out_ko04_tracks.txt` |
| `ko05_sets.py` | row sets TK / TOFF / K13 with try4 decisions | `sets.npz` (58 MB; rebuild in ~20 s) |
| `ko06_scan.py` | thresholded-copy scan, per death game, against all protected rows and the Koopa-zone ones | `out_ko06_scan.txt` |
| `ko07_unit_rows.py U [N]` | where a unit is high (TK, top TOFF / K13, outside the zone, zone summary) | `out_ko07_u159.txt` |
| `ko08_kzone.py [U..]` | all Koopa-zone rows with unit values | `out_ko08_kzone.txt` |
| `ko09_pairzone.py [--x A B] [U..]` | all rows at x 1690-1800 with unit values | `out_ko09_pairzone.txt` |
| `ko10_pair_scan.py` | x-1800 pair: delay-form and release-form scans | `out_ko10_pair_scan.txt` |
| `ko11_koopa_units.py` | unit medians per dK bin (who sees the Koopa) | `out_ko11_koopa_units.txt` |
| `ko12_target_scan.py` | LAND / PRE / NEXT scans for the 5 Koopa deaths | `out_ko12_target_scan.txt` |
| `ko13_cells.py U C:E:S..` | 7×7 cell decomposition of a unit | `out_ko13_u159.txt` |
| `ko14_edits_far.py [XLO]` | where the step 1-4 edits decide | `out_ko14_edits_far.txt` (x ≥ 1424), `out_ko14_edits_all.txt` (all x) |
| `ko15_dump.py CALL EP FROM TO` | one game's decisions with pre122 and the units-5/6 push | stdout (used for c5 e1, c5 e5) |
| `ko16_g1r_pair.py` | step-4 ramp firing outside the first Goomba; Q with and without units 5/6/10 | `out_ko16_g1r_pair.txt` |
| `ko17_events.py` | jumps, holds, landings, blocked rows and random actions of the 14 far games | `out_ko17_events.txt` |
| `ko18_whatif159.py T1 T2 V P` | what-if footprint of a unit-159 ramp (no file) | `out_ko18_whatif159.txt` |
| `ko19_pair_units.py` | unit medians per dG1 bin at the x-1800 pair | `out_ko19_pair_units.txt` |
| `ko20_windows.py` | release-then-press windows at the 5 Koopa deaths | `out_ko20_windows.txt` |
| `ko21_checks.py` | fact checks: size of the protected set; the largest pre122 outside the first Goomba, per call | stdout |

**Pictures checked** (`img/`):

| file | content |
|---|---|
| `c5e10_koopa.png`, `c5e10_zoom.png` | c5 e10: L+A take-off at 1605, bonk on the star brick (used block, then the Starman), A-held landing at 1643, 16 decisions standing or retreating with A held while the Koopa closes, contact at 1622 |
| `c5e4_koopa.png`, `c5e4_zoom.png` | c5 e4: fall into the brick face at 1586, slow restart, L+A take-off at 1607, bonk on the star brick (s207), A-held landing at 1641 (dK 32), Koopa contact |
| `c5e26_koopa.png` | c5 e26: L+A take-off at 1614, k1 release, stomp on the Koopa (shell at s254) |
| `c5e26_pair.png`, `c5e28_pair.png` | ground jumps at x 1750 / 1740 into the left face of the ? block at 1792 (x 1778), sliding down onto the first Goomba |
| `c5e6_end.png` | c5 e6: high pass over the Koopa, trapped at the left face of the ? block at 1744, random actions, no jump at dG1 28 / 19 |
| `c5e3_qblk.png`, `c5e3_end.png` | c5 e3: climbing the ? blocks, jump from the top of 1792 over the pair, random cut, brick face at 1888, F2 landing at 1874, k1-released hop onto the x-1985 pair |
| `c5e1_pair.png` | c5 e1 at the post-pit-2 pair: braking over pit 2, A-held landing at 1491, the blocked jump at 1507 (section 7) |
