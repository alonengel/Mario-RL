# The far level (x > 1560): what kills Mario beyond the post-pit-2 Goomba pair, and is it fixable?

Area: `work/analysis/far/`. Data: `log/calls/000`-`004` (traces, results), the state tables `state_000`-`004.npz`, and exact
offline forward passes of the step-3 network (`work/try3.npz`) on every recorded observation of calls 0-4 (`f06_cache.py`).
`mario_tool.py` was never run. Nothing was trained, fitted or searched. Every file I wrote is in this folder. Section 10
lists the scripts, outputs and pictures.

Notation:
- `dK`: centre distance from Mario (x + 8) to the Koopa. `dG1`/`dG2`: the same for the first/second Goomba of a pair.
- `a_pref`: best A action minus best non-A action (step 3).
- `F2`: A pressed in the last falling decision, so Mario lands with A held. On the ground the network keeps choosing A
  actions, and a held A starts no jump.
- `k0`, `k1`, ...: the take-off decision and the decisions after it.

## 0. Short answer

1. **Who gets there.** 8 games crossed x 1560 in calls 0-4: c0 e2; c2 e21 and e24; c4 e3, e4, e10, e18 and e24. Calls 1 and 3
   had none.
   - Only the 5 call-4 games were played by step 3.
   - The other 3 leave step 3's path at the post-pit-2 pair, because step 3 chooses A there. So their far parts show what
     the network does in those states, not what step 3 would do in those games.
2. **What kills them (8 deaths).**

   | hazard | arrivals | passes | deaths | how the deaths happened |
   |---|---|---|---|---|
   | Koopa (walks left from about x 1705) | 8 | 5 (all with A released at the take-off) | **3: c2 e21 1659, c4 e24 1673, c4 e4 1674** | **all F2**: Mario landed 44-78 px in front of the Koopa with A held, then pressed R+A+B 3-5 times on the ground (a_pref +2.8 … +7.9) without a jump |
   | Goomba pair at x about 1830 / 1850 (under the ? block at 1792) | 5 | 1 (c2 e24: ground jump at dG1 38, bonk, stomp) | **4: c4 e18 1782, c0 e2 1792, c4 e3 1794, c4 e10 1794** | c0 e2: **F2** (A-held landing at dG1 87, then R+A+B ×4). c4 e3, e10, e18: the "? block route" (below) |
   | Goomba pair at x about 1985 / 2007 | 1 | 0 | **1: c2 e24 1953** | **F2** (A-held landing at dG1 63, then R+A+B ×3) |

   - **F2 causes 5 of the 8 deaths.**
   - The other 3 deaths follow the same "? block route":
     - Mario jumps onto the mid-height ? blocks at 1696 and 1744, with coin-flip jumps from their tops (a_pref +0.10, +0.15).
     - The left face of the ? block at 1792 stops him at x 1778-1779 at mid height, or he drops from the high ? block.
     - He comes down at x 1779-1783 in the air, 7-14 decisions after the pair appeared, so its first Goomba is only
       9-23 px ahead and he cannot take a jump at the right distance.
   - **No random action decided any of the 8 deaths.**
3. **Step 3's unit-122 → A vote.**
   - **It is why 5 games got here.** In call 4 it decided the A presses at the post-pit-2 pair in all 6 arrivals: 5
     take-offs, plus e24's presses that landed Mario on the pair (a stomp). 5 crossed and 1 (e17, late jump at x 1522)
     died.
   - **Beyond x 1560 it changed no decision of call 4.** Unit 122 is silent at the x-1800 pair (Mario is in the air, and the
     pair walks in front of the small hill). It sees the Koopa only on the ground at dK ≤ about 65. In the passes Mario
     had already taken off by then. In the deaths A was already held.
   - It did not cause any far F2 press: h122 = 0 at all 5 decisive falling decisions.
   - On call 2's recording it would add A at three rows right after c2 e24's stomp at the x-1800 pair. That probably does
     no harm.
4. **Is any of it fixable by a principled edit? Not by a far-specific one.**
   - No live unit, and no thresholded copy of one, is higher at the 5 far A-held landings, or at the decision before them,
     than at the recorded jump starts and holds:
     - best margin over all calls: −18.0 at the landings, −17.7 at the falling decisions;
     - best margin within the far rows alone: −10.0 at the landings, −8.6 at the falling decisions (`f08_scan.py`).
   - No Mario-cell block of any unit separates them either: best −4.25 (`f09_cells.py`). Unit 139's G1 landing signal does
     not exist here: pre139 is −10.9 … −24.6 at the far A-held landings.
   - A release keyed on unit 122's late Koopa response cannot produce "release, then press". At c4 e4 it would need
     w > 0.652 and w < 0.649 on the same unit.
   - The two landing-area candidates (`cand_L139M`, `cand_G1R`, files of 10:49) change 0 decisions beyond x 1560. They also
     leave all 54 far pivots unchanged (`xcheck_landing_*.txt`).
   - **So I built no candidate file.** Section 7 says what a fix would have to do.
5. **What a general F2 fix would buy here** (geometry model, section 6).
   - With A released in the last falling decision, the network would have jumped at the landing (it pressed R+A+B there in
     5 of 5 cases). The model predicts survival for c4 e4, c2 e21 and c2 e24. c4 e24 and c0 e2 run into a ? block first,
     so their outcome is unknown.
   - A release *at* the landing (jump one decision later) still rescues c4 e4, c2 e21 and c2 e24. c4 e24 is then too late.
   - Stakes are small today: about +4 per call per rescued Koopa game. Survivors then meet the x-1800 pair, where 4 of 5
     arrivals died.
6. **Risk note.**
   - Unit 10 (step 2's first-Goomba release, R+B +10 per unit since step 3) fired once in the far level: c4 e10 s241,
     x 1782, pre139 15.8, push +38 on R+B. This is above the critic's recorded maximum outside the first Goomba (11.80).
   - The ? blocks at 1696-1807 sit in the same upper-right cells that give unit 139 its scene baseline.
   - It did not change the decision there (R+B also without it).
   - Step 2's unit 1 decides 4 far rows in call 4, none of them outcome-relevant.
7. **Verdict.**
   - The far level is the general F2 flaw plus a chaotic ? block area.
   - I do not recommend spending a step here. The lever is a general landing fix: section 7 gives the numbers it must meet
     here.

## 1. Data, method and checks

- **Cache** (`f06_cache.py` → `cache3_00N.npz`): for all valid rows of calls 0-4 it stores the step-3 pre-activations of all
  512 units and Q. It also keeps the conv features of the rows with x ≥ 1380.
  - Checks: max |Q − util.qh| ≤ 2.3e-5 in every call.
  - Against the call-4 recording (played by try3): max |dQ| 4.6e-5, argmax agreement 100 %.
- **Panorama** (`f03_panorama.py`): built from all pictures of calls 0-4 with camera ≥ 1300 (377 pictures). It uses the
  state-table cameras and the two-pass outlier-rejecting `Panorama` of `state/camlib.py`, with Mario's level-x window
  excluded.
  - Coverage per level x:

    | x | 1556-1619 | 1684-1747 | 1812-1875 | 1876-1939 | > 2000 |
    |---|---|---|---|---|---|
    | pictures covering it | 221-284 | 123-168 | 39-85 | 13-39 | ≤ 9 |

  - Extents (`f04_layout.py`) fall on the 16-px block grid: bricks measure, for example, 1600-1632 and 1936-1984. The
    flashing ? blocks measure narrower (9-13 px), because their mean is close to the sky, and are snapped to the grid.
    They agree with the late report's table where the two overlap.
- **Moving objects.**
  - `f05_objects.py` finds blobs where |picture − panorama| > 18 or 30, with Mario's box and the ? blocks masked.
    - The Koopa is a 13-16 px wide blob in picture rows 65-72 that moves steadily. It is reliable.
    - In front of the big hill (x 1545-1607) the panorama is contaminated by hill-coloured residue, so I do not use my
      pair distances in x 1424-1560. That zone is covered by the pairs report.
  - At the x-1800 and x-1984 pairs, `f14_pair1800.py` compares my blobs with the pairs area's ground-Goomba detector
    (`pairs/goomba.py`). They agree within ±2 px on every row where both see the Goomba.
- **Edited units in the far level** (`f13_copy_far.py`): for every copy unit, the 122 vote and E1, the rows where removing the
  unit's push changes the step-3 argmax.
- **State tables** beyond x 1300 are less reliable (state README). Every death below was also read from the pictures
  (section 10).

## 2. Level map beyond x 1560 (level x in screen px; picture rows of the 84×84 picture)

Mid-height blocks occupy picture rows 51-56; standing on one gives feet row 49-50. High blocks occupy rows 28-33. The ground
top is at row 72.8. Picture: `img/far_map.png`, with the panorama, labels, where each enemy is first seen, and the death
positions. The zooms are `img/panoz_1550_1850.png` and `img/panoz_1850_2075.png`.

| level x | object | evidence |
|---|---|---|
| 1424 - ≥ 2074 | continuous ground, no pit | panorama rows 74-83 |
| 1552-1607 | big hill (background); the post-pit-2 pair walks in front of it | |
| **1600-1615, 1616-1631** | **2 mid-height bricks**; the right one gives a Starman | c4 e24 bumped it from below at s340: it turned into a used block and an object came out at s341 (`img/c4e24_bonk.png`); c2 e21 bonked the pair at s215-216 |
| **1696-1711** | **? block, mid height** | c0 e2 ran into its left face at s403 (dx +3); c4 e3 and e18 landed on its top |
| 1728-1775 | bush (background) | |
| **1744-1759** | **? block mid height + ? block high** | c4 e10 ran into the mid block's left face at s228 (dx +1) and climbed on top; c4 e3 hit the high block from below at s249 |
| **1792-1807** | **? block, mid height** (coin) | c2 e24 bumped it at s354, coin out at s355-358; its left face stopped c4 e10 (s238, x 1779) and c4 e18 (s226, x 1778) |
| 1792-1830 | small hill (background); the x-1800 pair walks in front of it | |
| 1888-1903 | brick, mid height | bumped by c2 e24 at s362 |
| 1920-1935 | bush (background) | |
| 1936-1983 | 3 high bricks | |
| ≥ 2048 / ≥ 2064 | a high block group and a mid-height block, only partly seen (≤ 2 pictures) | `img/c2e24_right.png` |

**Enemies** (`f10_enemies.py`, `f14_pair1800.py`; `out_f10_enemies.txt`, `out_f14_pair1800.txt`)

| enemy | first seen | movement | distance as a function of Mario's x |
|---|---|---|---|
| **Koopa** (24 px tall, picture rows 65-72) | at the right screen edge, x 1697-1716, when the camera reaches **1451-1463** (Mario at x 1569-1590), 8 of 8 games | walks left **2.47-2.66 px/decision** (end-point speeds of the 8 tracks); never turned | at full speed **dK ≈ 77-79 at Mario x 1615**, closing 14.6 px per decision. Example (c4 e4): dK 121 at 1580, 92 at 1604, 78 at 1615, 65 at 1626, 50 at 1638. Stomped once (c4 e10 s220): it became a still shell at x 1673-1691 |
| **Goomba pair at x 1800** | centres **1827-1832** and about 22 px behind (1845-1850), when the camera reaches **1576-1589** (Mario at 1706-1714), 5 of 5 | left about 2.4 px/decision; walks under the ? block at 1792, in front of the small hill | ground arrival at full speed: dG1 48-51 at Mario x 1760 (c0 e2 s415, c2 e24 s351), 38 at 1772 |
| **Goomba pair at x 1985** | centres 1985-1990 / 2005-2012 at camera 1745-1757 (Mario 1868-1880) | left about 2.4 px/decision | dG1 63 at Mario x 1912 (c2 e24) |
| Goomba at x 2054 | camera 1807-1818 | | |

The Goomba timing is fixed, as at the post-pit-2 pair. Both pairs spawn with the camera, so their distance at a given Mario x
depends only on how fast Mario got there.

## 3. Every arrival beyond x 1560 (calls 0-4)

Sources:
- `out_f07_arrivals.txt`: every decision from x 1424. Columns: recorded action, step-3 and step-2 greedy, a_pref, Q gap,
  feet row, A held, h122 and whether the 122 vote decided the row, copy units, pre139, ground objects.
- `out_f01_overview.txt`: the recorded Q (the playing network's).
- `out_f10_enemies.txt` / `out_f14_pair1800.txt`: distances.
- `out_f16_need.txt`: push sizes.

The pictures are listed in section 10.

### 3.1 Koopa deaths: all F2

| game | how Mario got there | decisive decisions (step 3: action, a_pref, gap) | landing | on the ground after | end |
|---|---|---|---|---|---|
| **c4 e4** (step 3) | 122-vote jump over the post-pit-2 pair at x 1496 (A ×4); falling from apex feet 46 | s197 x 1604, feet 66 falling: **L+A, a_pref +0.50** (L+A over A 0.34, over noop 0.50), h122 0 | s198 x 1615, **dK 78**, A held | R+A+B ×5 (a_pref +2.80, +4.28, +3.98, +6.10, +5.71) | died 1674 (dK 21 at s202) |
| **c4 e24** (step 3) | 122-vote A presses onto the pair (stomp at s331-333). Then an **early hop at x 1585 (dK 115)**: R+A+B +4.22 on the 2nd ground decision; **k1 release** s338 (R+B −1.99); **re-press** s339 L+A +0.90; head **bonk on the star brick** (s340); s341 R+A+B falling at feet 66: **+3.73** | as left | s342 x 1643, **dK 44**, A held | R+A+B ×3 (+7.92, +4.90, +5.72) | died 1673 |
| **c2 e21** (step-2 play) | landed 1569 with A released. **Early hop at x 1579 (dK 114)**: R+A+B **+10.09**; **k1 release** s213 (noop −1.45); re-press s215 L+A +0.27 (head bonk on the bricks); release s216; s217 R+A+B falling at feet 66: **+5.41** | as left | s218 x 1619, **dK 58** (Mario slowed to 8 px/decision), A held | R+A+B ×3 (+6.77, +3.49, +2.96), A | died 1659 |

- **What the passing games did.** All 5 passes took off from the ground with A released at x 1608-1626, dK 66-88:
  - c0 e2 1610 (dK 80), R+A+B +1.43;
  - c2 e24 1608 (88), L+A +0.63;
  - c4 e3 1624 (68), +2.70;
  - c4 e10 1626 (66), +0.71, then a stomp;
  - c4 e18 1619 (77), +5.10.

  The take-off comes 1-3 ground decisions after the landing, never on the landing frame.
- **The early hops.** Both are the usual take-off mechanism: the R+A+B vetoes of 447, 339, 37, 20 and 230 relax between
  one decision and the next (`f11_decomp.py`; c2 e21 s211 → s212 moves R+A+B − R+B by +15.8, 447 alone +7.1). No unit is
  specific to it. A hop from 1579-1585 either bonks the bricks at 1600-1631 or, released at k1, comes down at 1619-1643
  in front of the Koopa.
- **Q.** qmax falls from about 90 to 72-84 in the last decisions. The network registers the danger, and its answer is a
  jump it cannot make.

### 3.2 Pair deaths

| game | path | decisive decisions | end |
|---|---|---|---|
| **c0 e2** (base play) | Koopa passed by the jump at 1610; ran into the left face of the ? block at 1696 (s403); a random R+A+B at s406 (= greedy R+A+B) | s410 / s411 R+A+B while falling (+2.63 / **+1.20**) → landing s412 at x 1727 with A held, **dG1 87** → R+A+B ×4 (+1.57, +0.63, +0.20, +1.04) → L (−0.02) → R+B | **F2**; died 1792 (dG1 +17) |
| **c2 e24** (step-2 play) | passed the x-1800 pair: ground jump at x 1772 (dG1 38, R+A+B +1.55), k1 release, bonk of the ? block at 1792 (coin), stomp on the pair (s356); then bonked the brick at 1888 | s363 R+A while falling (**+1.62**) → landing s364 at x 1912 with A held, **dG1 63** → R+A+B ×3 (+2.89, +1.91, +1.38) → R+B | **F2**; died 1953 |
| **c4 e3** (step 3) | Koopa jump at 1624 (hold 3) → landed on top of the ? block at 1696 → **jumped from its top, A +0.10** (gap 0.10 over noop) → rose to the high ? block at 1744 and hit it (s249) → fell from feet 36 | s252 L+A +0.59 while falling (no effect on the outcome) | came down at x 1783-1794 onto the first Goomba's side (dG1 +23 at s253, feet 64); died 1794 |
| **c4 e10** (step 3) | Koopa jump at 1626, k2 release, re-press A, A (+0.35, +0.24) → **stomped the Koopa** (s220) → landed 1701 → jump at 1709 (+5.53) → ran into the left face of the mid ? block at 1744 (s228) and climbed on it → jumped up from it → **stopped by the left face of the ? block at 1792** at x 1779 (s238, dx 0) | fell at x 1779-1780 onto the first Goomba (stomp at s240, dG1 +9) with R+B (a_pref −5.6, −5.7) → low bounce (s241 R+B, a_pref −43.3: unit 10 fired, see section 4) → landed in front of the second Goomba | died 1794 (dG2 +16) |
| **c4 e18** (step 3) | Koopa jump at 1619 (hold 4) → landed on top of the ? block at 1696 (s215) → **jumped from its top, R+A+B +0.15** (gap 0.15 over R+B), k1 release, re-press → came down on top of the mid ? block at 1744 (s223) → jumped from it (R+A +0.99) → **stopped by the left face of the ? block at 1792** at x 1778 (s226) | fell straight down at x 1779-1781 | landed beside the first Goomba (dG1 +12 at s228); died 1782 |

**The "? block route" (c4 e3, e10, e18).**
- The pair appears at about x 1830 when the camera reaches 1580-1583 (Mario at about x 1710). All three Marios reached
  x 1778-1783 in the air 7-14 decisions later (c4 e3 7, c4 e18 11, c4 e10 14). In that time the pair walks 17-34 px, so
  the first Goomba was 9-23 px ahead when Mario came down.
- They were in the air there because the left face of the ? block at 1792 stopped them at mid height (c4 e10 at x 1779,
  c4 e18 at 1778), or because they were falling from the high ? block (c4 e3). From there no jump at a clearing distance
  is possible.
- A Mario running on the ground meets the pair at x 1760-1772 with dG1 38-51. The one recorded ground arrival with A
  released (c2 e24) jumped there by itself at dG1 38 and survived (bonk, then stomp).
- The decisive choices on this route are coin flips: jumps from the block tops with a_pref +0.10, +0.15 and +0.99, and
  holds of 2-4 at the Koopa jump.

### 3.3 Random actions

| game | random action | effect |
|---|---|---|
| c0 e2 | s393 R+A* at the landing at 1574 | A held one decision; the network released it at s394 anyway |
| c0 e2 | s406 R+A+B* | the same as the greedy action |
| c4 e3 | s230 L+B* | k2 release of the pair jump: changed the landing point (re-roll) |
| c4 e3 | s237 R+B* | the same as the greedy action |
| c4 e18 | s204 L+B* | in the descent, dx 11 → 10 (re-roll) |
| c4 e18 | s214 R+A* | the same as the greedy action |

- c4 e4, e10 and e24 had no random action beyond x 1560.
- **No death beyond x 1560 is directly caused by a random action.** Two games were re-rolled by one.

## 4. What the edits do in the far level (`f13_copy_far.py`, `replay_step3_vs_step2.txt`)

**Step 3 against step 2** (`f30_far_replay.py work/try3.npz work/try2.npz`)

- **Call 4: no changed decision beyond x 1560.** The Koopa, ? block and x-1800 pair zones have 0 changes.
- **Call 2's recording: 3 changes at x 1820-1844.** They are c2 e24 s356-358, right after the stomp on the x-1800 pair:
  noop → A, R+A → A, noop → A, so A is held through the bounce.
- One step-2 copy pivot changes: the unit-2 (T3) row at x 1844, noop → A.

**Unit-122 A vote** (+0.6 per unit of h122)

- **Where it decided in call 4:** 16 rows, all at x 1496-1532, the post-pit-2 pair.
  - Take-offs (dc1 from `f17_pair_pit2.py`):

    | game | step | x | dc1 | outcome |
    |---|---|---|---|---|
    | e4 | s188 | 1496 | 44 | crossed |
    | e10 | s204 | 1503 | 35 | crossed |
    | e18 | s198 | 1507 | 28 | crossed |
    | e3 | s228 | 1516 | 20 | crossed |
    | e17 | s164 | 1522 | 17 | too late, died at 1527 |
  - Holds of those jumps.
  - e24 s330-332: A while falling onto the pair and on the ground; that landing was a stomp.
- 5 of the 6 call-4 arrivals at that pair crossed. Those 5 are exactly the 5 far games of call 4.
- **Response to the Koopa** (only on the ground, only at short range):

  | game | h122 at the Koopa |
  |---|---|
  | c4 e4 (A already held) | 3.5 / 6.1 / 9.4 / 13.9 at dK 65 / 50 / 36 / 21 |
  | c2 e21 | 3.2 at dK 48, then 0 |
  | c4 e24 | 0 at dK 44 and 32, 4.1 at dK 16 |
  | all 5 passes | 0 (the take-off at dK 66-88 came first) |

- **The x-1800 pair:** 0 in every call-4 game, where Mario was in the air or on the blocks. Also 0 during c0 e2's ground
  run from dG1 87 to 35.
- **Hurt?** h122 = 0 at all 5 decisive F2 presses beyond x 1560. In call 4 the vote changed nothing there.

**Other edited units**

- **Unit 1 (T2, R+B +0.5)** is active on 16 far rows of call 4, at x 1467-1781 under the ? blocks. It decides 4 of them, and
  none changed an outcome:

  | row | change | why it did not matter |
  |---|---|---|
  | c4 e3 s249 | R+A+B → R+B | at feet 36, falling; the network released next anyway |
  | c4 e10 s235 | noop → R+B | in the air |
  | c4 e18 s226 | noop → R+B | blocked by the ? block at 1792 |
  | c4 e18 s228 | R+A+B → R+B | last decision, dG1 +12: a jump would rise into the Goomba |

- **Unit 10 (T4, R+B +10 per unit)** fired once outside the first Goomba: **c4 e10 s241, x 1782, pre139 15.8, h 3.8,
  push +38**.
  - Mario was bouncing off the first Goomba of the x-1800 pair. a_pref was −43.3, against −12.7 with step 2's weight 2.0
    and about −5.3 without the unit, so R+B in every case. Not decisive.
  - It is the first recorded pre139 > 12 outside the first Goomba: the critic's maximum outside G1 was 11.80. pre139 was
    also 11.8 and 9.0 at s242 and s243.
  - Section 8 explains why this place can light up unit 139.
- Units 0, 2, 4 and 7 decide no far row in call 4.

## 5. Handles: is anything active here and not elsewhere?

**Targets**
- LAND: the 5 far A-held landings (c0 e2 s412, c2 e21 s218, c2 e24 s364, c4 e4 s198, c4 e24 s342).
- FALL: the last falling decision before each of them.

**Protected rows**
- All 1,254 jump starts of calls 0-4.
- 981 k1 holds and 797 k2 holds.

Results:

1. **Thresholded copies** (`f08_scan.py`, `out_f08_scan.txt`).
   - For every live unit, the minimum pre-activation over the targets lies far below its maximum over the protected rows.
     The best margins are −18.0 (LAND, unit 486: −1.5 against 16.5) and −17.7 (FALL, 486: −1.2 against 16.5).
   - Even against the far jump starts and holds alone (34 rows) the best margins are −10.0 (LAND, unit 153: −9.6 against
     0.4) and −8.6 (FALL, unit 267: 35.7 against 44.3).
   - 614-2,398 protected rows lie above the target minimum for the best units.
   - **No thresholded copy can fire at these rows without firing at take-offs.**
2. **Restricted cell copies** (`f09_cells.py`, `out_f09_cells.txt`).
   - Mario's cells here are grid rows 5-6, cols 1-4: picture column about 38-43, feet rows 69-73.
   - For every live unit, the Mario-block contribution at the far A-held landings is lower than its maximum over far jump
     starts, k1, k2 and the decision after a landing. The best margin is −4.25 (unit 399).
   - Unit 139's Mario block:
     - at the A-held landings −1.5 … −7.4;
     - at k1 −2.9 … −10.3;
     - one decision after a landing −3.2 … −12.9.

     The whole unit is at −10.9 … −24.6 there.
   - So the G1 "landing after a high fall" signal of 139 does not exist in the far scene.
3. **Unit 122 as a Koopa-specific release** (R+B, "release, then press").
   - Unit 122 rises monotonically as the Koopa approaches, so the release would also fire at the next decision.
   - At c4 e4 (R+A+B − R+B = 4.28 / 3.98 / 6.10 / 5.71 at h122 3.5 / 6.1 / 9.4 / 13.9):
     - releasing at s200 and jumping at s201 needs 0.652 < w < 0.649;
     - every other pair of decisions is worse.
   - It is also absent in c2 e21 and c4 e24 until dK ≤ 48 / 16.
4. **The early hops** (`f11_decomp.py`): driven by the general take-off veto units (section 3.1). Nothing here differs from
   the take-offs that must be kept.
5. **The landing area's current candidates** (`f30_far_replay.py`, `xcheck_landing_L139M.txt`, `xcheck_landing_G1R.txt`):
   - `cand_L139M` changes 0 decisions beyond x 1560 in calls 0-4, and 1 in the post-pit-2 pair zone.
   - `cand_G1R` changes 0 beyond x 1560.
   - Both leave all 54 far pivots unchanged.
   - Both reach the far F2 landings only if they include a scene-free landing signal, which 139 does not provide here.

## 6. What a general F2 fix would buy here (`f12_geometry.py`, `out_f12_geometry.txt`)

**The model** is the pairs report's jump model, extended:
- median recorded feet trajectories per hold length;
- contact rule: |centre difference| < 12 px with the feet below the enemy's top + 2 px; stomp if falling;
- the Koopa: 24 px tall, top y 184, walking −2.6 px/decision;
- the far blocks as obstacles (BONK / SIDE / ON).

**Check against the 5 recorded Koopa take-offs.** For the recorded hold lengths it predicts:
- c4 e18: ON the ? block at 1696;
- c4 e3: ON the ? block at 1696;
- c2 e24: SIDE of the ? block at 1744 (recorded: on top of it);
- c4 e10: SIDE of the ? block at 1696 (recorded: stomped the Koopa after a re-press);
- c0 e2: a late stomp (recorded: passed over the Koopa, then the side of the ? block at 1696).

None of these is a death, and all 5 recorded passes survived the Koopa. The model is right in kind, but not to the decision.

**Caveats.**
- The contact rule is conservative. At the post-pit-2 pair in call 4 (`f17_pair_pit2.py`, `pairs/goomba.py` detector),
  take-offs at dc1 28 (e18) and 20 (e3) cleared both Goombas, and only dc1 17 (e17) died. The rule scores every take-off
  at dc1 ≤ 28 as a hit.
- Outcomes after a bonk or a side contact are not modelled.

**Counterfactuals for the 5 far F2 deaths** (holds 1 / 2 / 3 / 4 / 5 / full):

| death | (A) A released in the last falling decision, jump at the landing | (B) release at the landing, jump one decision later |
|---|---|---|
| c4 e4 (dK 78 / 65) | stomp, stomp, side ?1696, on ?1696, on ?1696, side ?1744: **survives the Koopa** (like the 5 passes) | stomp / side / on ?1696: **survives** (like c4 e10's stomp at dK 66) |
| c2 e21 (dK 58 / 47) | stomp, CLEAR, side, on ?1696, on ?1696, side ?1744: **survives** | CLEAR / side / on ?1696: **survives** |
| c4 e24 (dK 44 / 31) | side of ?1696 at k3.5 for every hold: unknown | **rises into the Koopa** (too late) |
| c0 e2 (dG1 87 / 75) | bonk of the mid ? block at 1744 at k2.2: unknown | side of ?1792 at k3.8: unknown |
| c2 e24 (dG1 63 / 48) | stomp G1, stomp G2, CLEAR ×4: **survives** | stomp / CLEAR: **survives** |

**Push sizes a release edit must deliver** (`out_f16_need.txt`):

| row | c4 e4 | c4 e24 | c2 e21 | c0 e2 | c2 e24 |
|---|---|---|---|---|---|
| landing: Q[greedy] − Q[R+B] | 3.77 | 7.92 | 7.63 | 1.57 | 2.89 |
| next decision: R+A+B lead the release must not overturn | 4.28 | 4.90 | 3.49 | 0.63 | 1.91 |
| last falling decision: push against all A actions needed to stop the press | 0.50 | 3.73 | 5.41 | 1.20 | 1.62 |

**Stakes.**
- Call 4 sent 5 games here, and they died at 1673-1794 (mean 1743).
- A rescued Koopa game gains about +120 px, reaching the x-1800 pair where 4 of 5 arrivals died: about +4 per call each.
- If every call-4 far arrival had reached about x 1950: (5 × 1950 − 8717)/30 ≈ **+34 per call at most**.
- This will grow only if upstream fixes send more games here.

## 7. Candidates: none built

**What I checked.**
- **F2 at the Koopa and the pairs.** No unit, thresholded copy or Mario-cell restricted copy fires at the far A-held landings
  or the falling decisions before them without firing at jump starts or holds (section 5). A release there would have to be
  a detector fitted to these 5 rows, which the rules forbid.
- **The Koopa.** It is not the problem: 5 of 5 passes with A released. A Koopa-specific jump vote changes nothing when A is
  held. A release keyed on 122 cannot alternate (section 5.3).
- **The ? block route.** The decisive choices are coin flips (a_pref +0.10 / +0.15 / +0.99) that send Mario onto the block
  tops. The deaths depend on when the pair passes under the ? block at 1792.
  - Discouraging block-top jumps would need a "standing on a mid-height block" signal and leads to an unknown outcome.
  - Holding A at the stomp of the first Goomba (c4 e10) would need a "falling onto a Goomba" vote. That is pressing A while
    falling, which is F2 again whenever Mario misses.
- **Unit 10's far firing.** One recorded row, not decisive. A gate would be insurance sized from a single row, so I did not
  build one.

**What a far fix would need**, so that a future candidate can be judged here (`f30_far_replay.py CAND.npz`):
- a release of 1.6-7.9 on R+B at the 5 landings above, absent one decision later (the R+A+B leads it must not overturn are
  0.6-4.9);
- or a veto of 0.5-5.4 on A at the last falling decisions, absent at k0-k2. The far jump starts and holds have a_pref
  +0.6 … +7.6.

## 8. Luck versus flaw

- **Koopa: systematic flaw (F2), 3 of 3 deaths.**
  - Two follow the same pattern: an early hop on the second ground decision after the pair crossing (x 1579/1585, dK 115),
    released at k1, re-pressed, bonking under the star brick, then A pressed while falling.
  - The third is a coin-flip L+A press while falling (a_pref +0.50).
  - Expect about 1 in 3 Koopa arrivals to die like this, until the general F2 problem is fixed.
- **x-1800 pair: mostly bad luck given the policy (3 of 4); 1 F2 (base network).**
  - The ? block route is entered through coin-flip jumps.
  - The 1792 block's left face and the pair's fixed timing then make the fall land on the pair.
  - With the current policy, expect most arrivals that take the block route to die here. The single ground arrival with
    A released survived.
- **x-1985 pair: F2 (1 of 1).**
- **Unit 139 risk.**
  - The far ? blocks (1696-1807, mid and high) fill the upper-right cells that give unit 139 its scene baseline at the first
    Goomba.
  - A Mario bounce near them reached pre139 15.8.
  - Like T4's first-Goomba firing, this depends on the ? block flash phase, so it is effectively random in unseen games.

## 9. Recommendations for the lead

1. **Do not spend a step on the far level.**
   - 5 of 8 deaths are the general F2 problem, with no far-specific handle.
   - 3 are the ? block route, with no handle.
   - The current stakes are a few points per call.
2. **The only lever is a general landing / F2 fix** (landing area). Check any such candidate with
   `python work/analysis/far/f30_far_replay.py CAND.npz` (calls 0-4).
   - It prints the 54 far pivots: the F2 landings, the falling decisions and the decision after; the early hops; the Koopa
     take-offs and holds of the passes; the block-top jumps; the x-1800 pair rows; call 4's post-pit-2 take-offs.
   - It also prints the copy pivots and each call-4 game's first changed decision.
   - A useful fix flips the 5 landings to R+B or stops the 5 falling presses, and keeps all 14 Koopa take-off and hold rows.
   - For the pipe-2 apex brakes (calls 0-3), also run `gap23/g20_replay.py CAND.npz work/try3.npz`. Run other areas' tools
     with `python -B`, so that no bytecode is written into their folders.
3. **If a step touches unit 10** (weight or threshold), re-check c4 e10 s241-243 with `f13_copy_far.py`.
   - With weight 10, any far firing forces R+B by about 10 × h10.
   - That is harmless at the recorded row, but could cut a jump near the ? blocks at 1696-1807.
4. **Expect few far examples.** Only 5 on-policy far games exist (call 4), so every number above rests on 1-5 cases.
   - The robust facts are the enemy timings, the jump distances at the Koopa, and F2 as the mechanism.

## 10. Scripts, outputs and pictures (run as `cd <packet> && <python> -B work/analysis/far/NAME.py ARGS`)

| script | purpose | output |
|---|---|---|
| `farlib.py` | helpers (load call + state table, weights, font); sets `sys.dont_write_bytecode`, so no files are written outside this folder | |
| `f00_diff.py` | which entries differ between base, try1, try2 and try3 (edit list check) | stdout |
| `f01_overview.py [XLO]` | every far game, every decision from XLO: recorded Q, feet row, A held, camera | `out_f01_overview.txt` |
| `f02_frames.py CALL EP FROM TO NAME [COLS SCALE R0 C0 C1]` | labelled frame sheets | `img/*.png` |
| `f03_panorama.py`, `f04_layout.py [X0 X1]` | far panorama (calls 0-4) and block extents; zoomed panorama images | `pano_far.npz`, `img/pano_far_*.png`, `img/panoz_*.png` |
| `f05_objects.py CALL EP [FROM TO THR]` | moving objects against the panorama (library + dump) | stdout |
| `f06_cache.py` | exact step-3 cache for calls 0-4 (pre-activations, Q, far features), with exactness checks | `cache3_00N.npz` |
| `f07_arrivals.py [XLO]` | every far arrival: step-3/step-2 greedy, a_pref, gaps, h122 and its decisions, copy units, pre139, objects | `out_f07_arrivals.txt` |
| `f08_scan.py` | thresholded-copy handle scan for the far F2 landings and falling decisions | `out_f08_scan.txt` |
| `f09_cells.py` | Mario-cell (rows 5-6, cols 1-4) decomposition of all live units on far rows; unit 139 maps | `out_f09_cells.txt` |
| `f10_enemies.py` | Koopa and Goomba tracks, first sightings, speeds, dK per decision | `out_f10_enemies.txt`, `enemy_tracks.npz` |
| `f11_decomp.py A B CALL EP STEP [CALL EP STEP]` | Q[a] − Q[b] split into unit contributions (and its change between two rows) | stdout |
| `f12_geometry.py` | jump model at the Koopa and the far pairs: model check and counterfactuals | `out_f12_geometry.txt` |
| `f13_copy_far.py` | edited units acting and deciding in the far level, calls 0-4; pre139 > 8 rows | `out_f13_copy_far.txt` |
| `f14_pair1800.py [XLO]` | x-1800 and x-1984 pair positions with `pairs/goomba.py` against f05 | `out_f14_pair1800.txt` |
| `f15_mapimg.py` | annotated far map | `img/far_map.png` |
| `f16_need.py` | push sizes at the 5 far F2 deaths | `out_f16_need.txt` |
| `f17_pair_pit2.py` | call 4 at the post-pit-2 pair: Goomba distances (`pairs/goomba.py`) at the step-3 take-offs | `out_f17_pair_pit2.txt` |
| **`f30_far_replay.py CAND.npz [REF.npz] [--list]`** | **replay of any candidate on calls 0-4** against step 3 (default). Reports: changes by zone (incl. PAIR / KOOPA / QBLK / FAR); A and Left flips; copy-unit and 122-vote pivots kept; 54 far pivots; call-4 first changed decision per game | `replay_step3_vs_step2.txt` (try3 vs try2), `xcheck_landing_L139M.txt`, `xcheck_landing_G1R.txt` |

**Pictures checked** (`img/`):

| file | content |
|---|---|
| `far_map.png`, `pano_far_1300_1748.png`, `pano_far_1700_2118.png`, `panoz_1424_2000.png`, `panoz_1550_1850.png`, `panoz_1850_2075.png` | the level from x 1300 to 2075 |
| `c4e4_end.png`, `c4e4_endz.png` | A jump over the pair, L+A press while falling, A-held landing at 1615, R+A+B into the Koopa |
| `c4e24_end.png`, `c4e24_bonk.png` | stomp on the pair, hop at 1585, k1 release, bonk of the star brick (the used block appears at s341), A-held landing at 1643 |
| `c2e21_end.png` | hop at 1579, bonk of the bricks, A-held landing at 1619, Koopa |
| `c0e2_far.png` | jump over the Koopa, side of the ? block at 1696, random jump, A-held landing at 1727, run into the pair |
| `c2e24_end.png`, `c2e24_lastz.png`, `c2e24_right.png` | ground jump at the x-1800 pair, coin from the ? block at 1792, stomp, bump of the brick at 1888, A-held landing at 1912, the pair at x 1985 and a Goomba at 2054 |
| `c4e3_pair.png`, `c4e3_end.png`, `c4e3_endz.png` | the 122-vote jump over the post-pit-2 pair at dc1 20 (survived), the Koopa jump, the ? block at 1696, the high ? block, the fall onto the pair |
| `c4e10_a.png`, `c4e10_b.png`, `c4e10_endz.png`, `c4e10_qhigh.png` | the Koopa stomp (shell), climbing the ? blocks, the face of the ? block at 1792, the stomp on the first Goomba, the low bounce, the second Goomba |
| `c4e18_end.png`, `c4e18_endz.png` | landing on the ? block at 1696, jumps from the block tops, stopped by the ? block at 1792, falling beside the first Goomba |
