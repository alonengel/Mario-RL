# Post-pit-2 Goomba pair, round 5: every arrival in calls 0-5, why step 3's jump comes late, and whether an edit can help

Area: `work/analysis/pair2/`. Data: `log/calls/000`-`005` (traces, results), the state tables `state_000`-`005.npz`, and
exact step-4 (`work/try4.npz`) Q values and Linear-7 pre-activations for every valid row of calls 0-5 (`q01_cache.py`).

Constraints followed:
- `mario_tool.py` was never run. Only its `forward()` was used, through `util.qh`, in the exact replays.
- Nothing was fitted, searched or trained.
- All files are in this folder. Other areas' tools were only run print-only, with `python -B` and stdout redirected here.
- Both candidates are built on `work/try4.npz` and use reserved dead units only (3, 8, 9).

Notation:
- dc1 = centre distance from Mario (x + 8) to the first ground Goomba ahead, in level px (`pairs/goomba.py`).
- msx = Mario's screen x (`x_before - camera_x`, state table), i.e. **the camera lag**.
- p122 = pre-activation of unit 122 ("Goomba ahead"). E122 = step 3's vote `0.6*relu(p122)` on A.
- G1R = step 4's capped ramp on 122 (units 5/6, R+B up to +11.5 for p122 above 18.5-20.5).
- "gap to A" = Q[try4 greedy] - Q[A].
- Window = the take-off window of the pairs report: ground, A released, dc1 about 31-48 (x 1490-1504).

## 0. Short answer

1. **Calls 4-5 had 18 arrivals (call 4: 6, call 5: 12): 11 passed and 7 died.** Each outcome has one deciding mechanism:

   | class | arrivals (calls 4-5) | outcome | deciding mechanism |
   |---|---|---|---|
   | A. ground run, msx 120-130 | c4 e4, e10, e18; c5 e4, e6, e10, e26 | **7/7 passed** | E122 jump in the window at dc1 28-44 |
   | B. ground run, msx 131-137 | c4 e3 (131), c4 e17 (136), c5 e11 (134), e12 (137), e17 (136) | **1/5 passed** (c4 e3 by luck from dc1 20) | **unit 122 is still at -15…-20 in the window, so E122 fires only at dc1 14-21, or never** |
   | C. hop at the pit-2 landing frame (own R+A+B at x 1427/1438), then L/L+A braking in the air, then an A-held landing at x 1491/1503 | c5 e1, c5 e5 | 0/2 | three network habits in a row; no handle |
   | D. own R+A+B from the ground at x 1466-1470 (dc1 73-77) | c5 e18 (x 1466: ran into the brick's left face, stalled 4 decisions); c4 e24, c5 e28 (x 1470: bonked the brick, then stomped the pair) | 2/3 | the 12-px decision grid phase decides face or bonk |
   | E. random hop at x 1467 with L+A braking, landing **on top of** the mid brick, jump from there | c5 e3 (the call's best game, 1965) | 1/1 | luck |

   Calls 0-3 (no E122) are consistent with this (section 2.2). Replayed on their recorded approaches, try4 would take off:
   - in the window in 5 of the 8 ground-run deaths (c2 e6, e10, e26; c3 e6, e23; msx 120-130);
   - late in the other 3: c3 e2 (msx 132), c3 e13 (127) and c3 e15 (127, which landed late at x 1474).
2. **New mechanism: the camera lag (msx) decides whether E122 is in time** (section 3).
   - Unit 122 is anchored to the screen. It reacts to the Goombas' screen position, and it is lower when Mario's sprite
     is further right. It does not measure the distance from Mario.
   - The camera lag is set long before the pair. Mario's screen x stays constant while he runs right. It grows only when
     the screen stops scrolling while Mario climbs over the corner of pipe 3, pipe 4 or the mid-block group after bumping
     its side (picture `img/camlag_pipe4.png`).
   - Over the 24 window decisions of calls 0-5, msx and p122 have a Spearman correlation of **-0.82**.
     - msx 119-120: p122 +7.1…+10.3, the jump comes in the window.
     - msx 131-137: p122 -19.6…+0.5, the jump comes at dc1 14-21, or never.
   - Ground arrivals that reached the window, try4 replayed on the recorded approach, calls 0-5:
     - msx 131-137: **6 of 6** late;
     - msx 127-130: 5 of 7 in time;
     - msx ≤ 126: 8 of 8 in time.
   - About 1 arrival in 5 has msx ≥ 131 (7 of 32 in calls 0-5).
3. **There is no handle for the late class (B), and none for C.**
   - No live unit is higher on the window rows of high-lag arrivals than on the early-approach rows (dc1 ≥ 49) or outside
     the pair zone (`q06_scan.py`; best live margin -0.0, and +2.5 only for the running unit 447 against dc1 ≥ 65 rows,
     which reaches 50.9 elsewhere).
   - No live unit separates the last possible decisions (dc1 24-36, p122 ≈ 0) from the falling or ground rows elsewhere
     (`q13_scan_late.py`).
   - p122 near 0 is just as common in the pipe-4 descent (A presses there = the pit-1 F2 chain), the pipe-2 take-off and
     the gap 3-4 (`q12_footprint.py`).
4. **Option (1), a Left veto in the pair approach, does not do what was hoped.**
   - In calls 4-5 the network never starts an L+A hop from the ground in the approach. Every try4-greedy Left decision
     at x 1440-1530 is in the air:
     - after the landing-frame hop (C);
     - at k1 of its own or random hops (D, E);
     - after the bonk (D);
     - at k1 of the window jump.
   - Left lead +0.03…+2.06 (`out_q11_left.txt`).
   - Re-check of the handles with calls 4-5:
     - 421 and 486 are above their maximum over the Left rows elsewhere on 0 of the 25 pair-approach Left rows; 228 on 3.
     - But 421 is ≤ -7.7 on every pipe-2 apex row, so a copy can be silent where Left must stay.
   - `cand_lv421.npz` (unit 3 = relu(p421 - 4) → Left -2.0) is local and keeps everything:
     - 57 non-random changes in calls 0-5, all Left → non-Left;
     - all earlier pivots and all pipe-2 apex brakes kept.
   - But its pair changes are coin flips:
     - it would likely lose c5 e3's brick-top pass (no braking means the brick face);
     - it re-rolls the bonk-stomp passes (c4 e24, c5 e28; c2 e24);
     - it cannot fix c5 e5 or e18;
     - c5 e1 first changes at the block group.
   - Verdict: **do not use**.
5. **Option (2), a stronger or earlier A vote, also fails.**
   - In the high-lag window p122 is -15…-20, which no threshold on 122 can reach without firing all over the level.
   - The next decision (dc1 25-30, p122 -1.1…+0.5) could be reached by `cand_e122floor.npz`. It reshapes E122 into
     `0.6*max(clip(p122+4, 0, 4), p122)`, which is unchanged for p122 ≥ 4.
   - It flips all 5 late targets (c4 e3 at dc1 36, c4 e17 at 28, c5 e11 at 30, c5 e12 and e17 at 25), but also 13-36
     other decisions per call. Among them:
     - 34 A presses while falling, mostly in the pipe-4 descent (the pit-1 F2 chain step 4 removed);
     - 52 lost pivots of steps 1 and 4 (N1 3-10 per call, C1 2).
   - It re-rolls 18 call-5 games, 17 of them before the pair. Verdict: **do not use**.
   - A-votes from the scenery handles 421, 486 or 228 flip 27-66 decisions at the mid-block group, pit 2, the pit-1
     run-up or G1 (`q15_avote_footprint.py`).
6. **Recommendation:** spend no step on the pair.
   - Class A already passes 7/7.
   - Classes B and C are systematic but have no handle in the trained units.
   - D and E are luck.
   - The only indirect lever is upstream: fewer side bumps at pipes 3 and 4 means less camera lag. Clean pipe crossings
     would make the existing E122 jump land in the window more often.

## 1. Data, tools and checks

- **Cache** (`q01_cache.py` → `cache_00N.npz`).
  - It stores try4 pre-activations of all 512 units, try4 Q, the Q of the network that played each call, and dc1-dc3 for
    every valid row.
  - Calls 0-4 reuse `landing/feat_00N.npy` (conv features; the rows were checked to be identical). Call 5 features were
    computed here (`feat_005.npy`).
  - Exactness: max |Q - recorded| is 4.3e-5 / 5.3e-5 / 5.0e-5 / 3.8e-5 / 4.6e-5 / 5.7e-5 for calls 0-5, with argmax
    agreement 100% in all six. The try4 hidden values equal the call-5 recording within 0.031 (float16).
  - Reserved units 3/8/9 are dead in every recorded observation: max pre -0.31 / -2.0 / -0.82.
- **Replay tool** (`q_replay.py CAND [REF] [--exact] [--list ZONES]`).
  - It covers calls 0-5 against try4: changes by zone and vertical state, A flips split by take-off / ground hold / rising /
    falling, Left flips, take-offs delayed, K1-K3 cuts, pivots of every earlier edit, pipe-2 apex brakes, every changed
    pair and G1 row, and the first changed decision of every game.
  - Self-checks:
    - try4 against itself gives 0 changes.
    - try3 against try4 gives 25/31/34/26/37 changes in calls 0-4, as in `why4.md`.
    - `--exact` (`util.qh` = `mario_tool.forward` on the pictures) gives the same pooled counts as the fast path for both
      candidates (`replay_cand_*_exact.txt`).
- **Other areas' tools**, run with REF = `work/try4.npz`, print-only, outputs here (`q16_other_replays.py`):
  `la_*` (landing, calls 0-4), `g20_*` (apex brakes), `r01_*` (pair arrivals and copy pivots, calls 0-3), `l30_*` (late
  pivots).
- **Arrival games** are the games with max x ≥ 1440: 1 / 1 / 6 / 6 / 6 / 12 in calls 0-5. "PASS" means max x > 1560.

## 2. Every arrival

### 2.1 Calls 4 and 5 (E122 present; call 4 = step 3, call 5 = step 4)

Dumps: `out_q02_arrivals_4.txt` and `out_q02_arrivals_5.txt` (every decision at x 1380-1610: dx, feet, state, A held,
recorded / recorded-network / try4 action, a_pref, left lead, gaps, p122, p447, p429, p228, p421, p486, dc). The
master table is `out_q10_classify.txt`.

| game | msx | approach | deciding decision(s) | outcome |
|---|---|---|---|---|
| c4 e4 | 120 | landed 1436, R+B ×5 | s188 x 1496 dc1 44: **A** (p122 8.0, E122) | pass (1674, Koopa) |
| c4 e10 | 120 | A-held landing 1431, R+B | s203 x 1491 dc1 50: R+B (p122 4.4, gap 1.28); s204 x 1503 dc1 35: **A** (p122 8.3) | pass (1794) |
| c4 e18 | 128 | A-held landing 1459, R+B | s197 x 1495 dc1 43: R+B (p122 -10.2); s198 x 1507 dc1 28: **A** (p122 4.0) | pass (1782) |
| c5 e4 | 128 | A-held landing 1430, R+B (random R at 1466) | s190 x 1502 dc1 36: **A** (p122 4.6) | pass (1659) |
| c5 e6 | 127 | random A in the pit-2 descent → A-held landing 1435 (the network's R+A+B a_pref +9.8 could not hop), R+B | s207 dc1 46: R+B (p122 -6.6); s208 x 1507 dc1 32: **A** (p122 4.8) | pass (1756) |
| c5 e10 | 120 | landed 1445, R+B ×4 | s201 x 1493 dc1 44: **A** (p122 9.4) | pass (1647) |
| c5 e26 | 130 | landed 1459, R+B (random down at 1483) | s236 dc1 46: R+B (p122 -10.0); s237 x 1506 dc1 31: **A** (p122 3.7) | pass (1782) |
| c4 e3 | 131 | landed 1432, R+B ×6 | s227 x 1504 dc1 36: R+B (p122 +0.5, gap 0.71); s228 x 1516 dc1 20: **A** | pass (lucky; 1794) |
| **c4 e17** | **136** | landed 1440, R+B ×5 | s162 x 1499 dc1 40: R+B (**p122 -17.9**, gap 1.04); s163 dc1 28: noop (p122 0.3, gap 0.96); s164 dc1 14: A | **died 1527** |
| **c5 e11** | **134** | A-held landing 1459, R+B ×4 | s401 x 1495 dc1 43: R+B (**p122 -19.6**, gap 3.09); s402 dc1 30: R+B (p122 -1.1, gap 1.37); s403 dc1 18: A | **died 1525** |
| **c5 e12** | **137** | landed 1466, R+B ×3 | s294 x 1502 dc1 37: R+B (**p122 -15.6**, gap 3.08); s295 dc1 25: noop (p122 -0.9, gap 1.05) | **died 1526** |
| **c5 e17** | **136** | landed 1465, R+B ×3 | s162 x 1501 dc1 37: R+B (**p122 -15.5**, gap 3.55); s163 dc1 25: noop (p122 -0.6, gap 0.89) | **died 1525** |
| **c5 e1** | 115 | **hop at the landing frame**: s142 x 1427 own R+A+B (a_pref +5.64, A released before), R+B at k1 (hold 1) | air: L (lead +0.03), L+A (+1.25), L+A (+0.58), dx 12 → 7 → 6; **A-held landing** at 1491 (dc1 45, A again); release s149; s150 x 1501 dc1 26 A released: R+B by 0.37 (p122 16.3); s151 dc1 20: R+B by G1R (without it: A) | **died 1515** |
| **c5 e5** | 115 | **hop at the landing frame**: s156 x 1438 own R+A+B (a_pref +0.47), R+B at k1 | air: L+A ×3 (lead +1.46 / +0.40 / +0.54), dx 12 → 6; **A-held landing** at 1503 (dc1 30); A, A (E122 holds); s164 release at dc1 20 | **died 1516** |
| **c5 e18** | 119 | A-held landing 1442, R+B release | **s190 x 1466 dc1 77: own R+A+B** (a_pref +3.32), L+A at k1 → dx 12 → 1; **blocked at x 1490 against the mid brick's left face for 4 decisions** (feet 53-62); landed 1496 dc1 28 under the brick, slow (A 4.7 below; a slow jump there would likely bonk); A only at dc1 13 | **died 1512** |
| c4 e24 | 123 | A-held landing 1446, R+B | s326 x 1470 dc1 73: own R+A+B, hold 1; L+A ×2; bonk; A held while falling onto the pair (E122); stomps | pass (1673) |
| c5 e28 | 123 | landed 1458, R+B | s200 x 1470 dc1 76: own R+A+B (a_pref +8.84), hold 1; L+A ×3; **bonk (coin out at s203-s204)**; landed on Goomba 1 at 1523 (stomp, score pop-up) | pass (1782) |
| c5 e3 | 119 | landed 1443, R+B ×2 | **random L+A+B at 1467** (dc1 75); L+A, L+A braking (dx 9 → 3 → -2); **landed on top of the mid brick** (feet 50 at x 1490-1497); s191 x 1497: A from the brick top (dc1 26) | pass (1965, the best game) |

Pictures:
- `img/hop_routes.png`: c5 e1 s141-s151 and c5 e5 s155-s165.
- `img/brick_routes.png`: c5 e18 face, c5 e3 brick top, c5 e28 bonk with coin and stomp pop-up.
- `img/window_zoom.png`: one decision before and at the window for c5 e10 and e4 (low lag) against e12, e17 and e11
  (high lag).

All seen and consistent with the tables.

### 2.2 Calls 0-3 (base, step 1, step 2, try3a; no E122)

| class | games | recorded outcome | try4 on the recorded approach (first ground A press, `out_q17_window_msx.txt`) |
|---|---|---|---|
| ground run, no jump (no E122 yet) | c2 e6 (msx 126), c2 e10 (130), c2 e26 (123), c3 e6 (120), c3 e23 (120) | all died | **in the window**: dc1 30 / 34 / 41 / 35 / 38 |
| same, late for try4 | c3 e2 (132), c3 e13 (127: p122 +1.3 at dc1 37, gap 1.68), c3 e15 (127: landed only at 1474) | died | dc1 21 / 24 / 26 (late) |
| L+A from the ground at dc1 36 | c2 e21 (119) | pass | A at the same decision (E122) |
| landing-frame hop + L/L+A braking | c1 e5 (127) | died | - |
| random hop at 1443-1450 | c2 e11 (random L+A+B), c3 e0 (random R+A) | died | late |
| own R+A+B at 1471 → bonk → stomp | c2 e24 | pass | same |
| random R+A+B at 1499 (dc1 37) | c0 e2 | pass | A at the same decision |

### 2.3 What decides the take-off (all recorded ground take-offs at x ≥ 1486, calls 0-5)

| take-off dc1 | cases | outcome |
|---|---|---|
| 28-44 | c2 e21, c0 e2, c4 e4, e10, e18, c5 e4, e6, e10, e26 | 9/9 passed |
| 20 | c4 e3 | passed (lucky; the pairs geometry model calls it a hit) |
| 13-18 | c4 e17, c5 e11, c5 e18 | 0/3 |
| 26, from the brick top (feet 50) | c5 e3 | passed |

So in practice the window is dc1 ≈ 28-48, and every death in class B is a jump that came one decision too late, or no
jump at all.

## 3. Why the E122 jump is late: the camera lag

### 3.1 Evidence (`q17_window_msx.py`, `q03_screen122.py`)

Window decisions (ground, A released, dc1 30-48, x 1486-1510) of all arrivals in calls 0-5: 24 rows.

| msx | rows | p122 median (range) | rows with p122 > 0 |
|---|---|---|---|
| 119-120 | 6 | +8.5 (+7.1 … +10.3) | 6 |
| 121-126 | 2 | +1.6 (-4.1 … +7.2) | 1 |
| 127-130 | 9 | +1.3 (-10.2 … +4.8) | 5 |
| 131-137 | 7 | **-15.5** (-19.6 … +0.5) | 1 (c4 e3, +0.5) |

- Spearman rank correlation of msx and p122 over these rows: **-0.82**.
- The same dc1 gives very different p122:
  - c5 e12 s294: x 1502, dc1 37.4, msx 137 → p122 **-15.6**;
  - c5 e4 s190: x 1502, dc1 35.7, msx 128 → +4.6;
  - c5 e10 s201: x 1493, dc1 43.7, msx 120 → +9.4.
- Binned by the Goomba's screen position instead of dc1 (`out_q03_screen122.txt`, ground rows):
  - Goomba-1 centre at screen x 150-160 → p122 median +11.1;
  - 160-170 → +7.5;
  - 170-180 → +3.5;
  - 180-190 → **-14.2**.
- Same picture, different Mario:
  - c5 e12 s294 (camera 1365, msx 137, Goombas at screen ≈ 182) and c5 e10 s200 (camera 1361, msx 120, Goombas at
    screen ≈ 187) show nearly the same scene. Mario's sprite is 17 px further right in e12.
  - Their p122 values are equal (-15.6 and -15.0), but one is the window (dc1 37) and the other is 1 decision before it
    (dc1 59).
  - The cell decomposition of 122 (`q04_cells122.py`) shows the deficit spread over many cells. Each conv cell sees a
    36 × 36 pixel patch. The largest deficits are in the cells that contain Mario's sprite: rows 5-6, cols 2-4 are -3 …
    -5 at msx 137 against about 0 at msx 120. They account for about 12 of the 25-unit difference between c5 e12 s294 and
    c5 e10 s201 (-12.1 against +0.1). So it is not a single clean feature.

Conclusion: unit 122 fires when a Goomba is at a certain place on the screen and Mario is not too far right. It does not
measure the distance from Mario. With the camera lag of a high-msx game, p122 crosses 0 only at dc1 ≈ 25-30. The take-off
then comes at dc1 14-21, or never.

### 3.2 Where the lag comes from (`q08_msx_origin.py`, `q18_dump.py`, `q05_msx.py`)

- msx is identical at x 1200-1300 and 1400-1440 in almost every arrival, so it is set much earlier and then frozen.
- SMB scrolls by Mario's own movement once he is right of the scroll line, so a running Mario keeps his screen x.
- It grows past the normal running value (113-116) only when the screen stops scrolling while Mario moves right. In
  calls 4-5, every step of 3 px or more that took msx above 116 before the pair happened while Mario climbed over one of
  three places:
  - **pipe 3** (x 723-741);
  - **pipe 4** (x 899-918);
  - **the mid-block group** (x 1219-1238);
  - each time with feet at rows 44-56 and 0-2 px of scroll per decision for 2-5 decisions.
- Pipe 2 adds +3 in some games (x 596-602), and 1-2 px creeps add a few more.
- Examples:
  - c5 e17 at pipe 4 (s107-s111): blocked at x 899 against the pipe's side, then 3 decisions over the corner with no
    scroll; msx 117 → 135 (`img/camlag_pipe4.png`).
  - c5 e12: stuck at pipe 3 for 60 decisions holding R+A, then over the corner (+14), and +12 more at the mid-block
    group; final msx 137.
  - c5 e1 and e5 had no such event (msx 115).
- So the lag is a by-product of side bumps at pipes 3/4 and the block group. In unseen games about 1 arrival in 5 will
  have msx ≥ 131 (7 of 32 in calls 0-5).

## 4. The hop routes (classes C, D, E) and G1R at the pair

- **C. Landing-frame hop after pit 2** (c5 e1 x 1427, c5 e5 x 1438, c1 e5 x 1442).
  - The network wants to jump right at the pit-2 landing: a_pref +0.47 … +9.8 in c5 e1, e4, e5, e6, e18 and c4 e10, e24.
  - The decomposition (`q07_decomp.py`) shows the usual landing/running family: 447 is low (veto off), 137 is high, and
    37 and 339 are low. Nothing in it is specific to pit 2. The landing report found no landing signal at all.
  - The hop happens only if A was **released** at the last falling decision. When the network (or a random action, c5 e6)
    pressed A in the descent, the landing is A-held and the urge cannot start a jump.
  - After the hop (hold 1) the network brakes with L / L+A in the air and presses A in the descent. It lands A-held
    and slow at dc1 30-45 (F2), and the jump comes too late.
  - Without braking the hop would land at x0 + 72 (1499 for e1, in the window; 1510 for e5, too late).
- **D. Own R+A+B from the ground at x 1466-1471** (dc1 70-77; a_pref +0.15 … +8.84).
  - x 1466 (c5 e18) ran into the brick's left face. x 1470-1471 (c2 e24, c4 e24, c5 e28) bonked the brick, fell onto
    Goomba 1 and stomped through. That is 3 of 3 recorded bonk cases passed; the geometry model says "stomp likely".
  - Which of the two happens depends on the 12-px decision grid.
- **E. Random hop + braking onto the brick top** (c5 e3): luck.
- **G1R at the pair** (`q19_g1r_rows.py`).
  - Step 4's ramp decides only 2 pair rows in calls 0-5. In c5 e1 s151 (dc1 20, slow Mario dx 6, A released) it turned
    A into R+B, blocking a last-moment jump whose outcome is unknowable. In c5 e5 s164 its R+B is a needed release.
  - The fatal first-Goomba landings it was built for have p122 20.6-24.3. These pair rows have 24.1-26.4. No threshold
    separates them. It is a single case, so no change is proposed.
- **E122 at the pair** decides 1-27 pair rows per call (3 / 1 / 12 / 9 / 16 / 27 in calls 0-5): all the window jumps,
  the A holds of the rising jumps and of the bonk-stomp routes, and the too-late presses. No E122 decision caused a pair
  death.

## 5. Option (1): a Left veto in the pair approach

### 5.1 Where Left happens (`q11_left.py` → `out_q11_left.txt`)

- There are 25 try4-greedy Left rows (non-random) at x 1440-1530 in calls 0-5. **All are airborne except c3 e2 s189**:
  an L+A take-off at dc1 21, too late, and try4's alternative there is A.
- Left lead: +0.03 … +2.06.
- The best non-Left action, i.e. what a veto would pick:
  - noop on 9 rows;
  - R+B on 6;
  - **A** on 10, often while falling, which is an F2 press.
- So the lead's hoped-for case ("early L+A hops at dc1 50-80 become R+B and Mario arrives on the ground") does not occur
  in calls 4-5. The hops are R+A+B (classes C and D) or random. The Left comes afterwards, in the air.

### 5.2 Handle re-check with calls 4-5

| unit | pair-Left rows (min / median / max) | max over Left rows elsewhere | max over pipe-2 apex rows | pair-Left rows above "elsewhere" |
|---|---|---|---|---|
| 228 | 12.8 / 23.6 / 40.9 | 33.7 | 14.2 | 3 / 25 |
| 421 | 4.3 / 12.7 / 22.5 | 32.6 | **-7.7** | 0 / 25 |
| 486 | -1.3 / 10.5 / 15.8 | 16.3 | 7.8 | 0 / 25 |

Linear footprint of a veto at -2.0 (`q14_leftveto_footprint.py`):
- **421 (T 4): pair 25, pit-1 falls (post-mortem) 18, block group 6, late 5, pit 2 2, G1 1**;
- 228 (T 12): RUN1 119, block group 71, …;
- 486 (T 8): pair 16, block group 10, RUN1 5, ….

Only 421 is local enough to build.

### 5.3 `cand_lv421.npz`: unit 3 = relu(p421 - 4) → L, L+A, L+B, L+A+B -2.0

**Replay against try4, calls 0-5** (`replay_cand_lv421.txt`, exact `replay_cand_lv421_exact.txt`):

| | c0 | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|
| changed (non-random) | 5 | 7 | 11 | 5 | 10 | 19 |
| A-hold → release | 1 | 2 | 2 | 2 | 3 | 9 |
| release → A | 0 | 0 | 0 | 0 | 0 | 0 |
| Left → non-Left | 5 | 7 | 11 | 5 | 10 | 19 |
| non-Left → Left | 0 | 0 | 0 | 0 | 0 | 0 |
| by zone | pit-1 falls 3, pit-2 falls 2 | pit-1 falls 3, pair 4 | pit-1 falls 5, block 2, pair 2, late 2 | block 1, pair 4 | G1 1 (c4 e0's death row), pit-1 falls 5, block 2, pair 2 | pit-1 falls 2, block 1, pair 13, late 3 |
| take-offs delayed / K1-K3 cuts | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 2 | 0 / 2 | 1 / 4 |
| earlier pivots kept | all | all | all | all | all | all (C1 55, T1 40, T2 60, T3 12, T4 7, N1 34, G1R 6, E1 85, E122 111) |
| pipe-2 apex brakes kept | 20/20 | 20/20 | 21/21 | 37/37 | 21/21 | 21/21 |

- Call 5, first changed decision per game:
  - e1 at the block group (s125, x 1230, L+A → noop);
  - pair: e3 s184, e5 s159, e10 s202 (k1 of the window jump), e18 s191, e28 s202;
  - e13 post-mortem in pit 1.
- Other tools: `la_cand_lv421.txt` (0 take-offs delayed in calls 0-1, 3-4, 1 in call 2; apex brakes kept),
  `l30_cand_lv421.txt` (only c1 e5's four air decisions among the late pivots), `r01_cand_lv421.txt`.
- **Expected effect per pair route:**
  - C (c5 e1/e5): without braking e1 would land at ≈ 1499, and in time only if its s147 release survives the changed
    trajectory. e5 lands at ≈ 1510 A-held, still dead.
  - D-face (c5 e18): unchanged (the face is decided by the take-off x).
  - D-bonk (c4 e24, c5 e28, c2 e24): re-rolled, since all three recorded passes braked after the bonk.
  - E (c5 e3): likely lost, because without the braking the random hop hits the brick face as e18 did.
  - k1 of the window jump: harmless.
- **Verdict: do not use.** It is clean and local, but its expected value at the pair is ≈ 0, and it re-rolls 2-5 games
  per call that reach the pair.

## 6. Option (2): a stronger or earlier A vote

### 6.1 No trained handle

- `q06_scan.py`:
  - Target: the window rows of the high-lag arrivals (c3 e2, c4 e17, c5 e11, e12, e17).
  - Against early-approach ground rows (dc1 ≥ 49) and rows outside the pair zone, no live unit has a positive margin.
  - With only dc1 ≥ 65 as the early set (`out_q06_scan_e65.txt`), the running units 447 / 427 / 343 have margins of
    +1.7 … +2.5, but reach 37-51 on ground rows elsewhere.
  - The reason: in the high-lag window the screen shows nearly the same picture as one decision before the window in a
    low-lag game (section 3.1). Only Mario's sprite position differs.
- `q13_scan_late.py`:
  - Target: the last possible decisions (dc1 24-36, |p122| < 2: c4 e3 s227, c4 e17 s163, c5 e12 s295, c5 e17 s163).
  - Against all falling or ground rows elsewhere and the early approach: no live unit (best margin -0.16, a dead unit).
- `q15_avote_footprint.py`, A votes from the scenery handles at +0.5:
  - 421 (T 8): 45 rising rows at the block group (long holds there are fatal), 18 at pit 2, …;
  - 486 (T 8): 27 rising rows at the block group, 26 rows in the pit-1 run-up, 12 at G1, …;
  - 228 (T 20): 66 rising rows at pit 2, 59 at G1, 23 at the block group, ….
  - (421 would have flipped c4 e17 s162 and c5 e11 s401 in the window.)

### 6.2 `cand_e122floor.npz`: E122 reshaped near its threshold

- Units 8 = relu(p122 + 4) and 9 = relu(p122 - 4), each → A +0.6; `9.weight[5,122]` -1.2 (base + 0.6 → base - 0.6).
- The A vote becomes `0.6*max(clip(p122+4, 0, 4), p122)`:
  - 0 below p122 = -4;
  - a floor of up to 2.4 between -4 and 4;
  - exactly step 3's 0.6·p122 above 4.
- Sizes: the 5 late targets need 0.71 … 1.37 on A at p122 -1.1 … +0.5. The floor gives 1.7-2.2.

**Replay against try4** (`replay_cand_e122floor.txt`; exact: identical pooled counts):

| | c0 | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|
| changed (non-random) | 13 | 23 | 22 | 15 | 29 | 36 |
| release → A (of which while falling) | 5 (2) | 12 (4) | 12 (4) | 11 (7) | 15 (7) | 17 (10) |
| Left → non-Left | 2 | 3 | 2 | 0 | 4 | 9 |
| by zone | P2 4, P3 2, gap 3-4 1, P4 2, pit-1 run-up 4 | …, pit-1 run-up 11, pair 1 | …, pit-1 run-up 12 | gap 3-4 8, pit-1 run-up 6 | gap 3-4 8, pit-1 run-up 9, pair 4 | P2 5, gap 3-4 11, pit-1 run-up 6, pair 9, late 2 |
| pivots lost | C1 2, N1 3 | C1 2, N1 6 | C1 2, N1 10 | N1 5 | C1 2, N1 10 | C1 2, N1 8 |
| apex brakes kept / take-offs delayed / K cuts | all / 0 / 0 | all / 0 / 0 | all / 0 / 0 | all / 0 / 0 | all / 0 / 0 | all / 0 / 0 |

- Targets flipped as intended:
  - c4 e3 s227 (dc1 36), c4 e17 s163 (28);
  - c5 e11 s402 (30), c5 e12 s295 (25), c5 e17 s163 (25).
- But:
  - the lost N1 pivots are A presses while falling in the pipe-4 and pipe-3 descents (U / R+A+B → A), which is the
    pit-1 F2 chain;
  - the C1 pivots are the x-562 pipe-2 take-off (R+A+B → A);
  - `l30_cand_e122floor.txt` shows 4 / 12 changes in the pit-1 run-up of calls 0 / 1.
- Call 5 first changed decisions: 18 games, 17 of them before the pair. e11, e12 and e17 are re-rolled at x 562-778,
  long before their target row.
- Narrower floors (`q12_footprint.py 2 1.0`, `1.5 1.0`) lose targets as fast as off-target flips: the off-target rows
  have the same p122 (-2.5 … +3) and the same gaps (0.05-2.1).
- **Verdict: do not use.**

## 7. Candidate files

All are full float32 weight files built on `work/try4.npz` (`make_cands.py`, which asserts float32, finite, the same
shapes, the protected arrays bit-identical to `base.npz`, and the reserved units unused in try4).

| file | edit | entries changed vs try4 | replay summary (calls 0-5, non-random) | verdict |
|---|---|---|---|---|
| `cand_lv421.npz` | unit 3 = relu(p421 - 4), `9.weight[6..9,3]` = -2.0 | 7.weight 3136, 7.bias 1, 9.weight 12 | 57 changes, all Left → non-Left; 0 pivots / apex brakes lost; pair 25, pit-1 falls 18 | **do not use**: re-rolls pair passes; expected ≈ 0 |
| `cand_e122floor.npz` | units 8 = relu(p122 + 4), 9 = relu(p122 - 4) → A +0.6 each; `9.weight[5,122]` -1.2 | 7.weight 6272, 7.bias 2, 9.weight 25 | 138 changes, 72 release → A (34 while falling); 52 pivots lost (N1, C1); 5 late pair targets flipped | **do not use**: pit-1 F2 presses, re-rolls 18 call-5 games |

## 8. Luck or flaw, expected value, recommendations

- **Class B (high camera lag, 4 of the 7 call-4/5 deaths): a systematic flaw of a screen-anchored detector.**
  - It concerns about 20% of arrivals. Each is worth about +130 … +270 px (the passes die at 1647-1794).
  - That is about 2 games and +10 … +18 px per call. **There is no handle in the trained units.**
  - The only lever is upstream: fewer side bumps at pipes 3 and 4. For example, pipe-3 stucks like c5 e12's 60 decisions
    at x 722 also cost the camera lag.
- **Class C (landing-frame hop, 2 deaths): systematic.**
  - It is the hop urge at the pit-2 landing, plus air braking, plus F2. Whether it fires is a coin flip on A being
    released at the last falling decision.
  - No handle: there is no landing signal, the Left veto is a wash, and the F2 dilemma at the landing remains (e1 needed
    the release at s149 and A at s150).
- **Class D (face vs bonk) and E (brick top): luck.**
- **Class A is already solved by step 3's E122** (7/7, plus 5 low-lag no-jump deaths of calls 2-3 that try4 would jump
  in the window).

**Recommendations to the lead:**
1. Do not spend a step on the pair; neither candidate is worth a scoring call.
2. If a future edit targets pipes 3/4 (side bumps, stucks), count the camera lag as a side benefit. A clean crossing keeps
   msx ≤ 120, and then E122 jumps in the window.
3. Any future 122-based edit should note that p122 depends on msx. The same effect shifts every screen-anchored unit after
   a pipe bump. It is a plausible part of other late "one decision too late" failures (x-1800 pair, Koopa) and worth
   checking there.
4. G1R acts at the pair only when Mario is already within dc1 ≈ 20 (2 rows in calls 0-5). Watch it if slow arrivals
   become common.

## 9. Scripts and outputs

Run as `cd <packet> && <python> work/analysis/pair2/NAME.py ARGS`.

| script | purpose → output |
|---|---|
| `q00_lib.py` | helpers: load call + state table + cache, zones, masks, a_pref, left lead, Goomba distances |
| `q01_cache.py` | exact try4 pre-activations / Q, recorded-network Q check, dc1-dc3 for calls 0-5 → `cache_00N.npz`, `feat_005.npy`, `out_q01_cache.txt` |
| `q02_arrivals.py [CALL]` | per-decision dumps of every arrival → `out_q02_arrivals_N.txt`, `out_q02_summary.txt` |
| `q03_screen122.py` | p122 against dc1 and against the Goomba's screen x → `out_q03_screen122.txt` |
| `q04_cells122.py C:E:S …` | per-cell decomposition of a unit's pre-activation |
| `q05_msx.py`, `q08_msx_origin.py`, `q18_dump.py C E XLO XHI` | camera lag along each arrival; where it rises; per-decision dump with camera and scroll → `out_q05_msx.txt`, `out_q08_msx_origin.txt` |
| `q06_scan.py [--edc D]`, `q13_scan_late.py` | handle scans for the high-lag window and the late window → `out_q06_scan.txt`, `out_q06_scan_e65.txt`, `out_q13_scan_late.txt` |
| `q07_decomp.py A B rows [ref rows]` | Q-difference decomposition into unit contributions |
| `q09_sheet.py NAME specs …` | picture sheets → `img/` |
| `q10_classify.py` | master arrival table → `out_q10_classify.txt` |
| `q11_left.py` | pair-approach Left rows, replacements, handle coverage → `out_q11_left.txt` |
| `q12_footprint.py A S` | linear footprint of an E122 floor → `out_q12_footprint_*.txt` |
| `q14_leftveto_footprint.py U T W`, `q15_avote_footprint.py U T W` | footprints of Left vetoes / A votes from a copy → `out_q14_*`, `out_q15_*` |
| `q17_window_msx.py` | window rows vs camera lag, try4's first take-off per arrival → `out_q17_window_msx.txt` |
| `q19_g1r_rows.py` | rows where G1R or E122 decides at the pair → `out_q19_g1r_rows.txt` |
| `make_cands.py`, `q20_check_cands.py` | builds and checks `cand_lv421.npz`, `cand_e122floor.npz`; independent file check → `out_q20_check_cands.txt` (names, shapes, float32, finite, protected arrays identical to base; vs try4 only Linear-7 rows 3 or 8/9 and 9.weight columns 3 or 8/9/122 differ) |
| `q_replay.py CAND [REF] [--exact] [--list Z,…] [--out F]` | replay vs try4 on calls 0-5 → `replay_cand_*.txt` (and `_exact`), `replay_selfcheck.txt`, `replay_try3_vs_try4.txt` |
| `q16_other_replays.py NAMES` | the other areas' print-only replays (REF try4) → `la_*`, `g20_*`, `r01_*`, `l30_*` |

**Pictures checked** (`img/`):

| file | content |
|---|---|
| `window_zoom.png` | one decision before and at the window: c5 e10 and e4 (msx 120/128, A) against e12, e17 and e11 (msx 134-137, R+B). At their window decisions the high-lag games show nearly the scene of e10's decision before the window (Goombas at screen x 182 against 187), with Mario's sprite 14-17 px further right |
| `msx_window.png` | the same four approaches, 4 decisions each |
| `hop_routes.png` | c5 e1 s141-s151 and c5 e5 s155-s165: landing-frame hop, braking in the air, slow A-held landing in front of the pair |
| `brick_routes.png` | c5 e18 against the brick's left face (stalled at x 1490); c5 e3 landing on the brick top and jumping from it; c5 e28 bonk (coin out) and stomp (score pop-up) |
| `camlag_pipe4.png` | c5 e17 s105-s113: blocked at pipe 4's side, over the corner while the screen does not scroll (msx 117 → 135) |
