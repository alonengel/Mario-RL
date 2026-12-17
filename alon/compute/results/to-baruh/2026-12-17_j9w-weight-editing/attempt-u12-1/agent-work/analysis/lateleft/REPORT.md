# Left steering in the late level (x > ~950): where, what it does, and can "no left after pipe 4" be built?

Area: `work/analysis/lateleft/`. Data: calls 000-003 (`log/calls/NNN/trace.npz`, `result.json`), the state tables
`work/analysis/state/state_00N.npz`, and exact step-2 (`work/try2.npz`) pre-activations of all 512 Linear-7 units and Q
for every valid row of the four calls (`cache_000..003.npz`, built by `ll00_cache.py`). Exactness of that cache: call 2
max |dQ| vs the recording 5.0e-5; call 3 (recorded with left bias -5) 3.8e-5 after adding 5 back to the left actions;
argmax agreement 100% in both. `mario_tool.py` was never run (only `forward()` was imported for the replays). Nothing
was fitted or searched. Calls 0 and 1 were played by base / step 1; their observations are used as extra states for the
step-2 network ("step-2 greedy" below always means the step-2 network applied to that recorded observation).

## 0. Short answer

1. **The lead's premise holds only for one place, and that place has no handle.** Late-level left decisions come in
   six kinds (table 2.2). Their effects differ:
   - **Pipe-4 crossing, x 915-990 (the commonest late left: 18-27 per call):** L+A while landing on pipe 4 or flying over it
     brakes Mario by about 1.5 px per decision. In call 2 the network landed short of x 986 in 7 of 12 crossings. In call
     3, with no left, all 8 landings were at x 987-1006 at full speed. A short landing is followed by the coin-flip hop
     at x 957-985, and that hop led to the F2 deaths at pit 1 (c0 e26, c1/c2 e1). **This is the only late death caused
     by left, and the decisive lefts happen at x 915-945, before x 950.**
   - **Pit-1 apex and edge (2-10 per call):** these lefts make the long jump shorter. They cost a game only after a random
     cut: c2 e17 lost its jump to a random L at k1 and would still have landed at the edge holding A without left.
   - **Falling into pit 1 (0-9 per call):** post-mortem; Q is already negative.
   - **Block group (4-16 per call):** these lefts do not decide anything.
     - In all four calls, every death at the group took off with **A held 3 or more decisions (9 of 9)**. Every pass held
       1-2 decisions (18 of 18), with or without left.
     - The L+A in the three call-2 deaths (e3, e9, e13) was the last move on top of the blocks.
   - **Pit 2 (0-2):** EDGE/P2OUT already removed this left.
   - **Goomba pair after pit 2 (2-10 per call): here left is the jump.** All 14 arrivals in calls 0-3:
     - A jump from the ground at x 1471-1499 passed in 3 of 3 cases. The network's only greedy one, c2 e21, was **L+A**.
     - Every other arrival died (11 of 11): no jump, or a jump at x 1442-1450 that came down in front of the Goombas.
     - In 4 of the 6 call-3 deaths the step-2 network would have jumped with L+A at x 1509-1515. The left ban changed that
       to noop.
2. **Call 2 vs call 3 beyond pipe 4.** Every game of the two calls diverged at its first greedy left, at x 127-407, so
   these are different trajectories.

   | stage | call 2 | call 3 |
   |---|---|---|
   | pit 1 | 9/12 passed | 7/8 |
   | block group | 6/9 | 6/7 |
   | pit 2 | 6/6 | 6/6 |
   | Goomba pair | 2/6 | 0/6 |

   - The pit-1 difference is c2 e1 (braking on pipe 4) plus random events (c2 e5, c2 e17; c3 e14).
   - The block-group difference is the hold-length coin flip.
   - At the pair, call 3 lost the L+A jump.
   - A literal "no left at x ≥ 950" (oracle, section 5.3) reaches none of the decisions that caused a call-2 late death.
     It would still re-roll all 12 call-2 games that crossed pipe 4, 9 of them at x 950-959.
3. **Handles (section 4).** I scanned every live unit, with thresholds above its maximum before pipe 4 on all four calls.
   - **No unit or thresholded copy is active at the pipe-4 crossing or the pit-1 apex and silent before pipe 4.** At most
     2 of the 117 non-falling late greedy-left rows (x 898-1115) exceed the unit's x < 898 maximum. The reason: the
     background repeats every 768 px, and pipe 4 looks like pipe 3.
   - **Unit 230** ("in the air behind a tall pipe") separates the descents after pipes 3 and 4 from everything before
     pipe 3 (x < 736: max 29.4; descents: up to 37.1). But it fires as much in the gap 3-4 as after pipe 4. And it misses
     the *first* left of the pipe-4 crossing (230 mostly 21-30 there, median about 26), which is the one that matters.
   - **Strictly late handles exist, but only where left does not matter:**
     - unit 37 above 16.5, i.e. the step-2 EDGE unit 2: only at the pit-1 apex and the pit-2 edge, 3 greedy-left rows in
       four calls;
     - units 170 and 389 above 47: only at the block group, 5-7 greedy-left rows, all in games that passed.
   - No unit marks the Goomba-pair approach either (best: unit 228 on 3 of 33 rows), so a "jump at the pair" edit has no
     handle.
4. **Candidates (section 5).** Both are built on `work/try2.npz`, replayed exactly on calls 0-3 against step 2, and
   **neither is recommended**.
   - **`cand_ll_strict.npz`** (EDGE veto ×3 + block copy of 170). It is the most a "no left in the late level, silent
     before pipe 4" edit can reach.
     - It changes 2/3/3/1 decisions in calls 0/1/2/3. None is before x 1068, no decision that caused a death changes,
       nothing changes at the Goomba pair, and all 44 late pivots of `late/l30_replay.py` stay the same.
     - **All 9 changes are in games that had already passed that place.** In call 2 they re-roll games 21 and 24 (the
       call's two best, 1659 and 1953) at the block group.
     - Expected gain ≈ 0 on unseen games. Do not use.
   - **`cand_ll_tall.npz`** (copy of 230 that vetoes left). It shows what it takes to touch the pipe-4 crossing at all.
     - **It is not silent before pipe 4.** It changes 7/20/26/12 decisions, of which 5/19/25/7 are before x 950. In call
       2, all 15 changed games first diverge in the gap-3-4 descent (x 774-804).
     - At pipe 4 it changes the left in only 2 of the 12 call-2 crossings (e6 s162 and e13 s103; both games passed pit 1
       anyway). It leaves the first pipe-4 lefts of e1 (the pit-1 F2 death), e5, e9, e21, e24 and e26 unchanged.
     - As a late edit: do not use. As a separate test of "no braking in the gap-3-4 descent", it is weak. Call 2 crossed
       pipe 4 in 12 of 19 games and call 3 in 8 of 9 (Fisher one-sided p ≈ 0.17).
5. **Recommendation:** do not spend a scoring call on "no left in the late level".
   - The left that hurts after pipe 4 (braking on and over pipe 4) cannot be separated from the states before pipe 4.
   - The left that helps (the L+A jump at the Goomba pair) is in the late level.
   - The largest late lever is the missing jump at the Goomba pair (4 of 12 late deaths in call 2, 6 of 8 in call 3), but
     I found no handle for it.

## 1. Data and method

- Valid rows (4 recorded pictures): call 0 13053, call 1 3391, call 2 3864, call 3 2621. The first 3 decisions of each
  game have no complete stack; they are all at the start.
- Zones (level x of Mario; from the pipe/pit/late reports):

  | zone | x range | what it is |
  |---|---|---|
  | start | < 200 | |
  | G1 | 200-340 | first Goomba |
  | pipe1-2 | 340-600 | |
  | p2top | 600-640 | pipe 2 at 608-639 |
  | gap2-3 | 640-736 | |
  | gap3-4 | 736-898 | pipe 3 at 736-767 |
  | p4 | 898-950 | pipe 4 at 912-943, blocking x 898 |
  | pit1 | 950-1140 | pit 1 at 1104-1135 |
  | block | 1140-1290 | group 1232-1279 |
  | pit2 | 1290-1440 | pit 2 at 1376-1423 |
  | gpair | 1440-1560 | Goomba pair after pit 2 |
  | far | ≥ 1560 | |

- "Lead" = best left Q minus best non-left Q (positive means a left action is greedy).
- "Replacement" = the best non-left action, i.e. what a left veto would choose.
- Ground or air comes from the state table (`on_ground` / `airborne`; "?" means not found, mostly beyond x 1300 or in a
  pit).
- Games are compared across calls by decision index. Each game has the same start and random schedule in every call, so
  two calls play identically up to the first decision whose greedy action differs (`ll02_games.py`).

## 2. Where greedy left actions occur

### 2.1 By zone (`ll01_left_usage.py`, `out_ll01.txt`)

Non-random rows whose greedy action is a left action. Call 2 = the step-2 network as recorded. Call 3 = the step-2 Q on
call-3 observations; the recorded call 3 had no greedy left at all.

| zone | call 2: rows | left | air/gnd/? | L / LA / LB / LAB | lead p50 / max | call 3: left (step-2) |
|---|---|---|---|---|---|---|
| start | 503 | 10 | 10/0/0 | 0/1/9/0 | 0.16 / 0.61 | 10 |
| G1 | 333 | 4 | 2/2/0 | 0/4/0/0 | 0.98 / 3.44 | 8 |
| pipe1-2 | 831 | 95 | 62/33/0 | 8/58/3/26 | 0.47 / 3.88 | 83 |
| p2top | 110 | 25 | 22/3/0 | 0/19/6/0 | 0.65 / 1.39 | 42 |
| gap2-3 | 819 | 9 | 6/3/0 | 4/0/0/5 | 0.54 / 2.39 | 15 |
| gap3-4 | 320 | 82 | 58/24/0 | 2/66/4/10 | 0.71 / 3.65 | 29 |
| p4 | 281 | 18 | 14/4/0 | 0/18/0/0 | 1.36 / 2.58 | 10 |
| pit1 (950-1140) | 215 | 25 | 18/1/6 | 2/13/2/8 | 0.86 / 3.89 | 18 |
| block | 105 | 16 | 10/6/0 | 1/15/0/0 | 0.69 / 1.78 | 11 |
| pit2 | 74 | 0 | | | | 1 |
| gpair | 46 | 4 | 3/1/0 | 0/4/0/0 | 1.16 / 3.06 | 10 |
| far | 47 | 5 | 4/1/0 | 1/4/0/0 | 0.63 / 0.82 | (none reached) |

The step-2 network on call-0 and call-1 observations has 19 and 38 greedy-left rows at x ≥ 950; the zone split is in
`out_ll01.txt`. Late-level left is almost always L+A. The best non-left action, which is what a veto would pick, is
mostly non-A in the late level: up / down / noop / R+B. The exceptions are the pipe-4 crossing (R+A+B, R+A) and the
pit-1 fall (R+A).

### 2.2 Late-level left by kind (`ll27_late_types.py`, `out_ll27.txt`; step-2 greedy, non-random)

| kind | call 0 | call 1 | call 2 | call 3 | mostly | replacement (best non-left) |
|---|---|---|---|---|---|---|
| pipe-4 crossing (898-990) | 18 | 25 | 27 | 19 | air, L+A, lead p50 0.8-1.35 | up / R+A+B / R+A (41-63% hold A) |
| pit-1 apex / edge (990-1112) | 2 | 10 | 7 | 9 | air, L+A or L | down (10-50% hold A) |
| falling into pit 1 (post-mortem) | 3 | 6 | 9 | 0 | L+A+B, Q < 0 | R+A |
| block group (1140-1290) | 4 | 10 | 16 | 11 | L+A, air or ground | noop (0-27% hold A) |
| pit 2 | 2 | 1 | 0 | 1 | | A |
| Goomba pair (1440-1560) | 2 | 4 | 4 | 10 | L+A; on the ground it is a jump start | noop |
| far (≥ 1560) | 1 | 0 | 5 | 0 | | |

## 3. Consequences

### 3.1 Speed in the air (`ll22_left_deaths.py` (b))

Mean change of dx per airborne decision (calls 0-3, non-random, previous dx ≥ 8):

| actions | pipe1-2 | p2top | gap2-3 | gap3-4 | p4 | pit1 | block | pit2 | gpair |
|---|---|---|---|---|---|---|---|---|---|
| left | −0.96 | −1.27 | −2.43 | −0.96 | −1.54 | −1.14 | −1.55 | −1.17 | −1.11 |
| right | +0.10 | −0.13 | −0.45 | +0.26 | −0.28 | −0.06 | −0.14 | +0.15 | +0.10 |
| none | +0.04 | +0.21 | −0.26 | −0.41 | 0.00 | +0.15 | −0.08 | −0.05 | −0.67 |

This agrees with the pits report: only left slows Mario in the air. L+A on the ground on top of pipe 4 brakes harder: in
c2 e1 the dx of s99-s104 was 11, 9, 5, 5, 5, 2.

### 3.2 Pipe-4 crossing → landing → pit 1 (`ll05_pipe4_landing.py`, `out_ll05.txt`)

Every game that got past x 943: the left decisions from x 880 to the first ground landing beyond pipe 4, the landing,
and pit 1.

| | call 2 (with left) | call 3 (no left) |
|---|---|---|
| crossings | 12 (all had greedy L+A on or over pipe 4) | 8 (no greedy left) |
| landing x | 958, 959, 965, 970, 981, 982, 985, 987, 992, 993, 993, 1003 (7 below 986) | 987, 987, 996, 997, 997, 1001, 1004, 1006 |
| dx at landing | 3-12 | 11-12 |
| A held at landing | 3 (e1, e3, e13) | 0 |
| pit-1 deaths | e1 (network hop at 965 after an A-held landing at 959 → F2), e5 (random L+A+B jump at the 982 landing → F2), e17 (random L at k1) | e14 (random L+A+B jump at 999 → F2) |

Pooled over calls 0-3, the pit-1 pass rate depends on the landing x. There are 35 crossings: 27 in calls 0-2 (all with
left on or over pipe 4) and 8 in call 3 (none). Games that are the same in calls 1 and 2 are counted twice.

| landing x | crossings | with left on/over pipe 4 | A held at landing | passed pit 1 |
|---|---|---|---|---|
| 944-970 | 8 | 8 | 3 | 6 |
| 970-985 | 6 | 6 | 2 | 4 |
| 985-1000 | 16 | 12 | 2 | 13 |
| ≥ 1000 | 5 | 2 | 0 | 5 |

The network's own pit-1 deaths (F2 after a hop) only follow landings below 986: c0 e26 at 973 and c1/c2 e1 at 959. This
matches the pits report (calls 0-1): after a landing at 965-975 the network hops on a coin flip (a_pref +0.03…+0.71).
After a landing at 986-993 it runs and takes off at d 71-101; that long jump cleared pit 1 in all 11 cases there without
a random cut.

**Mechanism.** L+A on or over pipe 4 → short, slow landing next to the pipe → coin-flip hop → A re-pressed while falling
→ A-held landing → no jump at the pit-1 edge. The decisive lefts are the first ones, at x 915-947 (c2 e1: L+A ×3 on top
of pipe 4 at 915-935). Pictures: `img/c2e1_pipe4.png` and `img/c3e0_pipe4.png`. In the call-3 game Mario flies over pipe
4 and lands at about 1000, with pit 1 appearing at the right edge.

### 3.3 Deaths with a greedy left in the last 10 decisions (`ll22_left_deaths.py` (a), `out_ll22.txt`)

Call 2 has the lead's 15 such games. Classes:
- post-mortem = Q max < 20 or Mario below ground level;
- terminal = one of the last 2 decisions;
- earlier = 3-10 decisions before the end.

| game, death x | left in the last 10 | role of left |
|---|---|---|
| e1, pit 1 (1125) | post-mortem only (L+A+B in the pit) | causal, but 20+ decisions earlier: braking on the pipe-4 top at x 915-945 (3.2) |
| e5, pit 1 (1126) | post-mortem only | none: random jump at the landing + F2 |
| e17, pit 1 (1115) | 1087 L+A, 1099 L+B, 1108 L (+ post-mortem) | contributing at most. A random L at k1 cut the jump. The non-left replacement at 1087 is A (A still held), so Mario still lands at the edge (x 1099) with A held |
| e3, e9, e13, block (1242-1247) | terminal L+A on top of the blocks (e3 also L at k3, A released) | none: decided by the hold length (3.4) |
| e21, far (1659); e24, far (1953) | 1600 L+A; 1892 L | not analysed (beyond the pair) |
| e0 (G1), e12/e15/e16/e28 (gap 3-4), e22/e25 (gap 2-3) | earlier | before pipe 4: not this question. e22 and e25 had braked over pipe 2 and still died |

The same classification for call 0 (17 games) and call 1 (13 games) is in `out_ll22.txt`. Most late "left deaths" are
post-mortem (falling into a pit) or terminal.

### 3.4 Block group: the hold length decides, not left (`ll24_block_holds.py`, `out_ll24.txt`)

First ground take-off after pit 1 (x 1136-1290), all calls:

| outcome | hold of the take-off | games |
|---|---|---|
| **died (9/9)** | 3-5 | c0 e9 (5), e12 (4); c1 e9 (4), e10 (3), e13 (3); c2 e3 (3), e9 (4), e13 (3); c3 e21 (3) |
| **passed (18/18)** | 1-2 | c0 e2; c1 e3, e5, e6, e24, e26; c2 e6, e10, e11, e21, e24, e26; c3 e0, e2, e6, e13, e15, e23 (+ c0 e17, no take-off) |

Left actions appear in passes and deaths alike, always after the outcome is set. This is the late report's k1 coin flip
(decided by pixel alignment). Call 3's 6/7 against call 2's 6/9 is that coin flip, not the left ban. Pictures:
`img/blk_left.png`, `img/blk_zoom.png`.

### 3.5 Goomba pair after pit 2: L+A is the jump (`ll23_pair_jumps.py`, `out_ll23.txt`)

All 14 arrivals in calls 0-3:

| | games | outcome |
|---|---|---|
| jump from the ground at x 1471-1499 | c0 e2 (random R+A+B at 1499), **c2 e21 (greedy L+A at 1498)**, c2 e24 (greedy R+A+B at 1471) | 3/3 passed |
| jump too early (1442-1450) | c1 e5 (network; then L, L+A braking), c2 e11 (random), c3 e0 (random) | 3/3 died |
| no jump (R+B, then noop at 1504-1521) | c2 e6, e10, e26; c3 e2, e6, e13, e15, e23 | 8/8 died |

- In call 3, the step-2 network's choice at the fatal decision was **L+A, a jump start from the ground with A released**,
  in e2 (lead 2.40), e6 (0.37), e15 (2.15) and e23 (0.17). The ban turned it into noop.
- In call 2, at the same decisions of e6, e10, e11 and e26, noop beat the best left action by 0.10-1.37, and Mario did
  not jump.
- Picture `img/pair_c2e21_c3e15.png`: c2 e21's L+A jump passes over both Goombas; c3 e15 runs into them.
- A left veto at the pair would remove the only jump the network makes there. Whether a jump at 1509-1515 would have
  cleared the Goombas is unknown (c2 e21 jumped 11-17 px earlier).

### 3.6 Late landmarks, call 2 vs call 3 (`ll03_zone_outcomes.py`, `out_ll03.txt`; `ll02_games.py`, `out_ll02.txt`)

| stage | call 2 entered → passed | with greedy left in the stage | call 3 (no left) |
|---|---|---|---|
| pipe-4 descent (898-990) | 12 → 12 | 12/12 | 8 → 8 |
| pit 1 (990-1140) | 12 → 9 | with left 3/6, without 6/6 | 8 → 7 |
| block (1140-1290) | 9 → 6 | 6/9 | 7 → 6 |
| pit 2 | 6 → 6 | 0 | 6 → 6 |
| Goomba pair | 6 → 2 | with left 2/2, without 0/4 | 6 → 0 |

**Which call-2 late deaths involved left, and did the call-3 counterparts pass?**
- Call-2 late deaths: pit 1 e1, e5, e17; block e3, e9, e13; pair e6, e10, e11, e26.
- In call 3, games 1, 3, 5, 9, 10, 11, 17 and 26 died in the gap 2-3 (x 675-722) and never reached the late level.
- e13 reached 1523 in call 3 (died at the pair). e6 died at the pair in both calls.
- Call-3 games 0, 2, 15 and 23 reached the pair (died there). Game 14 died at pit 1, game 21 at the block group.
- The first difference between the two calls was at x 127-407 in every game. So no call-3 game is a "same game without
  late left": every comparison is between different trajectories.

## 4. Looking for a handle

### 4.1 Late-only units (`ll06_unit_scan.py`, `ll07_xprofile.py` → `out_ll07.txt`, `ll09_region_scan.py`)

Criterion: pre-activation above the unit's maximum over all rows before the boundary, pooled over calls 0-3 (with a
margin).

| target rows (step-2 greedy left, non-random, not falling) | silent region | best coverage |
|---|---|---|
| x 898-1115 (117 rows: pipe-4 crossing + pit-1 run-up/apex) | x < 898 | units 2 (EDGE), 20, 37, 227: **2 rows each**; 397: 1 (Mario at the pit edge, falling); all others 0 |
| same | x < 736 (gap 3-4 allowed) | **230: 34**, 305: 13, 20: 12, 370: 7 |
| x 1040-1112 (pit-1 apex, 26 rows) | x < 898 | 37 / EDGE: 3 |
| x ≥ 950 (147 rows) | x < 950 | live units: 397 / 298 (19-21 rows, all post-mortem falls into the pits); 234 / 166 / 339 / 170 / 389 / 102 at the block group and pair (7-16 rows) |

Many "late-only" hits in `ll06` are dead units whose negative pre-activation is 0.03-0.2 above its early maximum. They
are not detectors.

**Why no handle.** The 1-1 background repeats every 768 px: the bush at 960-1007 and the small hill at 1033-1062 are the
same as at 192-239 and 265-294. Pipe 4 has the same shape as pipe 3. The decomposition of the left lead (`ll17_decomp.py`)
shows the pipe-4-crossing L+A is carried by the big running units (20, 447, 429, 37, 230, 170, 370 for; 446, 148, 313,
166, 15 against), as are the other left choices.

### 4.2 Unit 230: "in the air behind a tall pipe" (`ll10_unit_where.py`, `ll12_descents.py`, `ll13_sizes.py`)

- Above 29.9 it fires only at x 760-830 (the descent after pipe 3, 151 rows) and x 920-1010 (the pipe-4 crossing and
  descent, 105 rows). It never fires before pipe 3, at the block group, at pit 2 or at the pair (pair max 14.8).
- Its maximum before pipe 3 is 29.4, at the start: game 6 s41 at x 118, a hop, identical in all four calls.
- At the first left of each pipe-4 crossing it is only **21.0-32.7, median about 26**. A copy at T = 31 reaches about 20
  of the later rows of the crossing, and about 60 rows of the gap-3-4 descent.

### 4.3 Strictly late units: activation by region and call (`ll26_dist.py`, `out_ll26.txt`)

"> T" = rows where the copy would be active; the number of rows is in `out_ll26.txt`.

| unit (T) | x < 898 | 898-950 | 950-990 | 990-1140 | 1140-1440 | 1440-1560 | ≥ 1560 |
|---|---|---|---|---|---|---|---|
| 37 (16.5) = EDGE unit 2: max | 16.3 | 12.5-13.9 | 8.2-10.8 | 17.8-19.3 | 21.9-23.9 | 11.6-13.8 | 13.9-20.8 |
| 37: rows > T in calls 0/1/2/3 | 0/0/0/0 | 0 | 0 | 3/7/9/5 | 5/10/20/17 | 0 | 0/-/1/- |
| 170 (47) = BLK: max | 45.3 | ≤ 32.4 | ≤ 32.4 | ≤ 31.4 | 47.0-53.3 | ≤ 40.5 | ≤ 39.6 |
| 170: rows > T | 0 | 0 | 0 | 0 | 1/4/4/3 | 0 | 0 |
| 230 (31) = TALL: max | 35.7-37.1 | 30.8-32.7 | 33.9-35.5 | 22.6-33.1 | ≤ 29.4 | ≤ 14.8 | ≤ 26.8 |
| 230: rows > T | 19/32/34/26 | 0/3/3/3 | 2/18/18/21 | 0/0/3/2 | 0 | 0 | 0 |

- **Unit 37 / EDGE is silent before x 990 on all four calls.** Its margin is thin: pre37 reaches 16.3 at the start
  (game 19 s21 at x 66) and 16.1 at game 11 s28 (x 180, where the step-2 greedy is L+A and where calls 2 and 3
  diverged). Making EDGE's veto stronger therefore makes any spurious start-screen activation more costly.
- It covers only 3 late greedy-left rows in four calls (c0 e12 s256-257 and c3 e2 s155, all pit-1 apex rows of
  successful long jumps; extra push needed 0.27 / 0.92 / 2.05 per unit).
- **Units 170 and 389 (block group)** are silent everywhere else. Their maxima before pipe 4 (45.3 and 45.8) are at the
  G1 apex next to the ?-brick row, a 1.7 margin at T = 47.
- They cover 7 (170) or 5 (389) greedy-left rows, all L+A → noop in games that passed the group (c1 e5, e24, e26; c2 e21,
  e24, e26; c3 e2). Needed push ≤ 0.81 per unit.

### 4.4 Goomba pair (`ll18_pair_scan.py`)

On the 33 ground rows at x 1480-1525 (and the 37 rows at 1460-1505), no live unit is above its maximum outside the pair
zone on more than 3 rows (228: 3; 486, 339, 166: 1-2). There is no handle for either a pair veto or a pair jump.

## 5. Candidates and replays

### 5.1 Definitions (`ll20_make_cands.py`; checks `ll28_check.py`)

Both files:
- are full float32 weight files built on `work/try2.npz`;
- have protected arrays (0.*, 2.*, 4.*) bit-identical to `base.npz`, and all arrays finite;
- use only dead units 3 and 4, whose pre-activation is below 0 on every recorded row of calls 0-3.

The exact forward() of the files equals the fast path (step-2 cache + new units): max |dQ| ≤ 1.9e-5, argmax agreement
100%.

| file | edit | changed vs try2 |
|---|---|---|
| `cand_ll_strict.npz` | **EDGE+**: `9.weight[6..9, 2]` −1.0 → −3.0 (unit 2 = relu(pre37 − 16.5)). **BLK**: unit 3 := relu(pre170 − 47.0), `9.weight[6..9, 3]` = −1.5, rest of the column 0 | 7.weight 3136, 7.bias 1, 9.weight 16 |
| `cand_ll_tall.npz` | **TALL**: unit 4 := relu(pre230 − 31.0), `9.weight[6..9, 4]` = −2.0, rest 0 | 7.weight 3136, 7.bias 1, 9.weight 12 |

**Sizes.**
- **EDGE+:** the 3 covered rows need 0.27 / 0.92 / 2.05 more per unit, so a total of 3.0 covers the two with h ≥ 0.4.
- **BLK:** threshold 1.7 above the maximum before pipe 4; needed push ≤ 0.81 on all 7 covered rows, so 1.5 has about a
  2× margin.
- **TALL:** threshold 1.6 above the maximum before pipe 3; needed push quartiles 0.18 / 0.76 / 1.67, so 2.0 flips 65 of
  the 81 covered greedy-left rows.

### 5.2 Replay against step 2, calls 0-3 (`ll21_replay.py CAND --list`, outputs `replay_cand_ll_*.txt`; also `late/l30_replay.py CAND work/try2.npz` → `l30_cand_ll_*.txt`)

Changed greedy decisions on non-random rows (no random-row changes except 1-2 in call 3):

| | call 0 | call 1 | call 2 | call 3 |
|---|---|---|---|---|
| **strict**: changed | 2 | 3 | 3 | 1 |
| strict: A-hold → release / left → non-left | 1 / 2 | 3 / 3 | 3 / 3 | 1 / 1 |
| strict: changes before x 950 | **0** | **0** | **0** | **0** |
| strict: zones | pit-1 apex 2 | block 3 | block 3 | block 1 |
| **tall**: changed | 7 | 20 | 26 | 12 |
| tall: A-hold → release / left → non-left | 4 / 7 | 12 / 20 | 17 / 26 | 7 / 12 |
| tall: changes before x 950 (before 898) | 5 (5) | 19 (17) | 25 (23) | 7 (6) |
| tall: zones | gap3-4 5, pit1 2 | gap3-4 17, p4 2, pit1 1 | gap3-4 23, p4 2, pit1 1 | gap3-4 6, p4 1, pit1 5 |

Neither candidate makes any non-left → left or release → A-hold flip.

**First changed decision of every game** (all other games unchanged):
- **strict**:
  - call 0: e12 s256 (x 1068, pit-1 apex, L+A → R+A)
  - call 1: e5 s303 (1261), e24 s307 (1257), e26 s199 (1249), all block, L+A → noop
  - call 2: **e21 s180 (1252), e24 s307 (1257)**, e26 s207 (1264), all block, L+A → noop
  - call 3: e2 s168 (1263, block)
- **tall**:
  - call 0: e5 s170 (780), e9 s89 (781), e21 s114 (781), e26 s191 (765), all gap 3-4; e17 s326 (960, pipe-4 descent)
  - call 1: e1 s87, e3 s126, e4 s122, e5 s198, e6 s140, e9 s90, e10 s192, e13 s84, e15 s123, e21 s113, e23 s90; all
    gap 3-4, x 774-793
  - call 2: e1 s87, e3 s126, e4 s122, e5 s101, e6 s140, e9 s90, e10 s141, e11 s317, e12 s227, e13 s84, e15 s123, e16 s145,
    e17 s97, e21 s113, e23 s90; all gap 3-4, x 774-804
  - call 3: e0 s94, e6 s110, e13 s103, e14 s91, e15 s134 (gap 3-4, 769-800); e2 s143 (965, pipe-4 descent)

**Pivotal decisions** (`ll21_replay.py`, 49 listed):
- **strict** changes only c0 e12 s256 (pit-1 apex of a passing long jump), c2 e21 s180 and c2 e26 s207 (block L+A in
  passing games).
- It leaves unchanged:
  - all 9 pipe-2 apex brakes of call 2 (the gap-2-3 left that helps);
  - the 4 start/G1 lefts where calls 2 and 3 diverged;
  - the 4 gap-3-4 descents of the call-2 deaths;
  - all 12 pipe-4-crossing lefts;
  - the pit-1 death decisions (c2 e17 s160/161);
  - the 3 block-top deaths;
  - all 8 Goomba-pair decisions, including the life-saving c2 e21 s201 L+A jump.
- `l30_replay.py` (44 late pivots of calls 0-1: mid-block k1/k2/k3, on-block, 1518, 1792, pit-2 edges): **all 44
  unchanged** (`ll29_l30_changed.py`). G1, the pipe run-ups and stuck states have 0 changes.
- **tall** changes c2 e15 s123 (gap-3-4 descent, L+A → R+A+B), and c2 e6 s162 and c2 e13 s103 (the first greedy
  pipe-4 lefts of two games that passed pit 1 anyway, L+A → up). In both games the trajectory has already changed in
  the gap 3-4 (e6 s140, e13 s84).
- It does **not** change the first pipe-4 lefts of e1 (pit-1 F2 death), e5, e9, e21, e24 or e26, nor any pair or block
  decision.
- `l30_replay.py`: "pipe run-ups x 615-915" 5 (call 0) and 17 (call 1) changes; 0 of 44 late pivots change.

**Collateral and risk.**
- **strict.**
  - It changes nothing before x 1068 in the recorded data.
  - All its changes are in games that had already passed that place. On these 30 games it re-rolls call 2's two best
    games (21 and 24) at the block group. On unseen games a re-roll is neutral in expectation, so the expected effect is
    about 0.
  - EDGE+ triples the effect of any spurious unit-37 activation before pipe 4: there is only 0.2 of margin at the start
    screen, and a left greedy state at x 180 sits at 16.1.
- **tall.**
  - All 15 call-2 games it changes are re-rolled in the gap-3-4 descent (x 774-804), before pipe 4.
  - Its own justification would be a gap-3-4 hypothesis, not a late one: call 2 crossed pipe 4 in 12/19 games, call 3
    in 8/9 (one-sided Fisher p ≈ 0.17). Pooled calls 0-3 (`ll11_pipe3_descent.py`): 26/45 with a greedy left in the
    descent vs 9/10 without, but the "without" group is almost all call 3.

### 5.3 Oracle (not buildable): perfect "no greedy left at x ≥ 950" (`ll25_oracle.py`, `out_ll25_950.txt`)

| | call 0 | call 1 | call 2 | call 3 |
|---|---|---|---|---|
| decisions changed | 19 | 38 | 50 | 40 |
| A-hold → release | 12 | 19 | 31 | 22 |
| games changed | 5 | 10 | 12 | 8 |
| where the first change is | 2 at x 950-951 | 6 at x 950-958 | **9 of 12 at x 950-959** (pipe-4 descent) | 6 at x 951-960 |

- In call 2 the first change re-rolls every late game, mostly in the pipe-4 descent.
- It reaches none of the decisive call-2 pipe-4 lefts, which happen at x 915-947. The other call-2 late deaths came from
  random actions plus F2 (e5, e17), the hold length (block group) or no jump (pair), and none of these is a left
  decision.
- On the call-3 states it turns the pair L+A jumps into noop.
- A real edit could only do less than this oracle.

## 6. Luck vs flaw, and what to do instead

- **Policy flaw, no clean handle:**
  - braking on and over pipe 4, then the coin-flip hop at a short landing, then F2 at pit 1. About 1 game per call; c2
    e1 died at 1125, while a game that passes pit 1 usually reaches 1240-1525, i.e. it lost ~100-400 px;
  - the missing jump at the Goomba pair. The network's only reflex is a marginal L+A against noop (lead −1.4…+2.4).
    4/12 late deaths in call 2 and 6/8 in call 3; each costs roughly 100-400 px (the next killers are at ~1659 and
    ~1792).
- **Coin flip / bad luck:**
  - the block-group hold length (9/9 deaths with hold ≥ 3);
  - random actions at pit 1 (c2 e5 and e17, c3 e14);
  - the post-mortem lefts.
- **Recommendation to the lead.**
  - Keep left everywhere (as in step 2). Do not use either candidate as a late-level edit.
  - If the gap 3-4 is to be tested, `cand_ll_tall` is the only trained handle for "no braking in the descent behind a
    tall pipe". Treat it as a gap-3-4 experiment that re-rolls most games after pipe 3, not as a late edit.
  - Any future late edit must leave the Goomba-pair L+A alone (or turn it into a right jump, not into noop). It should be
    checked with `ll21_replay.py` (the pair pivots) and `late/l30_replay.py`.

## 7. Scripts and outputs

Run them as `cd <packet> && <python> work/analysis/lateleft/NAME.py ARGS`.

| script | what it does → output |
|---|---|
| `lllib.py` | helpers: load call + state table + step-2 cache, zones, left lead |
| `ll00_cache.py` | exact step-2 pre-activations (512) and Q for every valid row, calls 0-3 → `cache_00N.npz` (with exactness check) |
| `ll01_left_usage.py` | greedy left by zone / air / action / lead / replacement, recorded and step-2 → `out_ll01.txt` |
| `ll02_games.py` | per game: call-2 vs call-3 outcome, first divergence, late greedy lefts → `out_ll02.txt` |
| `ll03_zone_outcomes.py` | late zones entered / passed, with vs without greedy left → `out_ll03.txt` |
| `ll04_dump.py CALL EP[,EP] [XLO XHI] [--units=..]` | per-decision dump (x, dx, feet, action, greedy, a_pref, left lead, step-2 greedy, units) |
| `ll05_pipe4_landing.py` | pipe-4 crossings: lefts, landing x, A held, next take-off, pit-1 outcome → `out_ll05.txt` |
| `ll06_unit_scan.py`, `ll07_xprofile.py`, `ll09_region_scan.py` | late-only unit scans; x profiles → `out_ll07.txt` |
| `ll08_late_left_rows.py XLO XHI [units]` | every step-2 greedy-left row in an x window with unit values → `out_ll08_p4pit1.txt` |
| `ll10_unit_where.py U T`, `ll15_top_rows.py U XLO XHI` | where a unit exceeds T; its top rows |
| `ll11_pipe3_descent.py` | pipe-3 descents: lefts, landing, pipe-4 outcome → `out_ll11.txt` |
| `ll12_descents.py` | units in the pipe-2 / pipe-3 / pipe-4 descents |
| `ll13_sizes.py U T` | rows where a copy is active and the push it needs |
| `ll14_show.py`, `ll16_zoom.py` | picture montages → `img/` |
| `ll17_decomp.py A B` | left lead split into unit contributions for two sets of rows |
| `ll18_pair_scan.py` | Goomba-pair approach: unit scan |
| `ll20_make_cands.py` | builds and checks `cand_ll_strict.npz`, `cand_ll_tall.npz` |
| `ll21_replay.py CAND [--list]` | exact replay vs step 2 on calls 0-3 → `replay_cand_ll_strict.txt`, `replay_cand_ll_tall.txt` |
| `ll22_left_deaths.py` | deaths with left in the last 10 decisions (classified); air speed per action → `out_ll22.txt` |
| `ll23_pair_jumps.py` | every Goomba-pair arrival → `out_ll23.txt` |
| `ll24_block_holds.py` | block-group take-off holds vs outcome → `out_ll24.txt` |
| `ll25_oracle.py [X0]` | oracle no-left at x ≥ X0 → `out_ll25_950.txt` |
| `ll26_dist.py` | handle-unit distributions by region and call → `out_ll26.txt` |
| `ll27_late_types.py` | late-level left by kind → `out_ll27.txt` |
| `ll28_check.py CAND` | file checks; exact vs fast-path Q |
| `ll29_l30_changed.py OUT` | changed pivots in a `late/l30_replay.py` output |
| (other area) `late/l30_replay.py CAND work/try2.npz` | late pivots → `l30_cand_ll_strict.txt`, `l30_cand_ll_tall.txt` |

**Pictures checked** (`img/`):

| file | what it shows |
|---|---|
| `c2e1_pipe4.png` | c2 e1 s98-109: L+A ×3 on the pipe-4 top, slow walk-off, landing at 959 next to the pipe, hop at 965 |
| `c3e0_pipe4.png` | c3 e0 s111-122: no left; flies over pipe 4, lands near 995-1006; pit 1 appears at the right edge |
| `pair_c2e21_c3e15.png` | zoom: c2 e21 L+A jump over the Goomba pair (passed) / c3 e15 runs into them (died; the step-2 greedy there was L+A) |
| `blk_left.png`, `blk_zoom.png` | block-group L+A decisions in call 2 (passes e24, e10, e26 under / after the group; deaths e9, e13 on top of it with the Goomba) |
